"""Start, watch and stop what a run needs: engines, gateway, scrapes."""

from __future__ import annotations

import gzip
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GATEWAY = "http://127.0.0.1:8080"
ENGINES = ("http://127.0.0.1:8000", "http://127.0.0.1:8001")
WORKLOAD_METRICS = "http://127.0.0.1:9200/metrics"
#: The stub's pool, and its speed below. Both are chosen so that a rehearsal
#: overloads. The stub's replies are short, so the real pool would never fill.
STUB_POOL = 45_000
STUB_SHARE = {"normal": 1.0, "constrained": 0.40, "severe": 0.15}


def get(url: str, timeout: float = 5.0) -> str | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.read().decode("utf-8", "replace")
    except (OSError, ValueError):
        return None


def series(text: str | None, name: str, **labels: str) -> float | None:
    """Sum of one metric's samples that carry these labels. None if absent."""
    found = None
    for line in (text or "").splitlines():
        if line.split("{", 1)[0].split(" ", 1)[0] == name and all(
            f'{k}="{v}"' in line for k, v in labels.items()
        ):
            found = (found or 0.0) + float(line.rsplit(None, 1)[1])
    return found


class Process:
    def __init__(self, name: str, command: list[str], log: Path, env: dict | None = None) -> None:
        log.parent.mkdir(parents=True, exist_ok=True)
        self.name, self.log = name, log
        with log.open("ab") as out:
            self.proc = subprocess.Popen(
                command, stdout=out, stderr=subprocess.STDOUT, cwd=ROOT, start_new_session=True,
                env={**os.environ, "PYTHONPATH": str(ROOT), **(env or {})},
            )

    def wait_ready(self, url: str, seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if self.proc.poll() is not None:
                raise RuntimeError(f"{self.name} stopped while starting:\n{self.tail()}")
            if get(url, 2) is not None:
                return
            time.sleep(0.2)
        raise RuntimeError(f"{self.name} did not answer in {seconds:g}s:\n{self.tail()}")

    def tail(self) -> str:
        return "\n".join(self.log.read_text(errors="replace").splitlines()[-25:])

    def stop(self, sig: int = signal.SIGTERM, grace_s: float = 60.0) -> None:
        """The whole group: vLLM's engine core is a child process, and the
        memory is not free until that has gone too."""
        for each in (sig, signal.SIGKILL):
            try:
                os.killpg(self.proc.pid, each)
            except (ProcessLookupError, PermissionError):
                pass
            try:
                self.proc.wait(grace_s)
                break
            except subprocess.TimeoutExpired:
                continue
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


class Engines:
    """The vLLM workers of one setup, or stubs in their place."""

    def __init__(self, logs: Path, *, stub: bool = False, oracle: float = 0.6) -> None:
        self.logs, self.stub, self.oracle = logs, stub, oracle
        self.setup: dict | None = None
        self.workers: list[Process] = []
        self.start_seconds: list[float] = []

    @property
    def urls(self) -> list[str]:
        return list(ENGINES[: len(self.workers)])

    def command(self, i: int, setup: dict) -> list[str]:
        single = setup["workers"] == 1
        if self.stub:
            share = STUB_SHARE[setup["profile"]] * (2 if single else 1)
            command = ["cluster/scripts/fake_vllm.py", "--port", f"800{i}",
                       "--seats", str(64 if single else 32),
                       "--kv-pool-tokens", str(int(STUB_POOL * share)),
                       "--prefill-ms-per-1k", "150", "--inter-token-s", "0.06",
                       "--oracle", str(self.oracle)]
            command += [] if setup["prefix_caching"] else ["--no-prefix-caching"]
        else:
            command = ["cluster/scripts/launch_engine.py", "--profile", setup["profile"],
                       "--engine", f"cluster/engines/vllm-gpu{i}.yaml"]
            command += ["--single"] if single else []
            command += [] if setup["prefix_caching"] else ["--no-prefix-caching"]
        return [sys.executable, *command]

    def start_one(self, i: int) -> Process:
        began = time.monotonic()
        worker = Process(f"engine-{i}", self.command(i, self.setup), self.logs / f"engine-{i}.log")
        try:
            worker.wait_ready(f"{ENGINES[i]}/health", 900)
        except BaseException:
            worker.stop(grace_s=10)
            raise
        self.start_seconds.append(round(time.monotonic() - began, 1))
        return worker

    def use(self, setup: dict) -> None:
        """Make this setup the running one. Nothing happens if it already is."""
        if setup == self.setup and all(w.proc.poll() is None for w in self.workers):
            return
        self.stop()
        for i in range(setup["workers"]):
            if get(f"{ENGINES[i]}/metrics", 2) is not None:
                raise RuntimeError(f"something already answers on {ENGINES[i]}")
        print(f"   starting engines: {setup}", flush=True)
        self.setup = setup
        # One after the other. Two workers that measure free memory together
        # can each count the other's.
        for i in range(setup["workers"]):
            self.workers.append(self.start_one(i))
        self.check_pool()

    def check_pool(self) -> None:
        from control.router.pools import parse_vllm_metrics

        if self.stub:
            return
        from app.harness.pins import require_profile

        blocks = require_profile(self.setup["profile"]).kv_blocks
        want = blocks * (2 if self.setup["workers"] == 1 else 1)
        for url in self.urls:
            text = get(f"{url}/metrics") or ""
            line = next(l for l in text.splitlines() if l.startswith("vllm:cache_config_info{"))
            size = int(line.split('block_size="')[1].split('"')[0])
            have = int(parse_vllm_metrics(text)["kv_capacity_tokens"]) // size
            if have != want:
                raise RuntimeError(f"{url} has {have} KV blocks; {self.setup} needs {want}")

    def stop(self) -> None:
        for worker in self.workers:
            worker.stop()
        if self.workers and not self.stub:
            time.sleep(3)          # let the driver release the memory
        self.workers, self.setup = [], None


class Gateway:
    """A fresh gateway for every run, so counters and records start empty."""

    def __init__(self, out: Path, engines: list[str], options: dict, **env: str) -> None:
        out.mkdir(parents=True, exist_ok=True)
        if get(f"{GATEWAY}/metrics", 2) is not None:
            raise RuntimeError("port 8080 is already in use")
        urls = ",".join(engines)
        full = {
            "PREFILL_URLS": urls, "DECODE_URLS": urls, "LAB_TOPOLOGY": "aggregated",
            "ORCH_MAX_MODEL_LEN": "8192", "ORCH_SEATS": "32",
            # Far above the load on purpose, or the run measures the bucket.
            "ORCH_TENANT_TOKENS_PER_MIN": "5000000",
            "ORCH_CONTROLS": options["controls"], "ORCH_ROUTING": options["routing"],
            "ORCH_RESERVE": options["reserve"], "ORCH_QUEUE": options["queue"],
            "ORCH_JOIN_LOG": str(out / "join.jsonl"), "TRACE_PATH": str(out / "trace.jsonl"),
            "SERVE_HOST": "127.0.0.1", "SERVE_PORT": "8080",
            # Overflow stays off unless the caller asks for it.
            "OVERFLOW_BASE_URL": "", "REDIS_URL": "", **env,
        }
        # box.sh exports the model. A command by hand does not, and vLLM then
        # refused every call with 404.
        from app.harness.pins import read

        if "LOCAL_MODEL" not in os.environ and (model := read()["model"]["repo"]):
            full["LOCAL_MODEL"] = model
        (out / "join.jsonl").unlink(missing_ok=True)
        (out / "gateway-env.json").write_text(json.dumps(
            {k: v for k, v in sorted(full.items()) if "KEY" not in k}, indent=2) + "\n")
        self.process = Process("gateway", [sys.executable, "-m", "control.gateway.serve"],
                               out / "gateway.log", full)
        self.out = out

    def __enter__(self) -> "Gateway":
        try:
            self.process.wait_ready(f"{GATEWAY}/metrics", 90)
        except BaseException:
            self.process.stop(grace_s=5)
            raise
        return self

    def __exit__(self, *exc: object) -> None:
        (self.out / "gateway-metrics.txt").write_text(get(f"{GATEWAY}/metrics") or "")
        self.process.stop(grace_s=5)


class Scraper:
    """Every page, whole, every few seconds, beside the run's other files.

    Prometheus has the same numbers for the dashboards. These copies survive
    the box, and nobody has to have chosen the right series beforehand.
    """

    def __init__(self, out: Path, engines: list[str], every_s: float = 5.0) -> None:
        self.out, self.every_s = out, every_s
        self.pages = {f"engine-{i}": f"{u}/metrics" for i, u in enumerate(engines)}
        self.pages |= {"gateway": f"{GATEWAY}/metrics", "app": WORKLOAD_METRICS}
        self._stop = threading.Event()

    def __enter__(self) -> "Scraper":
        self.gpu = None
        if shutil.which("nvidia-smi"):
            self.gpu = Process("nvidia-smi", [
                "nvidia-smi", "--format=csv,noheader,nounits", "-l", "2",
                "--query-gpu=timestamp,utilization.gpu,memory.used,power.draw,temperature.gpu",
            ], self.out / "gpu.csv")
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        with gzip.open(self.out / "scrapes.jsonl.gz", "wt") as out:
            while True:
                last = self._stop.is_set()
                for name, url in self.pages.items():
                    out.write(json.dumps({"at": time.time(), "page": name, "text": get(url)}) + "\n")
                if last:
                    return
                self._stop.wait(self.every_s)

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join(30)
        if self.gpu:
            self.gpu.stop(grace_s=5)
