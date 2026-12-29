"""Session B: does a limit for each worker protect a quiet user from a busy one?

    python -m benchmarks.hami                       # GPU box, after cluster/hami/install.sh
    python -m benchmarks.hami --stub --output /tmp/hami
    python -m benchmarks.hami --print H3            # the pods, and nothing runs

H1  k3s, no limits         H2  a memory limit         H3  memory and 50/50 compute

The same engine command, KV pool and seats in all three. Worker A gets 24 users
that never stop. Worker B gets one user. The load goes straight to the workers:
the gateway would balance it, and the question here is about the limits only.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

from benchmarks.followup import show, table
from benchmarks.load import Users, summary
from benchmarks.proofs import metric, model_of
from benchmarks.smoke import SETUP, prepare
from benchmarks.stack import ENGINES, ROOT, Engines, get

#: MiB. vLLM sees this as the whole card, so 95% of it is the 19,579 MiB that
#: 42.5% of the real card gave each worker in the 15 runs.
MEMORY_MIB = 20_610
SHARE = 0.95
ARMS = {
    "H1": {"title": "k3s, no limits", "memory": False, "cores": None},
    "H2": {"title": "Memory limit", "memory": True, "cores": None},
    "H3": {"title": "Memory limit and 50/50 compute", "memory": True, "cores": 50},
}
#: H1 first and last, so slow drift favours no arm.
ORDER = ("H1", "H3", "H2", "H3", "H1")
HEAVY = 24
KUBE = {"KUBECONFIG": "/etc/rancher/k3s/k3s.yaml"}


def kubectl(*args: str, stdin: str | None = None, check: bool = True) -> str:
    done = subprocess.run(["kubectl", *args], input=stdin, capture_output=True, text=True,
                          env={**KUBE, **os.environ}, timeout=180)
    if check and done.returncode:
        raise RuntimeError(f"kubectl {' '.join(args)}: {done.stderr.strip()[-400:]}")
    return done.stdout


def engine_command(i: int, setup: dict) -> list[str]:
    """The command of the native worker, from the same pins and profile."""
    sys.path.insert(0, str(ROOT / "cluster/scripts"))
    import launch_engine

    from app.harness import pins

    fixed = pins.require()
    manifest = launch_engine.load_manifest(ROOT / f"cluster/engines/vllm-gpu{i}.yaml")
    return launch_engine.render(manifest, pins=fixed, profile=pins.require_profile(setup["profile"]),
                                model=fixed["model"]["repo"])


def pod(i: int, arm: dict, command: list[str], *, image: str, cache: str) -> dict:
    command = list(command)
    env = {"HF_HUB_OFFLINE": "1", "HF_HOME": "/hf"}
    limits: dict[str, str] = {}
    if arm["memory"]:
        limits = {"nvidia.com/gpu": "1", "nvidia.com/gpumem": str(MEMORY_MIB)}
        command[command.index("--gpu-memory-utilization") + 1] = str(SHARE)
    else:
        # No HAMi resource, so no HAMi library: the plain NVIDIA runtime.
        env |= {"NVIDIA_VISIBLE_DEVICES": "all", "NVIDIA_DRIVER_CAPABILITIES": "all"}
    if arm["cores"]:
        limits["nvidia.com/gpucores"] = str(arm["cores"])
        # Without `force` a worker may use the whole card while it is alone.
        env["GPU_CORE_UTILIZATION_POLICY"] = "force"
    return {
        "apiVersion": "v1", "kind": "Pod",
        "metadata": {"name": f"engine-{i}", "labels": {"app": "swarmserve-engine"}},
        "spec": {
            # The ports stay on 127.0.0.1 of the box, as without k3s.
            "hostNetwork": True, "restartPolicy": "Never", "terminationGracePeriodSeconds": 30,
            **({"schedulerName": "hami-scheduler"} if limits else {}),
            "containers": [{
                "name": "vllm", "image": image, "command": command,
                "env": [{"name": k, "value": v} for k, v in env.items()],
                "resources": {"limits": limits},
                "volumeMounts": [{"name": "hf", "mountPath": "/hf"}, {"name": "shm", "mountPath": "/dev/shm"}],
            }],
            "volumes": [{"name": "hf", "hostPath": {"path": cache, "type": "Directory"}},
                        {"name": "shm", "emptyDir": {"medium": "Memory"}}],
        },
    }


class _Alive:
    def poll(self) -> None:
        return None


class PodWorker:
    """A pod with the few methods that `Engines` needs from a process."""

    def __init__(self, name: str, log: Path) -> None:
        self.name, self.log, self.proc = name, log, _Alive()

    def phase(self) -> str:
        return kubectl("get", "pod", self.name, "-o", "jsonpath={.status.phase}", check=False)

    def save_log(self) -> str:
        text = kubectl("logs", self.name, check=False)
        self.log.parent.mkdir(parents=True, exist_ok=True)
        self.log.write_text(text)
        return text

    def stop(self, *_: object, **__: object) -> None:
        self.save_log()
        kubectl("delete", "pod", self.name, "--ignore-not-found", "--timeout=120s", check=False)


class Pods(Engines):
    """The two workers as pods. The pool check of `Engines` still applies."""

    def __init__(self, logs: Path, arm: str, *, stub: bool) -> None:
        super().__init__(logs, stub=stub)
        self.arm = arm

    def start_one(self, i: int):
        if self.stub:
            return super().start_one(i)
        manifest = pod(i, ARMS[self.arm], engine_command(i, self.setup), image=image(), cache=hf_cache())
        self.logs.mkdir(parents=True, exist_ok=True)
        (self.logs / f"engine-{i}.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
        worker = PodWorker(f"engine-{i}", self.logs / f"engine-{i}.log")
        kubectl("delete", "pod", worker.name, "--ignore-not-found", "--timeout=120s")
        began = time.monotonic()
        kubectl("apply", "-f", "-", stdin=yaml.safe_dump(manifest))
        while get(f"{ENGINES[i]}/health", 2) is None:
            if worker.phase() == "Failed" or time.monotonic() - began > 900:
                tail = "\n".join(worker.save_log().splitlines()[-25:])
                events = kubectl("get", "events", "--field-selector", f"involvedObject.name={worker.name}", check=False)
                worker.stop()
                raise RuntimeError(f"{worker.name} did not start:\n{tail}\n{events[-800:]}")
            time.sleep(2)
        self.start_seconds.append(round(time.monotonic() - began, 1))
        return worker

    def limits_seen(self) -> list[str]:
        """What the worker itself sees. A limit that is not here is not on."""
        if self.stub:
            return []
        script = ("nvidia-smi --query-gpu=memory.total --format=csv,noheader; "
                  "env | grep -E 'CUDA_DEVICE|GPU_CORE' | sort | tr '\\n' ' '")
        return [kubectl("exec", f"engine-{i}", "--", "sh", "-c", script, check=False).strip()
                for i in range(len(self.workers))]


def image() -> str:
    from app.harness.pins import read

    return f"docker.io/vllm/vllm-openai:v{read()['engine']['version']}"


def hf_cache() -> str:
    return os.environ.get("HF_HOME") or str(Path.home() / ".cache/huggingface")


async def quiet_and_busy(urls: list[str], seconds: float) -> dict:
    busy_url, quiet_url = urls

    async def window(quiet: Users, length: float) -> dict:
        began = quiet.now
        await asyncio.sleep(length)
        ended = quiet.now
        await quiet.settle(ended)
        return summary([r for r in quiet.rows if began <= r["at"] < ended])

    async with Users(quiet_url, model=model_of(quiet_url)) as quiet, \
            Users(busy_url, model=model_of(busy_url), seed=8) as busy:
        quiet.add(1, "step", "quiet", pause_s=0.5)
        await asyncio.sleep(seconds / 10)
        alone = await window(quiet, seconds / 2)
        busy.add(HEAVY, "step", "busy")
        await asyncio.sleep(seconds / 10)
        tokens = await asyncio.to_thread(metric, busy_url, "vllm:generation_tokens_total")
        clock = time.monotonic()
        beside = await window(quiet, seconds)
        tokens = await asyncio.to_thread(metric, busy_url, "vllm:generation_tokens_total") - tokens
        return {"alone": alone, "beside": beside, "busy_tokens_per_s": tokens / (time.monotonic() - clock),
                "busy": summary(busy.rows)}


def report(out: Path, stub: bool) -> None:
    rows = [json.loads(p.read_text()) for p in sorted(out.glob("*/result.json"))]
    text = ["# HAMi: two workers on one GPU", ""]
    if stub:
        text += ["> **REHEARSAL ON STUB ENGINES. These numbers say nothing about HAMi or a GPU.**", ""]
    text += [f"One quiet user on worker B. In 'beside', {HEAVY} users keep worker A busy.", ""]
    text += table(["Setup", "Quiet user", "TTFT p50 s", "TTFT p95 s", "Gap p50 s", "Gap p99 s", "Answers",
                   "Errors", "Busy worker, output tokens/s"],
                  [[f"{r['arm']} {ARMS[r['arm']]['title']}", w, *(r[w][k] for k in (
                      "ttft_p50_s", "ttft_p95_s", "gap_p50_s", "gap_p99_s", "served", "errors")),
                    show(r["busy_tokens_per_s"], 0) if w == "beside" else ""]
                   for r in rows for w in ("alone", "beside")])
    text += table(["Setup", "What worker A sees", "What worker B sees"],
                  [[r["arm"], *(s.replace("\n", "; ") for s in (r["limits_seen"] or ["stub", "stub"]))] for r in rows])
    (out / "hami.md").write_text("\n".join(text))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default="results/hami")
    parser.add_argument("--stub", action="store_true")
    parser.add_argument("--print", dest="show", choices=tuple(ARMS))
    args = parser.parse_args()
    if args.show:
        for i in (0, 1):
            print("---\n" + yaml.safe_dump(pod(i, ARMS[args.show], engine_command(i, SETUP),
                                              image=image(), cache=hf_cache()), sort_keys=False))
        return 0
    out, _ = prepare(args.output, args.stub, ("constrained",))
    failed = 0
    for n, arm in enumerate(ORDER, 1):
        where = out / f"{n}-{arm}"
        if (where / "result.json").exists():
            continue
        print(f"== {arm}: {ARMS[arm]['title']}", flush=True)
        pods = Pods(where / "logs", arm, stub=args.stub)
        try:
            pods.use(SETUP)
            seen = pods.limits_seen()
            row = asyncio.run(quiet_and_busy(pods.urls, 4 if args.stub else 90))
            where.mkdir(parents=True, exist_ok=True)
            (where / "result.json").write_text(json.dumps(
                {"arm": arm, "stub": args.stub, "limits_seen": seen, "start_seconds": pods.start_seconds, **row},
                indent=2) + "\n")
            print(f"   quiet user, TTFT p95: alone {show(row['alone']['ttft_p95_s'])} s, beside the busy worker "
                  f"{show(row['beside']['ttft_p95_s'])} s; busy worker {row['busy_tokens_per_s']:.0f} tokens/s", flush=True)
        except Exception as exc:       # the other setups must still run
            failed += 1
            print(f"   FAILED: {type(exc).__name__}: {exc}", flush=True)
        finally:
            pods.stop()
    report(out, args.stub)
    print(f"== report {out / 'hami.md'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
