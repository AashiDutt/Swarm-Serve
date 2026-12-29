"""Every run of the experiment, from one YAML file.

    python benchmarks/run_all.py --config experiments/capstone.yaml --output results/capstone

Stages, in order: trial, runs, proofs, report. `--stage` picks one. A run that
finished is not repeated, so after an interruption the same command goes on
where it stopped. `--stub` uses fake engines and short runs, on a laptop.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import subprocess
import sys
import tarfile
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from benchmarks import proofs, report  # noqa: E402
from benchmarks.stack import GATEWAY, Engines, Gateway, Scraper  # noqa: E402

STAGES = ("trial", "runs", "proofs", "report")
KEYS = {
    "engine": {"profile": ("normal", "constrained", "severe"), "workers": (1, 2),
               "prefix_caching": (True, False)},
    "gateway": {"controls": ("off", "admit", "on"), "routing": ("kv", "round_robin", "least_loaded", "random", "max"),
                "reserve": ("adaptive", "max"), "queue": ("priority", "fifo")},
    "agents": {"swarms": int, "background": int, "adaptive": (True, False), "team": (1, 2, 3, 4, 5),
               "task_every_s": (int, float), "arrivals_s": (int, float),
               "slo_s": (int, float), "seed": int,
               "tasks": ("first", "larger"), "mode": ("race", "collaborative", "adaptive")},
}
#: Settings that came after the first experiment, with its values.
LATER = {"tasks": "first", "mode": "race"}
#: A laptop rehearsal: the same steps, a tenth of the time.
STUB_AGENTS = {"task_every_s": 5, "arrivals_s": 12, "slo_s": 12}


def merged(reference: dict, change: dict) -> dict:
    """The reference with a run's changes. An unknown name is an error: a
    misspelt switch would otherwise repeat the reference under another label."""
    out = copy.deepcopy(reference)
    out["agents"] = LATER | out["agents"]
    for part, values in (change or {}).items():
        for key, value in values.items():
            if key not in KEYS.get(part, {}):
                raise ValueError(f"unknown setting {part}.{key}")
            out[part][key] = value
    for part, keys in KEYS.items():
        for key, legal in keys.items():
            value = out[part][key]
            kinds = legal if isinstance(legal, tuple) and isinstance(legal[0], type) else legal
            ok = isinstance(value, kinds) if isinstance(kinds, type) or isinstance(kinds[0], type) \
                else value in kinds
            if not ok:
                raise ValueError(f"{part}.{key}={value!r} is not one of {legal}")
    return out


def load(path: Path, stub: bool = False) -> dict:
    config = yaml.safe_load(path.read_text())
    if stub:
        config["reference"]["agents"].update(STUB_AGENTS)
        if config["reference"]["agents"].get("tasks") == "larger":
            config["reference"]["agents"]["slo_s"] = 40
    config["runs"] = [
        {**run, "settings": merged(config["reference"], run.get("change"))}
        for run in config["runs"]
    ]
    ids = [run["id"] for run in config["runs"]]
    if len(set(ids)) != len(ids):
        raise ValueError("two runs have the same id")
    for run in config["runs"]:
        if run.get("against") and run["against"] not in config["groups"]:
            raise ValueError(f"run {run['id']} is compared with unknown group {run['against']}")
    return config


def folder(run: dict) -> str:
    return f"run-{run['id']:02d}-{run['name']}"


def one_run(engines: Engines, settings: dict, out: Path, *, target_s: float, split: str = "") -> dict:
    from app import workload

    out.mkdir(parents=True, exist_ok=True)
    engines.use(settings["engine"])
    agents, stub = settings["agents"], engines.stub
    env = {"ORCH_TTFT_TARGET_S": str(target_s)} if target_s else {}
    # One worker must offer as many seats as two did.
    env["ORCH_SEATS"] = "64" if settings["engine"]["workers"] == 1 else "32"
    if not stub:
        from app.harness.pins import fingerprint, read

        pins = read()
        env |= {"ORCH_TOKENIZER": pins["tokenizer"]["repo"],
                "ORCH_TOKENIZER_REVISION": pins["tokenizer"]["revision"]}
    if rate := calibration(out.parent).get("prefill_tokens_per_s"):
        env["ORCH_PREFILL_TOKENS_PER_S"] = str(rate)
    began = time.time()
    with Gateway(out, engines.urls, settings["gateway"], **env), Scraper(
        out, engines.urls, 1.0 if stub else 5.0
    ):
        meta = asyncio.run(workload.run(
            url=GATEWAY, out=out, swarms=agents["swarms"], background=agents["background"],
            adaptive=agents["adaptive"], team=agents["team"], every_s=agents["task_every_s"],
            arrivals_s=agents["arrivals_s"], slo_s=agents["slo_s"], seed=agents["seed"],
            split=split, metrics_port=9200, tasks=agents["tasks"], mode=agents["mode"],
        ))
    done = {"settings": settings, "began": began, "ended": time.time(), "stub": stub,
            "ttft_target_s": target_s, "pins": None if stub else fingerprint(), **meta}
    # Written last. A folder without it is an unfinished run.
    (out / "done.json").write_text(json.dumps(done, indent=2) + "\n")
    return report.measure(out)


def calibration(out: Path) -> dict:
    path = out / "calibration.json"
    return json.loads(path.read_text()) if path.exists() else {}


def trial(config: dict, engines: Engines, out: Path) -> dict:
    """Set the load and the latency target, then freeze them.

    The first task list has pilot tasks for this, which the runs never use. With
    the larger tasks, the trial uses the same tasks as the runs in another order:
    short pilot tasks gave V2 a target that was too strict.

    Overload is two things at once: the live p95 TTFT is at least twice its
    one-swarm value, and vLLM has requests waiting in half the scrapes.
    Tasks arrive at the same rate as in the runs. Swarms are added two at a time until both hold, up to nine.
    """
    plain = {"gateway": {"controls": "off", "routing": "round_robin"}, "agents": {"adaptive": False}}
    base = merged(config["reference"], plain)
    if not engines.stub:
        base["agents"] |= {"arrivals_s": 90}
        if base["agents"]["tasks"] == "first":
            base["agents"]["slo_s"] = 60

    engines.use(base["engine"])
    found: dict = {"prefill_tokens_per_s": proofs.prefill_rate(engines.urls)}
    print(f"   prefill: {found['prefill_tokens_per_s']} tokens/s with both workers busy")

    def attempt(swarms: int) -> dict:
        settings = copy.deepcopy(base)
        settings["agents"] |= {"swarms": swarms, "background": min(1, swarms - 1)}
        row = one_run(engines, settings, out / f"trial-{swarms}", target_s=0, split="pilot")
        print(f"   {swarms * settings['agents'].get('team', 5)} agents: live p95 TTFT {report.show(row['ttft_p95_s'])} s, "
              f"waiting in {report.show(row['waiting_share'])} of scrapes, "
              f"{report.show(row['preemptions'])} preemptions", flush=True)
        return row

    low = attempt(1)
    first = config["reference"]["agents"]["swarms"]
    rows = []
    for swarms in range(first, max(first, 9) + 1, 2):
        row = attempt(swarms)
        slow = (row["ttft_p95_s"] or 0) >= 2 * (low["ttft_p95_s"] or 1e9)
        packed = (row["waiting_share"] or 0) >= 0.5
        rows.append({"swarms": swarms, "p95": row["ttft_p95_s"], "overloaded": slow and packed})
        if slow and packed:
            break
    rule = config["ttft_target"]
    found |= {
        "swarms": rows[-1]["swarms"], "overloaded": rows[-1]["overloaded"], "tried": rows,
        "ttft_target_s": round(max(rule["floor_s"], rule["factor"] * (low["ttft_p95_s"] or 0)), 3),
        "low_p95_s": low["ttft_p95_s"],
    }
    (out / "calibration.json").write_text(json.dumps(found, indent=2) + "\n")
    print(f"   frozen: {found['swarms']} swarms, TTFT target {found['ttft_target_s']} s")
    if not found["overloaded"]:
        print("   WARNING: the overload rule was NOT met. The report will say so.")
    return found


def runs(config: dict, engines: Engines, out: Path, began: float, only: list[int]) -> None:
    frozen = calibration(out)
    if not frozen:
        raise SystemExit("no calibration.json. Do the trial stage first.")
    for run in config["runs"]:
        if only and run["id"] not in only:
            continue
        where = out / folder(run)
        if (where / "done.json").exists():
            print(f"== run {run['id']} is done already")
            continue
        if (time.time() - began) / 3600 > config["budget"]["last_run_starts_h"]:
            print(f"== run {run['id']} SKIPPED: past the time limit for new runs")
            continue
        settings = copy.deepcopy(run["settings"])
        if settings["agents"]["swarms"] != 1:
            settings["agents"]["swarms"] = frozen["swarms"]
        print(f"== run {run['id']}: {run['name']} ({run['proves']})", flush=True)
        try:
            row = one_run(engines, settings, where, target_s=frozen["ttft_target_s"])
            print(f"   {row['solved_in_slo']}/{row['jobs']} tasks, live p95 TTFT "
                  f"{report.show(row['ttft_p95_s'])} s, {report.show(row['preemptions'])} "
                  "preemptions", flush=True)
        except Exception:
            # One broken run must not cost the others. It has no done.json,
            # so the report lists it as missing and a restart tries it again.
            (where / "error.txt").write_text(traceback.format_exc())
            print(f"   FAILED, see {where}/error.txt", flush=True)
            engines.stop()


def export(out: Path) -> Path:
    for name in ("cluster/pins.toml", "cluster/profiles.toml"):
        (out / Path(name).name).write_text((ROOT / name).read_text())
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    (out / "commit.txt").write_text(commit.stdout or "not a git checkout\n")
    path = out.with_suffix(".tar.gz")
    with tarfile.open(path, "w:gz") as tar:
        tar.add(out, arcname=out.name)
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=ROOT / "experiments/capstone.yaml")
    ap.add_argument("--output", type=Path, default=ROOT / "results/capstone")
    ap.add_argument("--stage", choices=("all", *STAGES), default="all")
    ap.add_argument("--only", type=int, nargs="*", default=[], help="run ids")
    ap.add_argument("--stub", action="store_true", help="fake engines, short runs")
    ap.add_argument("--plan", action="store_true", help="print the runs and stop")
    args = ap.parse_args(argv)
    config, out = load(args.config, args.stub), args.output.resolve()
    if args.plan:
        for run in config["runs"]:
            print(f"{run['id']:>3}  {run['name']:<26} {run['proves']:<34} {run.get('change') or 'reference'}")
        return 0
    if not args.stub:
        from app.harness.pins import require, require_profile

        require()
        for name in {run["settings"]["engine"]["profile"] for run in config["runs"]}:
            require_profile(name)
    out.mkdir(parents=True, exist_ok=True)
    if any(json.loads(p.read_text())["stub"] != args.stub for p in out.glob("*/done.json")):
        raise SystemExit(f"{out} mixes stub and real runs. Choose another --output.")
    # The clock starts at the first call, so a restart cannot extend it.
    clock = out / "began.txt"
    if not clock.exists():
        clock.write_text(str(time.time()))
    began = float(clock.read_text())
    todo = STAGES if args.stage == "all" else (args.stage,)
    engines = Engines(out / "logs", stub=args.stub)
    try:
        if config.get("frozen") and not calibration(out):
            (out / "calibration.json").write_text(json.dumps(config["frozen"], indent=2) + "\n")
        if "trial" in todo and not calibration(out):
            print("== trial", flush=True)
            trial(config, engines, out)
        if "runs" in todo:
            runs(config, engines, out, began, args.only)
        if "proofs" in todo and config.get("proofs", True):
            proofs.run_all(config, engines, out)
    finally:
        engines.stop()
        report.write(config, out)
        print(f"== report {out / 'report.md'}\n== copy this file to the laptop: {export(out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
