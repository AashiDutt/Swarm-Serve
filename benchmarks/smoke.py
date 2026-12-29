"""Two minutes before the long runs: do the engines, and then our path, work?

    python -m benchmarks.smoke            # GPU box, about 3 minutes
    python -m benchmarks.smoke --stub     # laptop

First each engine alone, then one call through the gateway. If an engine is
wrong, a fault in the gateway says nothing.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import httpx

from benchmarks.proofs import Proof, ask, held, metric, model_of, prose, until
from benchmarks.stack import GATEWAY, ROOT, Engines, Gateway, get

SETUP = {"profile": "constrained", "workers": 2, "prefix_caching": True}
OPTIONS = {"controls": "on", "routing": "kv", "reserve": "adaptive", "queue": "priority"}
NEEDED = ("vllm:num_requests_running", "vllm:num_requests_waiting", "vllm:kv_cache_usage_perc",
          "vllm:num_preemptions_total", "vllm:prefix_cache_hits_total",
          "vllm:time_to_first_token_seconds_bucket", "vllm:inter_token_latency_seconds_sum",
          "process_start_time_seconds")

DEFAULTS = """
import json, sys
from vllm.engine.arg_utils import EngineArgs
from vllm.usage.usage_lib import UsageContext
c = EngineArgs(model=sys.argv[1], max_model_len=8192, max_num_seqs=32).create_engine_config(
    usage_context=UsageContext.OPENAI_API_SERVER).scheduler_config
print("FOUND " + json.dumps({k: getattr(c, k, None) for k in
      ("max_num_batched_tokens", "max_num_seqs", "enable_chunked_prefill", "long_prefill_token_threshold")}))
"""


def step_limits(model: str) -> dict | None:
    """The values vLLM chose itself. Its log only shows what we set."""
    try:
        out = subprocess.run([sys.executable, "-c", DEFAULTS, model], cwd=ROOT, capture_output=True,
                             text=True, timeout=180).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    found = re.search(r"^FOUND (.*)$", out, re.M)
    return json.loads(found.group(1)) if found else None


def tool_call(url: str, model: str) -> bool:
    from app.harness.agent import TOOLS

    resp = httpx.post(f"{url}/v1/chat/completions", timeout=60, json={
        "model": model, "max_tokens": 200, "tools": TOOLS, "tool_choice": "required",
        "messages": [{"role": "user", "content": "Read the file app.py."}]})
    if resp.status_code != 200:
        return False
    calls = resp.json()["choices"][0]["message"].get("tool_calls") or []
    return bool(calls) and isinstance(json.loads(calls[0]["function"]["arguments"]), dict)


def run(engines: Engines, out: Path, env: dict) -> Proof:
    proof = Proof("Smoke test")
    engines.use(SETUP)
    for i, url in enumerate(engines.urls):
        name, model = f"engine-{i}", model_of(url)
        got = ask(url, prose(200), model=model)
        proof.check(f"{name} answers a streamed call", got["status"] == 200 and got["ttft_s"] is not None,
                    f"{model}, status {got['status']}, first token after {got['ttft_s']} s")
        page = get(f"{url}/metrics") or ""
        missing = [n for n in NEEDED if n not in page]
        proof.check(f"{name} exports the metrics we use", not missing, f"missing: {missing or 'none'}")
        proof.check(f"{name} makes a tool call", None if engines.stub else tool_call(url, model),
                    "a stub has no model" if engines.stub else "tool_choice=required")
    limits = None if engines.stub else step_limits(model_of(engines.urls[0]))
    (out / "engine-defaults.json").write_text(json.dumps(limits, indent=2) + "\n")
    proof.check("The step limits of vLLM are recorded", None if engines.stub else limits is not None, str(limits))
    with Gateway(out, engines.urls, OPTIONS, **env):
        before = metric(GATEWAY, "orch_dispatch_total")
        got = ask(GATEWAY, prose(200))
        proof.check("A call passes guard, admit, place and queue",
                    got["status"] == 200 and metric(GATEWAY, "orch_dispatch_total") - before == 1,
                    f"status {got['status']}, first token after {got['ttft_s']} s")
        bad = httpx.post(f"{GATEWAY}/v1/chat/completions", content=b"{", timeout=20)
        proof.check("A bad request stops at the guardrail",
                    bad.status_code == 400 and metric(GATEWAY, "orch_guard_rejected_total") == 1,
                    f"status {bad.status_code}")
        proof.check("The gateway reads both workers",
                    until(10, lambda: metric(GATEWAY, "orch_replica_healthy", pool="prefill") == 2) is not None,
                    f"{metric(GATEWAY, 'orch_replica_healthy', pool='prefill'):g} healthy")
        proof.check("No reservation stays behind", until(5, lambda: held() == 0) is not None, f"{held():g} tokens")
    return proof


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default="results/smoke")
    parser.add_argument("--stub", action="store_true")
    args = parser.parse_args()
    out, env = prepare(args.output, args.stub, ("constrained",))
    engines = Engines(out / "logs", stub=args.stub)
    try:
        proof = run(engines, out, env)
    finally:
        engines.stop()
    (out / "smoke.json").write_text(json.dumps(
        {"name": proof.name, "stub": args.stub, "checks": proof.checks}, indent=2) + "\n")
    count = Counter(c["passed"] for c in proof.checks)
    print(f"{count[True]} passed, {count[False]} failed, {count[None]} not tested")
    return 1 if count[False] else 0


def prepare(output: str, stub: bool, profiles: tuple[str, ...]) -> tuple[Path, dict]:
    """The output folder, and the gateway's tokenizer. Refuses without pins."""
    out, env = Path(output).resolve(), {}
    if not stub:
        from app.harness.pins import read, require, require_profile

        require()
        for name in profiles:
            require_profile(name)
        pin = read()["tokenizer"]
        env = {"ORCH_TOKENIZER": pin["repo"], "ORCH_TOKENIZER_REVISION": pin["revision"]}
    out.mkdir(parents=True, exist_ok=True)
    return out, env


if __name__ == "__main__":
    raise SystemExit(main())
