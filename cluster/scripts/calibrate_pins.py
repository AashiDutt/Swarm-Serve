#!/usr/bin/env python3
"""Turn the engine's own measured KV pool into the profile pins.

This is the one step of bring-up that had no command. `pins.derive()` works
the three profiles out from one measured pool, `launch_engine.py` refuses to
launch while `profiles.toml` holds zeros, and nothing joined the two. The
sequence lived in DESIGN.md as prose, which means it was worked out on a
running meter.

What it measures, and from where:

* `num_gpu_blocks` and `block_size` from each engine's own
  `vllm:cache_config_info`. The KV pool in tokens is their product. This is
  the engine's figure, not `control.capacity`'s prediction and not
  `max_model_len`.
* The SMALLER pool when two workers are given, because the second process to
  start on a shared card may be left with less, and a profile derived from
  the larger one would promise capacity the fleet does not have.

What it writes: the derived numbers into `cluster/profiles.toml`, by line, so
the file keeps its comments. Everything a human or another tool must still
supply in `pins.toml` is listed at the end rather than guessed, because a
plausible default pins nothing and makes the run uncomparable.

    # against the laptop stubs, to rehearse
    python cluster/scripts/calibrate_pins.py --engine http://127.0.0.1:8101 \
        --engine http://127.0.0.1:8102 --seats 32 --print

    # on the box, writing the file
    python cluster/scripts/calibrate_pins.py --engine http://127.0.0.1:8000 \
        --engine http://127.0.0.1:8001 --seats 32 --write
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from app.harness.pins import PROFILE_NAMES, PROFILES, derive  # noqa: E402

CACHE_INFO = re.compile(
    r'vllm:cache_config_info\{(?P<labels>[^}]*)\}'
)


def _scrape(base: str, timeout: float) -> str:
    url = base.rstrip("/") + "/metrics"
    with urllib.request.urlopen(url, timeout=timeout) as fh:
        return fh.read().decode("utf-8", "replace")


def pool_of(base: str, *, timeout: float = 10.0) -> tuple[int, int]:
    """(kv_pool_tokens, block_size) as THIS engine reports them."""
    text = _scrape(base, timeout)
    match = CACHE_INFO.search(text)
    if match is None:
        raise SystemExit(
            f"{base}: no vllm:cache_config_info in /metrics.\n"
            "  Without it the block size is unknown, and assuming 16 would\n"
            "  scale every constrained pool by the wrong factor. Check the\n"
            "  engine is a vLLM that exports it."
        )
    labels = dict(re.findall(r'(\w+)="([^"]*)"', match.group("labels")))
    try:
        blocks = int(float(labels["num_gpu_blocks"]))
        block_size = int(float(labels["block_size"]))
    except (KeyError, ValueError) as exc:
        raise SystemExit(f"{base}: cache_config_info lacks a usable {exc}")
    if blocks <= 0 or block_size <= 0:
        raise SystemExit(
            f"{base}: reports num_gpu_blocks={blocks} block_size={block_size}.\n"
            "  A zero here means the engine has not finished profiling its\n"
            "  cache. Wait for it to serve one request, then retry."
        )
    return blocks * block_size, block_size


def rewrite(text: str, profiles: dict[str, dict[str, object]]) -> str:
    """Set the derived keys inside each profile section, comments intact."""
    keys = ("kv_pool_tokens", "kv_blocks", "max_num_seqs", "gpu_memory_utilization")
    out: list[str] = []
    section = None
    for line in text.splitlines(keepends=True):
        header = re.match(r"\s*\[([A-Za-z_][\w.-]*)\]", line)
        if header:
            section = header.group(1)
            out.append(line)
            continue
        key = re.match(r"(\s*)([A-Za-z_][\w]*)(\s*=\s*)(.*?)(\s*)$", line)
        if key and section in profiles and key.group(2) in keys:
            value = profiles[section].get(key.group(2))
            if value is not None:
                out.append(f"{key.group(1)}{key.group(2)}{key.group(3)}{value}\n")
                continue
        out.append(line)
    return "".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", action="append", required=True,
                    help="engine base URL; repeat for each worker")
    ap.add_argument("--seats", type=int, required=True,
                    help="--max-num-seqs per worker, the same in every profile")
    ap.add_argument("--reservation-tokens", type=int, default=0,
                    help="held back from the pool, recorded rather than folded in")
    ap.add_argument("--profiles", type=Path, default=PROFILES)
    ap.add_argument("--write", action="store_true", help="write the file")
    ap.add_argument("--print", dest="show", action="store_true",
                    help="print the derivation and change nothing")
    args = ap.parse_args(argv)

    if not args.write and not args.show:
        ap.error("pass --print to review or --write to apply")

    pools: list[tuple[str, int, int]] = []
    for base in args.engine:
        tokens, block_size = pool_of(base)
        pools.append((base, tokens, block_size))
        print(f"{base}: {tokens:,} KV tokens  (block_size {block_size})")

    sizes = {b for _, _, b in pools}
    if len(sizes) > 1:
        raise SystemExit(
            f"the workers disagree on block_size {sorted(sizes)}. One pool "
            "cannot be derived from two block sizes; relaunch them alike."
        )

    base, smallest, block_size = min(pools, key=lambda p: p[1])
    if len(pools) > 1:
        largest = max(p[1] for p in pools)
        print(f"\nusing the smaller pool: {smallest:,} tokens, from {base}")
        if largest != smallest:
            print(f"  the larger worker reports {largest:,}, a "
                  f"{(largest - smallest) / largest:.1%} spread. A profile "
                  "derived from the larger one would promise capacity the "
                  "fleet does not have.")

    profiles = derive(
        smallest,
        block_size=block_size,
        reservation_tokens=args.reservation_tokens,
        seats=args.seats,
        source=f"{base}/metrics",
    )

    print("\nderived:")
    for name in PROFILE_NAMES:
        p = profiles.get(name, {})
        print(f"  {name:<12} kv_pool_tokens {p.get('kv_pool_tokens'):>8}"
              f"  kv_blocks {p.get('kv_blocks'):>7}"
              f"  max_num_seqs {p.get('max_num_seqs')}")

    if args.write:
        path = args.profiles
        updated = rewrite(path.read_text(), profiles)
        path.write_text(updated)
        print(f"\nwrote {path}")
        print("pins.toml is NOT touched. These still need a value, and a "
              "plausible default would pin nothing:")
        print("  engine.version        vllm --version")
        print("  engine.image/digest   docker inspect, or 'none' if not a container")
        print("  engine.cuda_version   nvcc --version")
        print("  engine.driver_version nvidia-smi --query-gpu=driver_version")
        print("  model.repo/revision   the commit SHA, never a branch")
        print("  model.precision       bfloat16 on an A6000; it has no FP8")
        print("  model.max_model_len   the --max-model-len you launched with")
        print("  model.kv_bytes_per_token  must agree with the pool above")
        print("  tokenizer.*, chat_template.*, sampling.*")
        print("\nThen: python -c \"from app.harness.pins import require; require()\"")
    else:
        print(json.dumps(profiles, indent=2, default=str))
        print("\n(--print: nothing written)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
