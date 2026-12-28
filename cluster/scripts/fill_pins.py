#!/usr/bin/env python3
"""Fill cluster/pins.toml from what is installed on this box.

Run it on the GPU box, after the model is in the Hugging Face cache. Every
value is read from the installation. Nothing is guessed: a value that cannot
be read stops the script.

    python cluster/scripts/fill_pins.py --model Qwen/Qwen3-4B-Instruct-2507 --max-model-len 8192
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from app.harness import pins  # noqa: E402


def rewrite(text: str, values: dict[tuple[str, str], object]) -> str:
    """Set `section.key` by line, keeping comments. Every key must exist."""
    left, section, out = dict(values), "", []
    for line in text.splitlines(keepends=True):
        if header := re.match(r"\[([\w.]+)\]", line):
            section = header.group(1)
        key = re.match(r"(\w+)\s*=", line)
        if key and (section, key.group(1)) in left:
            value = left.pop((section, key.group(1)))
            line = f"{key.group(1)} = {json.dumps(value)}\n"
        out.append(line)
    if left:
        raise SystemExit(f"pins.toml has no {sorted(left)}")
    return "".join(out)


def _run(*cmd: str) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()


def collect(model: str, max_model_len: int) -> dict[tuple[str, str], object]:
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoTokenizer

    # The snapshot directory is named after the commit that was downloaded.
    revision = Path(snapshot_download(model, local_files_only=True)).name
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise SystemExit(f"{revision!r} is not a commit SHA")
    tok = AutoTokenizer.from_pretrained(model, revision=revision, local_files_only=True)
    cfg = AutoConfig.from_pretrained(model, revision=revision, local_files_only=True)
    head = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    kv = 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * head * 2  # 2 bytes: bf16
    freeze = _run(sys.executable, "-m", "pip", "freeze")
    gpu, memory, driver = [x.strip() for x in _run(
        "nvidia-smi", "--query-gpu=name,memory.total,driver_version",
        "--format=csv,noheader,nounits").splitlines()[0].split(",")]
    return {
        ("meta", "pins_version"): 1,
        ("meta", "pinned_at"): datetime.now(UTC).isoformat(timespec="seconds"),
        ("meta", "pinned_on"): f"lambda 1x {gpu}",
        ("engine", "version"): version("vllm"),
        ("engine", "image"): "none (pip install in a virtual environment)",
        # There is no container, so the installed package set is what is pinned.
        ("engine", "image_digest"):
            "pip-freeze-sha256:" + hashlib.sha256(freeze.encode()).hexdigest(),
        ("engine", "cuda_version"): str(torch.version.cuda),
        ("engine", "driver_version"): driver,
        ("model", "repo"): model,
        ("model", "revision"): revision,
        ("model", "precision"): "bfloat16",
        ("model", "max_model_len"): max_model_len,
        ("model", "kv_bytes_per_token"): kv,
        ("tokenizer", "repo"): model,
        ("tokenizer", "revision"): revision,
        ("chat_template", "source"): "model",
        ("chat_template", "sha256"):
            hashlib.sha256(str(tok.chat_template).encode()).hexdigest(),
        # The load runner sends no tools, so no parser is loaded.
        ("chat_template", "tool_call_parser"): "none",
        ("hardware", "gpu_name"): gpu,
        ("hardware", "gpu_memory_mib"): int(memory),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-model-len", type=int, required=True)
    args = ap.parse_args()
    values = collect(args.model, args.max_model_len)
    pins.PINS.write_text(rewrite(pins.PINS.read_text(), values))
    pins.require()
    print(f"wrote {pins.PINS}  fingerprint {pins.fingerprint()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
