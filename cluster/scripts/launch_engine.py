#!/usr/bin/env python3
"""Render, or run, one engine replica from its manifest.

The manifest holds the topology. The pins hold what must not move. The
profile holds the capacity. This script is where the three meet, and its real
job is the refusal: it will not render a command that is unpinned or whose
profile was never derived from a measurement.

That matters more than it sounds. A hardcoded `--gpu-memory-utilization` is
how a "constrained" run quietly becomes a normal one, and nothing in the
resulting artefact would say so. Every value marked FROM_PINS or FROM_PROFILE
in the manifest must be filled from those files or the launch fails.

    launch_engine.py --engine cluster/engines/vllm-gpu0.yaml --profile normal --print
    launch_engine.py --engine cluster/engines/vllm-gpu1.yaml --profile severe

Dry-runnable on a laptop with `--print --allow-unpinned`, which prints the
command with the gaps named so the shape can be reviewed before any GPU is
rented. `--allow-unpinned` refuses to actually exec.
"""

from __future__ import annotations

import argparse
import os
import shlex
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT)]

import yaml  # noqa: E402

from app.harness import pins as pinmod  # noqa: E402

FROM_PINS = "FROM_PINS"
FROM_PROFILE = "FROM_PROFILE"

#: Which manifest key each placeholder is filled from. Explicit, so that a new
#: argument cannot be added without saying where its value comes from.
PIN_SOURCE = {
    "max-model-len": ("model", "max_model_len"),
    "dtype": ("model", "precision"),
}
PROFILE_SOURCE = {
    "gpu-memory-utilization": "gpu_memory_utilization",
    "max-num-seqs": "max_num_seqs",
    "num-gpu-blocks-override": "kv_blocks",
}

#: Flags whose zero means "omit", not "missing". `kv_blocks = 0` is the
#: correct value for the normal profile: no override, the engine's own pool.
OPTIONAL_WHEN_ZERO = frozenset({"num-gpu-blocks-override"})


class LaunchError(RuntimeError):
    pass


def load_manifest(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    for key in ("name", "gpu", "port", "args"):
        if key not in data:
            raise LaunchError(f"{path}: no {key!r}")
    return data


def render(
    manifest: dict,
    *,
    pins: dict | None,
    profile: object | None,
    model: str = "",
) -> list[str]:
    """The argv for one replica, or a LaunchError naming what is missing."""
    unresolved: list[str] = []
    argv = ["vllm", "serve", model or "<model.repo UNPINNED>"]
    argv += ["--host", "0.0.0.0", "--port", str(manifest["port"])]

    for key, value in (manifest.get("args") or {}).items():
        if value == FROM_PINS:
            section, field = PIN_SOURCE.get(key, ("", ""))
            if not section:
                raise LaunchError(f"{key}: marked FROM_PINS but no pin is mapped to it")
            resolved = (pins or {}).get(section, {}).get(field)
            if resolved in (None, "", 0):
                unresolved.append(f"--{key} (pins.toml {section}.{field})")
                continue
            argv += [f"--{key}", str(resolved)]
        elif value == FROM_PROFILE:
            field = PROFILE_SOURCE.get(key)
            if field is None:
                raise LaunchError(f"{key}: marked FROM_PROFILE but no profile field is mapped")
            resolved = getattr(profile, field, None) if profile is not None else None
            if not resolved:
                if key in OPTIONAL_WHEN_ZERO and profile is not None:
                    continue            # omitted on purpose; see OPTIONAL_WHEN_ZERO
                unresolved.append(f"--{key} (profile {field})")
                continue
            argv += [f"--{key}", str(resolved)]
        elif isinstance(value, bool):
            # vLLM's boolean flags are presence flags; False means omit, not
            # `--flag false`.
            if value:
                argv.append(f"--{key}")
        else:
            argv += [f"--{key}", str(value)]

    if unresolved:
        raise LaunchError(
            "these values are unresolved, so the replica would not be running "
            "the configuration a result is labelled with:\n  "
            + "\n  ".join(unresolved)
        )
    return argv


def environment(manifest: dict, pins: dict | None) -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(manifest["gpu"])
    for key, value in (manifest.get("env") or {}).items():
        env[key] = str(value)
    if pins:
        tokenizer = pins.get("tokenizer") or {}
        if tokenizer.get("repo"):
            env["ORCH_TOKENIZER"] = str(tokenizer["repo"])
            env["ORCH_TOKENIZER_REVISION"] = str(tokenizer.get("revision") or "")
    return env


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--engine", required=True, type=Path)
    ap.add_argument("--profile", default="normal")
    ap.add_argument("--print", dest="show", action="store_true",
                    help="print the command instead of running it")
    ap.add_argument("--allow-unpinned", action="store_true",
                    help="render with the gaps named, for review. Refuses to exec.")
    ap.add_argument("--pins", type=Path, default=None)
    ap.add_argument("--profiles", type=Path, default=None)
    args = ap.parse_args(argv)

    manifest = load_manifest(args.engine)

    pins_data: dict | None = None
    profile: object | None = None
    problems: list[str] = []
    try:
        pins_data = pinmod.require(args.pins)
    except pinmod.PinError as exc:
        problems.append(str(exc))
    try:
        profile = pinmod.require_profile(args.profile, args.profiles)
    except pinmod.PinError as exc:
        problems.append(str(exc))

    if problems and not args.allow_unpinned:
        for problem in problems:
            print(problem, file=sys.stderr)
        print(
            "\nRefusing to launch. Fill cluster/pins.toml and derive "
            "cluster/profiles.toml on the box first, or pass --allow-unpinned "
            "--print to review the shape of the command.",
            file=sys.stderr,
        )
        return 2

    model = (pins_data or {}).get("model", {}).get("repo", "")
    try:
        argv_out = render(manifest, pins=pins_data, profile=profile, model=model)
    except LaunchError as exc:
        if not args.allow_unpinned:
            print(str(exc), file=sys.stderr)
            return 2
        print(f"# incomplete, for review only:\n# {exc}".replace("\n", "\n# "))
        return 0

    env = environment(manifest, pins_data)
    line = f"CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']} " + shlex.join(argv_out)
    if args.show or args.allow_unpinned:
        print(line)
        if args.allow_unpinned:
            print("# --allow-unpinned: this was rendered for review and will not be run.",
                  file=sys.stderr)
        return 0
    print(f"launching {manifest['name']} on GPU {manifest['gpu']}: {line}", flush=True)
    os.execvpe(argv_out[0], argv_out, env)
    return 0            # unreachable


if __name__ == "__main__":
    raise SystemExit(main())
