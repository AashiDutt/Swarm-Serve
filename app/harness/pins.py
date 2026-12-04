"""The pins, and the refusal that makes them worth having.

A pin file nobody checks is a comment. This module is the check: `require()`
raises unless every field acceptance criterion 2 names has a value, so an
experiment cannot quietly run against an unpinned engine and produce a number
that looks like every other number.

Blank means unpinned. That is deliberate. A plausible default - "0.11.0", say,
or a repo with no revision - would pass a glance and pin nothing, and the run
would be uncomparable in a way no artefact records.

The same module reads `profiles.toml`, where `kv_pool_tokens = 0` means the
profile was never derived from a measurement. A guessed KV pool is worse than
none: the gates would fire against a number the engine never agreed to, and
the sheds would prove nothing about scarcity.
"""

from __future__ import annotations

import hashlib
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CLUSTER = Path(__file__).resolve().parents[2] / "cluster"
PINS = CLUSTER / "pins.toml"
PROFILES = CLUSTER / "profiles.toml"

#: Fields acceptance criterion 2 requires: "image digest, model revision,
#: tokenizer, chat-template hash, tool parser, precision, sampling".
REQUIRED: tuple[tuple[str, str], ...] = (
    ("engine", "version"),
    ("engine", "image_digest"),
    ("model", "repo"),
    ("model", "revision"),
    ("model", "precision"),
    ("model", "max_model_len"),
    ("tokenizer", "repo"),
    ("tokenizer", "revision"),
    ("chat_template", "sha256"),
    ("chat_template", "tool_call_parser"),
    ("sampling", "temperature"),
    ("sampling", "top_p"),
    ("sampling", "seed"),
)

#: Sampling keys that must agree with app/harness/providers.toml. If the file
#: that labels a result and the file that is actually sent disagree, every
#: artefact is mislabelled.
SAMPLING = ("temperature", "top_p", "seed")

PROFILE_NAMES = ("normal", "constrained", "severe")


class PinError(RuntimeError):
    """A run that cannot be compared with any other run."""


@dataclass(frozen=True)
class Profile:
    name: str
    kv_pool_tokens: int
    #: Blocks for `--num-gpu-blocks-override`. 0 means no override, which is
    #: what the normal profile is: the engine's own full pool.
    kv_blocks: int
    max_num_seqs: int
    gpu_memory_utilization: float
    fraction_of_normal_kv: float
    expect_sheds: bool
    predicted_first_limiter: str

    @property
    def measured(self) -> bool:
        """Derived from a measurement.

        `kv_blocks` is not part of this: zero is the correct value for the
        normal profile, so it cannot distinguish "no override" from "never
        derived". `kv_pool_tokens` can, because every profile has a real one.
        """
        return self.kv_pool_tokens > 0 and self.max_num_seqs > 0


def read(path: Path | None = None) -> dict[str, Any]:
    return tomllib.loads((path or PINS).read_text(encoding="utf-8"))


def _blank(value: Any) -> bool:
    """`seed = 0` is a real pin; `max_model_len = 0` is not.

    So blankness is per-type rather than falsiness: an empty string is always
    unpinned, and a zero is unpinned only where zero is not a legal value.
    `seed` is excluded by the caller.
    """
    return value is None or (isinstance(value, str) and not value.strip())


def missing(path: Path | None = None) -> list[str]:
    """Which required pins are still blank. Empty means ready."""
    data = read(path)
    out: list[str] = []
    for section, key in REQUIRED:
        value = (data.get(section) or {}).get(key)
        zero_is_legal = (section, key) in {("sampling", "seed"), ("sampling", "temperature")}
        if _blank(value) or (value == 0 and not zero_is_legal):
            out.append(f"{section}.{key}")
    return out


def require(path: Path | None = None, *, providers: Path | None = None) -> dict[str, Any]:
    """The pins, or a refusal naming exactly what is unpinned."""
    gaps = missing(path)
    if gaps:
        raise PinError(
            "these pins are blank, so this run could not be compared with any "
            f"other: {', '.join(gaps)}. Fill cluster/pins.toml on the box, from "
            "what the engine and the hub report."
        )
    data = read(path)
    _check_sampling_agrees(data, providers)
    return data


def _check_sampling_agrees(data: dict[str, Any], providers: Path | None) -> None:
    from app.harness.provider import load_providers

    pinned = data.get("sampling") or {}
    for name, provider in load_providers(providers).items():
        for key in SAMPLING:
            sent = provider.extra_body.get(key)
            if sent != pinned.get(key):
                raise PinError(
                    f"cluster/pins.toml says {key}={pinned.get(key)!r} but provider "
                    f"{name} sends {sent!r}. The file that labels a result and the "
                    "file that is sent must agree, or every artefact is mislabelled."
                )


def fingerprint(path: Path | None = None) -> str:
    """A short hash of the pins, to stamp on an artefact.

    Two artefacts with the same fingerprint were produced under the same
    engine, model, template and sampling. Different fingerprints are not
    comparable, whatever else the two runs shared.
    """
    data = read(path)
    parts = [f"{s}.{k}={(data.get(s) or {}).get(k)!r}" for s, k in REQUIRED]
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:12]


# ---- profiles -----------------------------------------------------------

def profiles(path: Path | None = None) -> dict[str, Profile]:
    data = tomllib.loads((path or PROFILES).read_text(encoding="utf-8"))
    out: dict[str, Profile] = {}
    for name in PROFILE_NAMES:
        table = data.get(name)
        if table is None:
            raise PinError(f"cluster/profiles.toml has no [{name}] profile")
        out[name] = Profile(
            name=name,
            kv_pool_tokens=int(table.get("kv_pool_tokens", 0)),
            kv_blocks=int(table.get("kv_blocks", 0)),
            max_num_seqs=int(table.get("max_num_seqs", 0)),
            gpu_memory_utilization=float(table.get("gpu_memory_utilization", 0.0)),
            fraction_of_normal_kv=float(table.get("fraction_of_normal_kv", 0.0)),
            expect_sheds=bool(table.get("expect_sheds", False)),
            predicted_first_limiter=str(table.get("predicted_first_limiter", "")),
        )
    return out


def require_profile(name: str, path: Path | None = None) -> Profile:
    """A profile that was derived from a measurement, or a refusal."""
    try:
        profile = profiles(path)[name]
    except KeyError:
        raise PinError(
            f"unknown profile {name!r}; have {', '.join(PROFILE_NAMES)}"
        ) from None
    if not profile.measured:
        raise PinError(
            f"profile {name!r} is a skeleton: kv_pool_tokens="
            f"{profile.kv_pool_tokens}, max_num_seqs={profile.max_num_seqs}. "
            "Derive it from metrics/calibration.json on the box. A guessed KV "
            "pool makes the gates fire against a number the engine never agreed "
            "to, and the sheds would prove nothing."
        )
    return profile


def derive(
    measured_kv_pool_tokens: int,
    *,
    block_size: int,
    reservation_tokens: int = 0,
    seqs_at_normal: int,
    source: str = "",
) -> dict[str, dict[str, Any]]:
    """Work the three profiles out from one measured KV pool.

    `measured_kv_pool_tokens` comes from the engine's own reported
    `GPU KV cache size: N tokens`, never from `max_model_len` and never from
    the capacity table in §5. The reservation is explicit so that it appears
    in the artefact rather than being folded invisibly into the fractions.
    """
    if measured_kv_pool_tokens <= 0:
        raise PinError("the measured KV pool must be positive; this is the engine's figure")
    if seqs_at_normal <= 0:
        raise PinError("max_num_seqs at the normal profile must be positive")
    if block_size <= 0:
        raise PinError(
            "block_size must come from the engine's own cache_config_info; "
            "assuming 16 would scale every constrained pool by the wrong factor"
        )
    usable = measured_kv_pool_tokens - max(0, int(reservation_tokens))
    if usable <= 0:
        raise PinError(
            f"the reservation ({reservation_tokens}) leaves no KV pool at all"
        )
    fractions = {"normal": 1.0, "constrained": 0.40, "severe": 0.15}
    out: dict[str, dict[str, Any]] = {
        "meta": {
            "derived_from": source,
            "measured_kv_pool_tokens": int(measured_kv_pool_tokens),
            "kv_reservation_tokens": int(reservation_tokens),
            "usable_kv_pool_tokens": int(usable),
            "block_size": int(block_size),
        }
    }
    for name, fraction in fractions.items():
        # Halve the decode slots at constrained, and make them small at
        # severe, so that KV becomes the binding constraint rather than
        # staying behind the slot limit as it does at normal.
        seqs = {
            "normal": seqs_at_normal,
            "constrained": max(1, seqs_at_normal // 2),
            "severe": max(1, seqs_at_normal // 6),
        }[name]
        tokens = int(usable * fraction)
        out[name] = {
            "gpu_memory_utilization": 0.85,
            "fraction_of_normal_kv": fraction,
            "kv_pool_tokens": tokens,
            # No override at normal: its pool is the engine's own, which is
            # the thing that was measured. Elsewhere the pool is set directly
            # rather than by starving the allocator, so that the memory layout
            # is identical across profiles and KV is the only difference.
            "kv_blocks": 0 if name == "normal" else max(1, tokens // block_size),
            "max_num_seqs": seqs,
            "expect_sheds": name != "normal",
            "predicted_first_limiter": "decode_slots" if name == "normal" else "kv",
        }
    return out
