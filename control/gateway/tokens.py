"""Counting prompt tokens exactly, or admitting that it was not done.

Defect 5 was `len(text) // 4` sitting under every admission gate. A gate on a
character heuristic is a gate on the wrong number: Qwen's tokenizer puts
English prose near 4 characters per token but code, JSON and tool schemas - all
of which an agent harness sends constantly - run far denser, so the heuristic
under-counts exactly the traffic this lab generates.

The plan's fix was "the harness sends `prompt_tokens`". **That turned out not
to be reachable from the harness side.** TinyHarness pins per-provider request
fields through `extra_body`, which is static for the provider; there is no
per-call hook that could carry a count, and patching the client is out of
scope by the plan's own terms. So the count is taken here instead, with the
tokenizer whose revision `cluster/pins.toml` pins - which is better anyway,
because it is the same tokenizer the engine will use.

Three provenances, kept apart, because an estimate that cannot be told from a
measurement is worse than no estimate:

* the caller sent `prompt_tokens` -> measured
* this module tokenized the text -> measured
* neither -> the heuristic, and `orch_token_estimate_fallback_total` counts it

On a laptop with no tokenizer installed and no model downloaded, the third
case is the normal one. It is meant to be loud, not hidden.
"""

from __future__ import annotations

import os
from typing import Any, Callable, Protocol

#: Set by `pins.toml` at deploy time: the tokenizer repo and the revision SHA.
TOKENIZER_ENV = "ORCH_TOKENIZER"
REVISION_ENV = "ORCH_TOKENIZER_REVISION"

_UNSET = object()
_cached: Any = _UNSET


class Tokenizer(Protocol):
    def encode(self, text: str) -> list[int]: ...


def _load() -> Any:
    """Load the pinned tokenizer, or return None.

    Never downloads implicitly: a revision must be pinned, and the model must
    already be in the local cache. An admission gate is not the place to
    discover that the network is down.
    """
    name = os.environ.get(TOKENIZER_ENV, "").strip()
    if not name:
        return None
    revision = os.environ.get(REVISION_ENV, "").strip()
    if not revision:
        # An unpinned tokenizer can change under the run, which would silently
        # change every gate. Refusing is the safer failure.
        raise TokenizerUnpinned(
            f"{TOKENIZER_ENV} is set to {name!r} but {REVISION_ENV} is empty; "
            "an unpinned tokenizer would change every gate without warning"
        )
    try:
        from transformers import AutoTokenizer  # type: ignore[import-not-found]
    except Exception:
        return None
    try:
        return AutoTokenizer.from_pretrained(
            name, revision=revision, local_files_only=True
        )
    except Exception:
        return None


class TokenizerUnpinned(RuntimeError):
    """A tokenizer was named without a revision."""


def tokenizer(*, refresh: bool = False) -> Any:
    global _cached
    if refresh or _cached is _UNSET:
        _cached = _load()
    return _cached


def set_tokenizer(obj: Any) -> None:
    """Inject one. Used by tests, and by a run that loads it itself."""
    global _cached
    _cached = obj


def count(text: str) -> int | None:
    """Exact token count, or None when no tokenizer is available."""
    tok = tokenizer()
    if tok is None:
        return None
    try:
        return max(1, len(tok.encode(text)))
    except Exception:
        # A tokenizer that throws is not a reason to refuse traffic; it is a
        # reason to fall back and say so.
        return None


def prompt_tokens(payload: dict, text: str) -> tuple[int, bool]:
    """Return (tokens, measured).

    `measured` False means every gate below this ran on the heuristic.
    """
    sent = payload.get("prompt_tokens")
    if sent is not None:
        return max(1, int(sent)), True
    exact = count(text)
    if exact is not None:
        return exact, True
    return max(16, max(1, len(text) // 4)), False
