from __future__ import annotations

import os
from dataclasses import dataclass, field

#: Default reservation when the caller names none.
DEFAULT_NEW_TOKENS = 512

#: The largest reservation a caller may make. It used to be 512 and it used
#: to CLAMP: a caller asking for 1,024 got 512, with no refusal, no warning
#: and nothing in the record. Three things followed.
#:
#: * The reply came back truncated, so parse_ok failed on a diff that was cut
#:   in half, and the model was blamed for a limit the gateway imposed.
#: * Admission reserved 512 while the caller expected 1,024, so the capacity
#:   arithmetic was done on a number nobody had asked for.
#: * "max_tokens is a reservation, not a hint" was not true of this gateway.
#:
#: It now refuses instead, and the ceiling is the engine's own context window
#: rather than an app-level constant, because that is the bound that actually
#: exists. ORCH_MAX_MODEL_LEN keeps it in step with the engine.
MAX_NEW_TOKENS = int(os.environ.get("ORCH_MAX_MODEL_LEN", 16384))
# An agent turn carrying a system prompt, a tool schema and a few files runs
# to 4,000 tokens, which is roughly 16,000 characters. The old 8,000 limit
# rejected every one of them at the door. Characters are a crude proxy, kept
# only as a cheap sanity bound on absurd payloads; the real controls are the
# per-tenant token bucket and the workflow budget below.
MAX_PROMPT_CHARS = 40_000
# Ceiling on the tokens one workflow (one task, all its agents) may request.
# Guards against a runaway swarm in a way a per-request limit cannot.
MAX_WORKFLOW_TOKENS = 120_000
_ALIASES = frozenset({"text", "vision"})

@dataclass(frozen=True)
class Guard:
    ok: bool
    status: int = 200
    reason: str = "ok"
    message: str = ""
    payload: dict = field(default_factory=dict)

def allowed_models() -> set[str]:
    text = os.environ.get("TEXT_MODEL") or os.environ.get("LOCAL_MODEL") or "Qwen/Qwen2.5-3B-Instruct"
    vision = os.environ.get("VISION_MODEL") or "Qwen/Qwen2.5-VL-3B-Instruct"
    return set(_ALIASES) | {text, vision}

def inspect(payload: dict) -> Guard:
    body = dict(payload)
    model = str(body.get("model") or "")
    if model not in allowed_models():
        return Guard(False, 400, "model_not_allowed", f"model {model!r} not in local vLLM allowlist", body)

    tokens = body.get("max_tokens", body.get("max_new_tokens"))
    if tokens is None:
        body["max_tokens"] = DEFAULT_NEW_TOKENS
        tokens = DEFAULT_NEW_TOKENS
    if tokens is not None:
        try:
            n = int(tokens)
        except (TypeError, ValueError):
            return Guard(False, 400, "bad_max_tokens", "max_tokens must be an int", body)
        if n <= 0:
            return Guard(False, 400, "bad_max_tokens", "max_tokens must be > 0", body)
        if n > MAX_NEW_TOKENS:
            # Refuse, do not shrink. A truncated answer is worse than a
            # refused one: the caller cannot tell it happened, and the
            # reservation the gateway then plans with is not the one asked
            # for. The gateway's own over_model_len check narrows this
            # further, against prompt + reservation together.
            return Guard(
                False,
                400,
                "max_tokens_too_large",
                f"max_tokens {n} exceeds the {MAX_NEW_TOKENS} token ceiling",
                body,
            )

    text = _message_text(body)
    if len(text) > MAX_PROMPT_CHARS:
        return Guard(False, 400, "prompt_too_long", f"prompt > {MAX_PROMPT_CHARS} chars", body)

    # A swarm can spend far more than any single turn reveals, so the workflow
    # carries its own running total and is refused as a whole.
    spent = body.get("workflow_tokens_spent")
    if spent is not None:
        try:
            used = int(spent)
        except (TypeError, ValueError):
            return Guard(False, 400, "bad_workflow_tokens",
                         "workflow_tokens_spent must be an int", body)
        if used > MAX_WORKFLOW_TOKENS:
            return Guard(False, 400, "workflow_budget_exhausted",
                         f"workflow used {used} > {MAX_WORKFLOW_TOKENS} tokens", body)
    if not _is_vision(model, body) and not text.strip():
        return Guard(False, 400, "empty_prompt", "text model needs a prompt", body)
    if _is_vision(model, body) and not _has_image(body):
        return Guard(False, 400, "vision_needs_image", "vision model needs an image part", body)

    body.setdefault("tenant", "lab")
    return Guard(True, payload=body)

def _is_vision(model: str, payload: dict) -> bool:
    raw = model.lower()
    if raw == "vision" or "-vl" in raw or "vision" in raw:
        return True
    return _has_image(payload)

def _message_text(payload: dict) -> str:
    parts: list[str] = []
    for msg in payload.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if isinstance(content, str):
            parts.append(content)
            continue
        if not isinstance(content, list):
            continue
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
    if payload.get("prompt"):
        parts.append(str(payload["prompt"]))
    return "\n".join(parts)

def _has_image(payload: dict) -> bool:
    for msg in payload.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if isinstance(item, dict) and item.get("type") in ("image_url", "image"):
                return True
    return False
