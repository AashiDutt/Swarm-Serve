from __future__ import annotations

from pathlib import Path

from app.guardrails import DEFAULT_NEW_TOKENS, MAX_NEW_TOKENS, inspect
from app.edge_harness import BEHAVIORS, run_behavior
from control.gateway.serve import listed_models, prepare_chat, sse_from_completion

ROOT = Path(__file__).resolve().parents[1]

def test_unknown_cloud_model_refuses() -> None:
    g = inspect({"model": "some-cloud-model", "messages": [{"role": "user", "content": "hi"}]})
    assert not g.ok and g.status == 400 and g.reason == "model_not_allowed"

def test_local_vllm_names_pass() -> None:
    for model in ("text", "Qwen/Qwen2.5-3B-Instruct"):
        g = inspect({"model": model, "messages": [{"role": "user", "content": "GPU?"}], "max_tokens": 1_024})
        assert g.ok, model
        # Unchanged. The guard used to shrink any reservation over 512 to 512
        # without telling anyone, so the caller got a truncated answer and the
        # gateway planned with a number the caller had not asked for.
        assert g.payload["max_tokens"] == 1_024
        assert g.payload["tenant"] == "lab"


def test_an_over_ceiling_reservation_is_refused_not_shrunk() -> None:
    g = inspect({
        "model": "text",
        "messages": [{"role": "user", "content": "GPU?"}],
        "max_tokens": MAX_NEW_TOKENS + 1,
    })
    assert not g.ok
    assert g.status == 400
    assert g.reason == "max_tokens_too_large"


def test_no_reservation_still_gets_a_default() -> None:
    g = inspect({"model": "text", "messages": [{"role": "user", "content": "GPU?"}]})
    assert g.ok
    assert g.payload["max_tokens"] == DEFAULT_NEW_TOKENS

def test_empty_prompt_and_vision_without_image() -> None:
    empty = inspect({"model": "text", "messages": [{"role": "user", "content": "  "}]})
    assert not empty.ok and empty.reason == "empty_prompt"
    vision = inspect({"model": "vision", "messages": [{"role": "user", "content": "color?"}]})
    assert not vision.ok and vision.reason == "vision_needs_image"
    vl = inspect({"model": "Qwen/Qwen2.5-VL-3B-Instruct", "messages": [{"role": "user", "content": "color?"}]})
    assert not vl.ok and vl.reason == "vision_needs_image"

def test_vision_with_image_passes() -> None:
    g = inspect(
        {
            "model": "vision",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "color?"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,xx"}},
                    ],
                }
            ],
        }
    )
    assert g.ok

def test_all_local_harness_behaviors() -> None:
    for name in BEHAVIORS:
        result = run_behavior(name)
        assert result.passed, result.summary

def test_orch_lists_local_vllm_models() -> None:
    ids = {row["id"] for row in listed_models()["data"]}
    assert {"text", "vision"} <= ids

def test_sse_from_completion_is_openai_stream() -> None:
    raw = sse_from_completion(
        {"id": "r1", "model": "text", "choices": [{"message": {"content": "hello GPU"}}]}
    ).decode()
    assert raw.startswith("data: ")
    assert "[DONE]" in raw
    assert "hello GPU" in raw
    assert "chat.completion.chunk" in raw

def test_orch_serve_applies_edge_before_admit() -> None:
    status, body = prepare_chat({"model": "some-cloud-model", "messages": [{"role": "user", "content": "hi"}]})
    assert status == 400 and body["error"]["type"] == "model_not_allowed"
    status, body = prepare_chat({"model": "text", "messages": [{"role": "user", "content": "GPU?"}]})
    assert status == 200 and body["tenant"] == "lab" and body["model"] == "text"

def test_app_edge_has_no_openai_account_or_litellm() -> None:
    for name in ("guardrails.py", "edge_harness.py", "crew_flood.py"):
        text = (ROOT / "app" / name).read_text().lower()
        assert "litellm" not in text
        assert "sk-lab" not in text
        assert "force 503" not in text
    guard = (ROOT / "app" / "guardrails.py").read_text()
    harness = (ROOT / "app" / "edge_harness.py").read_text()
    for src in (guard, harness):
        assert "from gateway" not in src
        assert "import gateway" not in src
        assert "orch_" not in src


def test_guardrail_refusals_are_counted_apart_from_admission() -> None:
    from control.gateway.metrics import Metrics

    metrics = Metrics()
    metrics.inc_guard_refused("empty_prompt")
    page = metrics.render()
    assert 'orch_guard_rejected_total{reason="empty_prompt"} 1' in page
    assert "orch_requests_total 0" in page
