"""One test per gate changed by defects 2 to 6.

Each of these would have passed vacuously before the fix, because the
constant under test could never be reached.
"""

from __future__ import annotations

import pytest

from app.guardrails import MAX_PROMPT_CHARS, MAX_WORKFLOW_TOKENS, inspect
from control.gateway.admission import DEFAULT_TENANT_TOKENS, Gateway
from control.gateway.metrics import METRICS
from control.gateway.types import STICKY_TAU, Request, Snapshot, request_from_openai
from control.router.pools import FakeWorker, parse_vllm_metrics
from control.router.router import Router
from control.store.cache import reset_store


@pytest.fixture(autouse=True)
def clean():
    reset_store()
    METRICS.reset()
    yield
    reset_store()


def _gw(**kw) -> Gateway:
    w = FakeWorker("w0", kv_capacity=2_000_000)
    return Gateway(Router([w], [w]), **kw)


def _req(tenant: str, n_in: int = 1000, n_out: int = 100) -> Request:
    return Request(
        id=f"{tenant}-1", arrival_t=0.0, priority=0, prompt_tokens=n_in,
        max_new_tokens=n_out, prefix_hash=None, timeout_s=600.0, tenant=tenant,
        tokens_measured=True,
    )


# ---- defect 6: one bucket for the fleet was not a fairness policy ----

def test_tenants_have_separate_budgets() -> None:
    gw = _gw()
    assert gw.limit_for("interactive") == DEFAULT_TENANT_TOKENS["interactive"]
    assert gw.limit_for("batch") == DEFAULT_TENANT_TOKENS["batch"]
    assert gw.limit_for("somebody_else") == gw.tokens_per_min
    assert gw.limit_for("batch") < gw.limit_for("interactive")


def test_a_greedy_batch_tenant_cannot_starve_the_interactive_one() -> None:
    """The optimizer runs as `batch`. This is the test that says it cannot
    take the GPU away from a live user turn."""
    gw = _gw()
    # Under the context window on purpose. A 30,000-token prompt is now
    # refused at the door as over_model_len before any budget is consulted,
    # which is correct and would make this test measure the wrong gate.
    cost = 8_000

    refused_batch = 0
    for i in range(12):                      # 96k against an 80k bucket
        r = _req("batch", n_in=cost, n_out=0)
        r.id = f"batch-{i}"
        if gw.handle(r).status == 429:
            refused_batch += 1
    assert refused_batch >= 1, "batch should exhaust its own bucket"

    # Interactive is untouched by that spending.
    assert gw.handle(_req("interactive", n_in=cost, n_out=0)).status == 200


def test_an_explicit_int_still_caps_every_tenant() -> None:
    """Existing call sites pass an int meaning 'one cap for everyone'."""
    gw = _gw(tokens_per_min=10)
    assert gw.limit_for("interactive") == 10
    assert gw.limit_for("batch") == 10


# ---- defect 5: every gate rested on a character heuristic ----

def test_estimator_provenance_is_counted() -> None:
    measured = request_from_openai(
        {"model": "text", "messages": [{"role": "user", "content": "hi"}], "prompt_tokens": 1234}
    )
    assert measured.tokens_measured is True
    assert measured.prompt_tokens == 1234

    guessed = request_from_openai(
        {"model": "text", "messages": [{"role": "user", "content": "x" * 400}]}
    )
    assert guessed.tokens_measured is False
    assert guessed.prompt_tokens == 100        # len // 4

    gw = _gw()
    before = METRICS.token_estimate_fallback_total
    gw.handle(guessed)
    gw.handle(measured)
    # Exactly one of the two ran on the heuristic.
    assert METRICS.token_estimate_fallback_total == before + 1
    assert "orch_token_estimate_fallback_total" in METRICS.render()


# ---- defect 4: guardrails rejected every agent turn ----

def test_an_agent_sized_prompt_is_admitted() -> None:
    """~4,000 tokens of system prompt, tool schema and files is about 16,000
    characters. The old 8,000 limit refused it at the door."""
    body = {"model": "text", "messages": [{"role": "user", "content": "x" * 16_000}]}
    assert inspect(body).ok
    assert MAX_PROMPT_CHARS >= 16_000


def test_absurd_payloads_are_still_refused() -> None:
    body = {"model": "text", "messages": [{"role": "user", "content": "x" * (MAX_PROMPT_CHARS + 1)}]}
    g = inspect(body)
    assert not g.ok and g.status == 400 and g.reason == "prompt_too_long"


def test_a_runaway_workflow_is_refused_as_a_whole() -> None:
    """A per-request limit cannot see what a swarm spends across agents."""
    ok = {"model": "text", "messages": [{"role": "user", "content": "hi"}],
          "workflow_tokens_spent": MAX_WORKFLOW_TOKENS - 1}
    assert inspect(ok).ok

    spent = {"model": "text", "messages": [{"role": "user", "content": "hi"}],
             "workflow_tokens_spent": MAX_WORKFLOW_TOKENS + 1}
    g = inspect(spent)
    assert not g.ok and g.status == 400 and g.reason == "workflow_budget_exhausted"


# ---- defect 2: the sticky escape valve was welded open ----

def test_sticky_tau_is_a_request_count_not_a_token_count() -> None:
    """router._sticky compares STICKY_TAU against Snapshot.tokens_in_flight,
    which is waiting + running. At 10_000 the comparison was never true."""
    assert STICKY_TAU < 100

    w = FakeWorker("w0")
    r = Router([w], [w])
    req = _req("interactive", n_in=100)
    req.prefix_hash = "shared"

    hot = Snapshot(pod_id="w0", age_s=0.0, kv_free_ratio=0.9,
                   tokens_in_flight=STICKY_TAU - 1, prefix_tokens={"shared": 100})
    busy = Snapshot(pod_id="w0", age_s=0.0, kv_free_ratio=0.9,
                    tokens_in_flight=STICKY_TAU + 1, prefix_tokens={"shared": 100})

    assert r._sticky([(w, hot)], req) is w          # idle: stick
    assert r._sticky([(w, busy)], req) is None      # loaded: yield


# ---- defect 3: headroom came from a constant, not a measurement ----

def test_kv_capacity_is_read_from_the_engine() -> None:
    text = (
        '# TYPE vllm:cache_config_info gauge\n'
        'vllm:cache_config_info{block_size="16",num_gpu_blocks="111955"} 1.0\n'
        'vllm:num_requests_running 2.0\n'
    )
    parsed = parse_vllm_metrics(text)
    assert parsed["kv_capacity_tokens"] == 111955 * 16
    assert parsed["running"] == 2.0


def test_capacity_absent_is_not_silently_replaced() -> None:
    parsed = parse_vllm_metrics("vllm:num_requests_running 1.0\n")
    assert "kv_capacity_tokens" not in parsed
