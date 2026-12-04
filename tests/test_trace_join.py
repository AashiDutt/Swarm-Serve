"""The join key, end to end, through the real HTTP server.

This is the P0 gate "the gateway provider reaches a stub with X-Agent-ID
logged". It is worth an end-to-end test rather than a unit test because the
thing that can quietly fail is the plumbing: `send_ids` not set, the header
name misspelled, the handler not passing its headers on, the record written on
one return path out of six. Every one of those leaves a green unit test and an
unjoinable trace.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from app.harness.provider import (
    BATCH,
    INTERACTIVE,
    ProviderError,
    check,
    load_providers,
    read_tables,
)
from control.gateway import serve as serve_mod
from control.gateway.identity import Identity, from_headers
from control.gateway.metrics import METRICS
from control.observability.joinlog import SCHEMA, JoinLog


# ---- parsing the headers ------------------------------------------------

def test_the_agent_id_is_read_whatever_its_casing() -> None:
    """TinyHarness sends `X-Agent-ID`. A dict's `.get` is case-sensitive and
    `"x-agent-id".title()` is `X-Agent-Id`, which does not match."""
    for key in ("X-Agent-ID", "x-agent-id", "X-AGENT-ID"):
        assert from_headers({key: "s-lead"}) == Identity(agent="s-lead")


def test_a_caller_with_no_agent_id_gets_no_identity() -> None:
    """None is a real answer. A load generator has no agent, and inventing an
    id for it would join its requests to somebody else's trace."""
    assert from_headers({"content-type": "application/json"}) is None
    assert from_headers({}) is None
    assert from_headers(None) is None


def test_every_header_tinyharness_sends_is_read() -> None:
    ident = from_headers(
        {
            "X-Session-ID": "s1",
            "X-Agent-ID": "s1-solver-2",
            "X-Parent-Agent-ID": "s1-lead",
            "X-Agent-Role": "subagent",
            "X-Agent-Name": "solver",
            "X-Task": "optimize",
            "X-Policy-Version": "v3",
        }
    )
    assert ident == Identity(
        agent="s1-solver-2", session="s1", parent="s1-lead",
        role="subagent", name="solver", task="optimize", policy_version="v3",
    )


# ---- the provider config ------------------------------------------------

def test_the_redirect_is_config_only() -> None:
    """Nothing in TinyHarness is patched: every key is a field its own
    `Provider` model already accepts, so this loads or it does not."""
    providers = check()
    assert set(providers) == {INTERACTIVE, BATCH}
    assert all(p.base_url.endswith("/v1") for p in providers.values())


def test_both_providers_send_the_ids() -> None:
    assert all(p.send_ids for p in load_providers().values())


def test_the_optimizer_is_a_different_tenant_from_the_traffic_it_measures() -> None:
    """Defect 6 was one bucket for the fleet. Fixing it only means something
    if the optimizer's own load is shed before the interactive load."""
    providers = load_providers()
    assert providers[INTERACTIVE].extra_body["tenant"] == "interactive"
    assert providers[BATCH].extra_body["tenant"] == "batch"
    # Lower priority wins under vLLM's priority scheduling.
    assert providers[BATCH].extra_body["priority"] > providers[INTERACTIVE].extra_body["priority"]


def test_sampling_is_pinned_including_the_seed(tmp_path) -> None:
    """An unseeded run is not reproducible even at temperature 0: continuous
    batching changes the order of the reduction."""
    for p in load_providers().values():
        assert p.extra_body["seed"] == 0
        assert p.extra_body["temperature"] == 0.2
        assert p.extra_body["top_p"] == 0.9


@pytest.mark.parametrize(
    "old, new, message",
    [
        ("send_ids = true", "send_ids = false", "send_ids"),
        ('api_key_env = ""', 'api_key_env = "GATEWAY_KEY"', "api_key_env"),
    ],
)
def test_a_configuration_that_would_measure_nothing_is_refused(
    tmp_path, old, new, message
) -> None:
    text = (Path("app/harness/providers.toml")).read_text()
    path = tmp_path / "p.toml"
    path.write_text(text.replace(old, new, 1))
    with pytest.raises(ProviderError, match=message):
        check(path)


def test_unpinned_sampling_is_refused(tmp_path) -> None:
    text = Path("app/harness/providers.toml").read_text()
    broken = text.replace("temperature = 0.2, top_p = 0.9, seed = 0, ", "", 1)
    path = tmp_path / "p.toml"
    path.write_text(broken)
    with pytest.raises(ProviderError, match="sampling is not pinned"):
        check(path)


def test_one_tenant_for_both_providers_is_refused(tmp_path) -> None:
    text = Path("app/harness/providers.toml").read_text()
    broken = text.replace('tenant = "batch"', 'tenant = "interactive"', 1)
    path = tmp_path / "p.toml"
    path.write_text(broken)
    with pytest.raises(ProviderError, match="one tenant"):
        check(path)


def test_the_config_has_no_secret_in_it() -> None:
    """It is committed, so this must stay true."""
    text = Path("app/harness/providers.toml").read_text().lower()
    for word in ("api_key =", "token =", "sk-", "secret ="):
        assert word not in text


# ---- the join log -------------------------------------------------------

class _Req:
    id = "r1"
    tenant = "batch"
    priority = 1
    prompt_tokens = 10
    tokens_measured = True
    max_new_tokens = 50
    prefix_hash = "ab"
    identity: Identity | None = Identity(agent="s-lead", session="s")


def _lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_the_log_names_its_schema_and_its_join_key(tmp_path) -> None:
    log = JoinLog(tmp_path / "j.jsonl")
    log.record(_Req(), status=200, reason=None, pod="engine-0", gateway_s=0.01)
    header = _lines(tmp_path / "j.jsonl")[0]
    assert header["schema"] == SCHEMA
    assert header["join_key"] == "agent_id"


def test_no_per_request_gpu_figure_is_recorded(tmp_path) -> None:
    """Acceptance criterion 15. Infrastructure stays in Prometheus, where it
    is a fleet-level series."""
    log = JoinLog(tmp_path / "j.jsonl")
    log.record(_Req(), status=200, reason=None, pod="engine-0", gateway_s=0.01)
    body = _lines(tmp_path / "j.jsonl")[1]
    for forbidden in ("gpu_util", "gpu_memory", "gpu_seconds", "sm_occupancy"):
        assert forbidden not in body
    assert "No per-request GPU attribution" in _lines(tmp_path / "j.jsonl")[0]["note"]


def test_a_call_that_cannot_be_joined_says_so(tmp_path) -> None:
    log = JoinLog(tmp_path / "j.jsonl")
    req = _Req()
    req.identity = None
    log.record(req, status=503, reason="kv_pressure", pod=None, gateway_s=0.002)
    body = _lines(tmp_path / "j.jsonl")[1]
    assert body["attributed"] is False
    assert body["agent_id"] is None
    assert "cannot be joined" in body["unattributable"]
    assert log.unattributed == 1


def test_each_line_is_flushed_as_it_is_written(tmp_path) -> None:
    path = tmp_path / "j.jsonl"
    log = JoinLog(path)
    for i in range(3):
        req = _Req()
        req.id = f"r{i}"
        log.record(req, status=200, reason=None, pod="p", gateway_s=0.0)
        assert len(_lines(path)) == i + 2       # the header, plus one per request


# ---- the whole path ------------------------------------------------------

@pytest.fixture()
def gateway_server(tmp_path, monkeypatch):
    """The real gateway, on a loopback port, with FakeWorkers behind it."""
    monkeypatch.setenv("ORCH_JOIN_LOG", str(tmp_path / "join.jsonl"))
    gw, metrics = serve_mod.build_gateway()
    serve_mod.Handler.gateway = gw
    serve_mod.Handler.metrics = metrics
    serve_mod.Handler.overflow = serve_mod.Overflow(local=gw)
    server = ThreadingHTTPServer(("127.0.0.1", 0), serve_mod.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1", gw, tmp_path / "join.jsonl"
    finally:
        server.shutdown()
        server.server_close()


def _call(base_url: str, provider_name: str, session: str, agent: str) -> None:
    """One real TinyHarness model call at the gateway."""
    from tinyharness.llm import identity as th_identity
    from tinyharness.llm.client import LLMClient

    provider = load_providers()[provider_name].model_copy(update={"base_url": base_url})
    client = LLMClient(provider, api_key="", model="text")

    async def go() -> None:
        th_identity.CURRENT.set(
            th_identity.child(th_identity.for_session(session), agent)
        )
        await client.one_shot("Say the word tabby.")

    asyncio.run(go())


def test_a_real_tinyharness_call_arrives_joinable(gateway_server) -> None:
    """The P0 gate. A real client, the real server, the real header."""
    base_url, _gw, log_path = gateway_server
    _call(base_url, INTERACTIVE, "sess-1", "solver")

    body = _lines(log_path)[1]
    assert body["attributed"] is True
    assert body["agent_id"] == "sess-1-solver-1"
    assert body["parent_agent_id"] == "sess-1-lead"
    assert body["session_id"] == "sess-1"
    assert body["agent_role"] == "subagent"
    assert body["agent_name"] == "solver"
    assert body["status"] == 200


def test_the_pinned_policy_version_travels_with_the_request(gateway_server) -> None:
    base_url, _gw, log_path = gateway_server
    _call(base_url, INTERACTIVE, "sess-2", "solver")
    assert _lines(log_path)[1]["policy_version"] == "v1"


def test_the_tenant_a_provider_claims_reaches_the_gateway(gateway_server) -> None:
    """Pinned through extra_body, which is why the per-tenant bucket can tell
    the optimizer's traffic from the traffic it is measuring."""
    base_url, _gw, log_path = gateway_server
    _call(base_url, BATCH, "sess-3", "worker")
    body = _lines(log_path)[1]
    assert body["tenant"] == "batch"
    assert body["priority"] == 1


def test_the_request_was_placed_on_a_replica(gateway_server) -> None:
    """Criterion 1: the call passed guard, admit, place and queue. The pod is
    the evidence that place ran."""
    base_url, _gw, log_path = gateway_server
    _call(base_url, INTERACTIVE, "sess-4", "solver")
    body = _lines(log_path)[1]
    assert body["pod"]
    assert body["reason"] is None
    assert body["gateway_s"] >= 0.0


def test_a_call_refused_at_the_guard_is_still_recorded(gateway_server) -> None:
    """It never reaches `Gateway.handle`, so without an explicit record it
    would be the one stage of the four that leaves no evidence."""
    import urllib.error
    import urllib.request

    base_url, _gw, log_path = gateway_server
    payload = json.dumps({"model": "not-a-model", "messages": [{"role": "user", "content": "x"}]})
    req = urllib.request.Request(
        base_url + "/chat/completions",
        data=payload.encode(),
        headers={"Content-Type": "application/json", "X-Agent-ID": "sess-5-lead"},
    )
    with pytest.raises(urllib.error.HTTPError) as caught:
        urllib.request.urlopen(req, timeout=10)
    assert caught.value.code == 400

    body = _lines(log_path)[1]
    assert body["reason"] == "model_not_allowed"
    assert body["agent_id"] == "sess-5-lead"
    assert body["status"] == 400
    # The guard rejected the body, so these are genuinely unknown.
    assert body["prompt_tokens"] is None


def test_an_unattributed_call_is_counted(gateway_server) -> None:
    import urllib.request

    base_url, _gw, log_path = gateway_server
    before = METRICS.requests_unattributed_total
    payload = json.dumps({"model": "text", "messages": [{"role": "user", "content": "x"}]})
    request = urllib.request.Request(
        base_url + "/chat/completions",
        data=payload.encode(),
        headers={"Content-Type": "application/json"},   # no X-Agent-ID
    )
    urllib.request.urlopen(request, timeout=10).read()

    assert METRICS.requests_unattributed_total == before + 1
    assert _lines(log_path)[1]["attributed"] is False


def test_the_counter_is_exposed(gateway_server) -> None:
    text = METRICS.render()
    assert "orch_requests_unattributed_total" in text
    assert "which cannot be joined" in text
