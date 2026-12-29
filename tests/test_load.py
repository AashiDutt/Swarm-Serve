from __future__ import annotations

import importlib.util
import json
import random
import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]


def test_the_crew_flood_uses_our_gateway() -> None:
    crew = (ROOT / "app" / "crew_flood.py").read_text()
    assert "/chat/completions" in crew and "8080" in crew
    assert "sk-lab" not in crew and "crewai" not in crew.lower() and "OPENAI" not in crew
    serve = (ROOT / "control" / "gateway" / "serve.py").read_text()
    assert "from app.guardrails import inspect" in serve and "prepare_chat" in serve


def test_a_turn_looks_like_an_agent_step_and_passes_the_guardrails() -> None:
    from app.guardrails import inspect
    from benchmarks.load import KINDS, turn

    rng = random.Random(1)
    bodies = {k: [turn(k, rng=rng) for _ in range(2)] for k in KINDS}
    for kind, (one, two) in bodies.items():
        assert inspect(one).ok, kind
        assert one["messages"][0] == two["messages"][0]              # shared, can be cached
        assert one["messages"][1]["content"][:32] != two["messages"][1]["content"][:32]
    assert len(str(bodies["long"][0])) > 3 * len(str(bodies["step"][0]))


def test_the_slowest_request_is_counted() -> None:
    """A step that ends while requests are open must wait for them."""
    import asyncio

    import httpx

    from benchmarks.load import Users, summary

    async def slow(request):
        await asyncio.sleep(0.3)
        chunk = {"choices": [{"delta": {"content": "x"}}]}
        return httpx.Response(200, text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n")

    async def go():
        async with Users("http://x") as users:
            await users.client.aclose()
            users.client = httpx.AsyncClient(transport=httpx.MockTransport(slow))
            users.add(3, "short", "live")
            await asyncio.sleep(0.05)
            ended = users.now
            await users.leave("live")
            return [r for r in users.rows if r["at"] < ended]

    rows = asyncio.run(go())
    assert summary(rows)["served"] == 3 and summary(rows)["ttft_p50_s"] >= 0.3


def _locustfile(monkeypatch):
    """The file with a small copy of the parts of Locust that it uses."""
    fired = []
    fake = SimpleNamespace(
        HttpUser=object, between=lambda a, b: None, task=lambda f: f,
        events=SimpleNamespace(request=SimpleNamespace(fire=lambda **kw: fired.append(kw))))
    monkeypatch.setitem(sys.modules, "locust", fake)
    spec = importlib.util.spec_from_file_location("locustfile", ROOT / "app/locustfile.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, fired


class _Answer:
    def __init__(self, status: int, lines: list[str], error: dict | None = None) -> None:
        self.status_code, self.lines, self.error = status, lines, error
        self.elapsed, self.text, self.ended = timedelta(seconds=0.5), "", None
        self.headers = {"Retry-After": "10"} if error else {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None

    def json(self):
        return {"error": self.error}

    def iter_lines(self, decode_unicode=False):
        return iter(self.lines)

    def success(self):
        self.ended = "success"

    def failure(self, why):
        self.ended = why


def test_locust_sends_live_long_and_background_streams(monkeypatch) -> None:
    module, fired = _locustfile(monkeypatch)
    waits = []
    monkeypatch.setattr(module.time, "sleep", waits.append)
    word = "data: " + json.dumps({"choices": [{"delta": {"content": "x"}}]})
    broken = "data: " + json.dumps({"error": {"code": "no_eligible_pod"}})
    cases = [(module.LiveAgent, _Answer(200, [word, "data: [DONE]"]), "success"),
             (module.LongPrompt, _Answer(503, [], {"code": "kv_pressure"}), "success"),
             (module.Background, _Answer(200, [word, broken]), "no_eligible_pod"),
             (module.LiveAgent, _Answer(200, []), "no token")]
    tenants = []
    for kind, answer, ended in cases:
        user = kind()

        def post(path, *, json, headers, name, stream, catch_response, answer=answer):
            assert path == "/v1/chat/completions" and stream and json["stream"]
            tenants.append(json["tenant"])
            return answer

        user.client = SimpleNamespace(post=post)
        user.step()
        assert answer.ended == ended
    assert tenants[:3] == ["locust-live", "locust-long", "batch-locust"]
    assert [f["request_type"] for f in fired] == ["first token", "503 kv_pressure"]
    assert fired[0]["response_time"] >= 500
    assert len(waits) == 1 and 10 <= waits[0] <= 12.5       # only the refused user waits


def test_a_client_never_comes_back_before_retry_after() -> None:
    from app.retry import retry_wait

    waits = [retry_wait("10") for _ in range(200)]
    assert min(waits) >= 10 and max(waits) <= 12.5
    assert len(set(waits)) > 100                            # not all at the same time
    assert 1 <= retry_wait(None) <= 1.25 and 1 <= retry_wait("Wed, 21 Oct") <= 1.25
    assert retry_wait("9999") <= 75


def test_two_folders_two_entrypoints() -> None:
    assert (ROOT / "control" / "gateway" / "harness.py").is_file()
    assert (ROOT / "control" / "gateway" / "repl.py").is_file()
    assert (ROOT / "app" / "locustfile.py").is_file()
    assert (ROOT / "app" / "crew_flood.py").is_file()
    assert (ROOT / "app" / "guardrails.py").is_file()
    assert (ROOT / "app" / "edge_harness.py").is_file()
    assert not (ROOT / "app.py").exists()
    assert not (ROOT / "fakeworker").exists()
    assert not (ROOT / "load").exists()

def test_gateway_tools_do_not_import_the_app_front_door() -> None:
    repl = (ROOT / "control" / "gateway" / "repl.py").read_text()
    harness = (ROOT / "control" / "gateway" / "harness.py").read_text()
    for src in (repl, harness):
        assert "locust" not in src.lower()
        assert "crewai" not in src.lower()
        assert "open-webui" not in src.lower()
