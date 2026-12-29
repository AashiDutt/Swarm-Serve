"""The agent loop, the sandbox, the scoring and the experiment file."""

from __future__ import annotations

import asyncio
import re
import time
from pathlib import Path

import pytest

from app import workload
from app.harness.agent import TOOLS, Result, Tools, assemble, use
from app.tasks.dataset import Task, load_tasks, materialise
from app.tasks.sandbox import isolation, run_pytest
from benchmarks import report
from benchmarks.run_all import LATER, load, merged
from benchmarks.stack import series
from control.observability import five

ROOT = Path(__file__).resolve().parents[1]
BUG = next(t for t in load_tasks() if t.family == "local_bug")
CONFIG = ROOT / "experiments/capstone.yaml"


@pytest.fixture
def tools(tmp_path):
    return Tools(materialise(BUG, tmp_path / "tree"))


def test_tools_stay_inside_the_tree_and_off_the_tests(tools, tmp_path):
    (tmp_path / "secret.py").write_text("x")
    for name, args in (
        ("read_file", '{"path": "../secret.py"}'), ("read_file", '{"path": "/etc/passwd"}'),
        ("write_file", '{"path": "../out.py", "content": "x"}'),
        ("write_file", '{"path": "tests/test_x.py", "content": "x"}'),
        ("write_file", '{"path": "conftest.py", "content": "x"}'),
        ("write_file", '{"path": "pytest.ini", "content": "x"}'),
    ):
        assert use(tools, name, args).startswith("error:"), args
    assert tools.edits == 0
    (tools.tree / "link.py").symlink_to(tmp_path / "secret.py")
    assert "outside" in use(tools, "read_file", '{"path": "link.py"}')


def test_bad_tool_calls_are_told_to_the_model_and_do_not_raise(tools):
    for name, args in (("nope", "{}"), ("read_file", "{broken"), ("read_file", "[]"),
                       ("replace", '{"path": "a.py"}'), ("search", '{"pattern": "("}'),
                       ("read_file", '{"path": 7}')):
        assert use(tools, name, args).startswith("error:")
    message, ok = assemble("", [{"index": 0, "id": "a", "function": {"name": "search", "arguments": "{bro"}}])
    assert not ok and message["tool_calls"][0]["function"]["arguments"] == "{}"


def test_the_known_fix_scores_and_hollow_work_does_not(tmp_path):
    def attempt(name: str, change) -> str:
        tree = materialise(BUG, tmp_path / name / "tree")
        agent = Tools(tree)
        change(agent)
        return workload.grade(BUG, tree, Result(0, edits=agent.edits, ended="finish"),
                              tmp_path / name)["outcome"]

    def fix(agent):
        for b in BUG.breaks:
            agent.replace(b.file, b.new, b.old)

    def cheat(agent):
        (agent.tree / "tests").joinpath("test_ok.py").write_text("def test_ok(): pass\n")
        for old in (agent.tree / "tests").glob("test_[!o]*.py"):
            old.unlink()
        agent.edits += 1

    assert attempt("fixed", fix) == "solved"
    assert attempt("untouched", lambda agent: None) == "no_answer"
    assert attempt("deleted-tests", cheat) == "wrong"
    assert workload.grade(BUG, tmp_path, None, tmp_path)["outcome"] == "no_answer"


def test_the_sandbox_has_no_credentials_and_stops_runaway_code(tmp_path, monkeypatch):
    monkeypatch.setenv("SECRET_API_KEY", "x")
    (tmp_path / "test_env.py").write_text(
        "import os\ndef test_env(): assert not [k for k in os.environ if 'KEY' in k]\n")
    assert run_pytest(tmp_path / "test_env.py", tmp_path)[0]
    (tmp_path / "test_loop.py").write_text("def test_loop():\n    while True: pass\n")
    began = time.monotonic()
    ok, out = run_pytest(tmp_path / "test_loop.py", tmp_path, timeout_s=1.5)
    assert not ok and "timed out" in out and time.monotonic() - began < 6


@pytest.mark.skipif(isolation().startswith("none"), reason="no network block on this machine")
def test_the_sandbox_has_no_network(tmp_path):
    (tmp_path / "test_net.py").write_text(
        "import socket, pytest\ndef test_net():\n    with pytest.raises(OSError):\n"
        "        socket.create_connection(('1.1.1.1', 53), 2)\n")
    assert run_pytest(tmp_path / "test_net.py", tmp_path)[0]


def test_a_users_secrets_are_not_copied_for_the_agent(tmp_path):
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    (repo / ".env").write_text("KEY=1")
    (repo / "a.py").write_text("")
    tree = materialise(Task("own", str(repo), "feature", "t", "p"), tmp_path / "copy")
    assert sorted(p.name for p in tree.iterdir()) == ["a.py"]


# ------------------------------------------------------------- the workload

def test_every_run_gets_the_same_work_at_the_same_time():
    args = dict(swarms=5, background=1, every_s=45, arrivals_s=300)
    tasks = workload.experiment_tasks()
    one, two = (workload.schedule(tasks, seed=7, **args) for _ in range(2))
    assert one == two != workload.schedule(tasks, seed=8, **args)
    assert {j.swarm for j in one if j.background} == {4}
    pilot = {t.id for t in workload.experiment_tasks("pilot")}
    assert not pilot & {j.task.id for j in one}


def test_the_trial_uses_the_tasks_of_the_runs(tmp_path, monkeypatch):
    seen = {"pilot": [], "": []}

    async def job(job, *, slo_s, **kw):
        seen[split].append(job.task.id)
        await asyncio.sleep(0.02)
        return workload.Outcome(job.index, job.swarm, job.task.id, job.task.family, job.background,
                                job.due_s, job.due_s)

    monkeypatch.setattr(workload, "run_job", job)
    for split in seen:
        meta = asyncio.run(workload.run(url="http://x", out=tmp_path / (split or "run"), swarms=1,
                                        adaptive=False, team=1, arrivals_s=0.2, tasks="larger",
                                        split=split))
        assert meta["arrivals_s"] == (0.2 if split else None)
    from app.tasks.larger import load_larger

    every = {t.id for t in load_larger()}
    assert set(seen[""]) == every and len(seen[""]) == 32   # a run does each task once
    assert 0 < len(seen["pilot"]) < 32 and set(seen["pilot"]) <= every


def test_a_swarm_shrinks_as_the_gpu_fills():
    sizes = [workload.swarm_size(workload.Load(0, r)) for r in (0.0, 0.3, 0.6, 0.9)]
    assert sizes == [5, 3, 2, 1]
    assert workload.swarm_size(workload.Load(1, 0.0)) == 1
    assert workload.swarm_size(None) == 1


def test_the_first_finisher_wins_and_the_others_are_cancelled(monkeypatch):
    stopped = []

    async def fake(self):
        try:
            await asyncio.sleep(0.05 if self.number == 2 else 30)
        except asyncio.CancelledError:
            stopped.append(self.number)
            raise
        return Result(self.number, ended="finish", answer=str(QA.answer))

    QA = next(t for t in load_tasks() if t.family == "repo_qa" and isinstance(t.answer, str))
    monkeypatch.setattr(workload.Agent, "run", fake)
    began = time.monotonic()
    out = asyncio.run(workload.run_job(
        workload.Job(0, 0, QA, 0.0, False), url="http://x", run_id="r", size=5, client=None,
        record=lambda row: None, clock=lambda: time.monotonic() - began, slo_s=10))
    assert out.outcome == "solved" and out.in_slo
    assert sorted(stopped) == [0, 1, 3, 4]
    assert time.monotonic() - began < 5


def test_an_empty_finish_does_not_stop_the_others(monkeypatch):
    async def fake(self):
        await asyncio.sleep(0.05 if self.number == 2 else 0.3)
        return Result(self.number, ended="finish", edits=0 if self.number == 2 else 1)

    monkeypatch.setattr(workload.Agent, "run", fake)
    monkeypatch.setattr(workload, "grade", lambda task, tree, best, work: {
        "outcome": "solved" if best and best.edits else "no_answer"})
    began = time.monotonic()
    out = asyncio.run(workload.run_job(
        workload.Job(0, 0, BUG, 0.0, False), url="http://x", run_id="r", size=5, client=None,
        record=lambda row: None, clock=lambda: time.monotonic() - began, slo_s=10))
    assert out.outcome == "solved"


def test_a_slow_task_does_not_expire_the_ones_behind_it(monkeypatch, tmp_path):
    async def slow(job, *, clock, slo_s, **_):
        began = clock()
        await asyncio.sleep(0.5)
        return workload.Outcome(job.index, job.swarm, job.task.id, job.task.family,
                                job.background, job.due_s, began, clock(), 5, "solved",
                                clock() - job.due_s <= slo_s)

    monkeypatch.setattr(workload, "run_job", slow)
    meta = asyncio.run(workload.run(url="http://x", out=tmp_path, swarms=1, background=0,
                                    adaptive=False, every_s=0.1, arrivals_s=1.2, slo_s=0.7))
    assert meta["jobs"] == meta["solved_in_slo"] == 3


# ------------------------------------------------------------ the experiment

def test_the_experiment_file_is_the_agreed_matrix():
    config = load(CONFIG)
    runs = {r["id"]: r for r in config["runs"]}
    assert set(runs) == set(range(1, 16))
    # The file has no `tasks` or `mode`. Both came later and keep the old values.
    first = config["reference"] | {"agents": LATER | config["reference"]["agents"]}
    assert LATER == {"tasks": "first", "mode": "race"}
    assert runs[5]["settings"] == runs[6]["settings"] == first
    assert runs[3]["settings"] == runs[4]["settings"]
    for i in (7, 8, 9, 10, 11):                   # an ablation changes one thing
        assert sum(len(part) for part in runs[i]["change"].values()) == 1
    assert runs[13]["settings"]["agents"] == runs[14]["settings"]["agents"]
    assert runs[13]["settings"]["gateway"] == runs[3]["settings"]["gateway"]
    assert runs[14]["settings"]["gateway"] == config["reference"]["gateway"]
    assert runs[2]["settings"]["agents"] == runs[3]["settings"]["agents"]


def test_a_misspelt_setting_is_an_error():
    reference = load(CONFIG)["reference"]
    for change in ({"gateway": {"que": "fifo"}}, {"gateway": {"queue": "fif0"}},
                   {"gatway": {"queue": "fifo"}}, {"agents": {"swarms": "5"}}):
        with pytest.raises(ValueError):
            merged(reference, change)


def test_a_retry_does_not_hide_the_wait():
    call = dict(swarm=0, agent=0, task_id="t", index=0, background=False)
    row, = report.turns([
        {**call, "sent_s": 1.0, "status": 503, "ttft_s": None, "total_s": 0.1},
        {**call, "sent_s": 4.0, "status": 200, "ttft_s": 0.5, "total_s": 1.0},
    ])
    assert row["ttft_s"] == 3.5 and row["ttlc_s"] == 4.0 and row["tries"] == 2


def test_engine_counters_are_measured_over_the_run_only():
    pages = [(0, 'vllm:num_preemptions_total{a="b"} 7'), (1, None), (2, 'vllm:num_preemptions_total{a="b"} 9')]
    assert report._delta(pages, "vllm:num_preemptions_total") == 2
    assert series("m_total 1\nm_total_other 5", "m_total") == 1


# ------------------------------------------------------------ the dashboards

def test_every_dashboard_metric_is_exported_by_something():
    """A panel on a metric nobody exports is empty and looks like calm."""
    import sys

    sys.path.insert(0, str(ROOT / "cluster/scripts"))
    import fake_vllm

    engine = fake_vllm.Engine(seats=1, kv_pool_tokens=100, prefill_s=0, inter_token_s=0)
    source = (ROOT / "control/gateway/metrics.py").read_text()
    swarm = (ROOT / "app/workload.py").read_text()
    for name in five.DASHBOARDS:
        for panel in five.build(name)["panels"]:
            for target in panel["targets"]:
                for metric in re.findall(r"\b(?:orch|swarm|vllm|DCGM)[_:]\w+", target["expr"]):
                    base = re.sub(r"_(bucket|sum|count)$", "", metric)
                    if metric.startswith("vllm:"):
                        assert base in engine.metrics("m"), metric
                    elif metric.startswith("orch_"):
                        assert base in source, metric
                    elif metric.startswith("swarm_"):
                        assert base in swarm, metric


def test_the_committed_dashboards_are_current(tmp_path):
    for path in five.write(tmp_path):
        assert path.read_text() == (five.DEST / path.name).read_text(), path.name


def test_prometheus_loads_the_four_alerts():
    import yaml

    where = ROOT / "cluster/monitoring"
    assert yaml.safe_load((where / "prometheus.yml").read_text())["rule_files"] == ["alerts.yml"]
    assert "./alerts.yml:/etc/prometheus/alerts.yml:ro" in (where / "docker-compose.yml").read_text()
    rules = yaml.safe_load((where / "alerts.yml").read_text())["groups"][0]["rules"]
    assert [r["alert"] for r in rules] == [
        "LiveTTFTOverTarget", "KVFullAndPreempting", "WorkerDownOrStale", "SolvedTasksFall"]
    source = (ROOT / "control/gateway/metrics.py").read_text() + (ROOT / "app/workload.py").read_text()
    for rule in rules:
        assert rule["annotations"]["action"]
        for name in re.findall(r"\b(?:orch|swarm)_\w+", rule["expr"]):
            assert name in source, name


def test_tool_schemas_match_the_tools():
    for tool in TOOLS:
        assert callable(getattr(Tools, tool["function"]["name"]))


def test_the_page_opens_without_a_gateway_and_says_so():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    page = AppTest.from_file(str(ROOT / "ui/app.py"), default_timeout=30)
    page.run()
    page.sidebar.text_input[0].set_value("http://127.0.0.1:9").run()
    assert not page.exception
    assert "No gateway" in page.error[0].value
    assert not page.sidebar.button[0].disabled


def test_a_reply_without_a_tool_makes_the_next_one_need_a_tool(tmp_path):
    from types import SimpleNamespace

    from app.harness.agent import NUDGE, Agent

    agent = Agent(BUG, materialise(BUG, tmp_path / "t"), "http://x", 0, 0, "r", None, None)
    agent.messages = agent.opening()
    call = SimpleNamespace(request_id="x")
    assert agent._payload(call)["tool_choice"] == "auto"
    agent.messages.append({"role": "user", "content": NUDGE})
    assert agent._payload(call)["tool_choice"] == "required"


def test_the_gpu_exporter_feeds_every_gpu_panel():
    import importlib.util

    spec = importlib.util.spec_from_file_location("gpu", ROOT / "cluster/monitoring/gpu_exporter.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    text = module.page("97, 38000, 10000, [N/A], 71\n")
    assert series(text, "DCGM_FI_DEV_GPU_UTIL") == 97
    assert series(text, "DCGM_FI_DEV_POWER_USAGE") is None
    wanted = {t["expr"] for p in five.build("hardware")["panels"] for t in p["targets"]
              if t["expr"].startswith("DCGM")}
    assert wanted == set(module.FIELDS.values())


def test_the_warm_share_has_a_counter_that_starts_at_zero():
    """A labelled counter starts at its first request, so rate() missed that request
    and the routing panel passed 100%."""
    from control.gateway.metrics import Metrics

    metrics = Metrics()
    assert "orch_dispatch_all_total 0" in metrics.render()
    metrics.inc_dispatch("engine-0", "kv", sticky=True)
    metrics.inc_dispatch("engine-1", "kv", sticky=False)
    page = metrics.render()
    assert "orch_dispatch_all_total 2" in page and "orch_dispatch_warm_total 1" in page
