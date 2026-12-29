"""The worth policy: no copies, a checked plan, separate files, one second try."""

from __future__ import annotations

import asyncio
import json
import time

import httpx
import pytest

from app import workload, worth
from app.harness.agent import Agent, Claims, ToolFailed, Tools, failing_tests
from app.tasks.larger import load_larger
from app.worth import Part, check_plan, second_try
from app.workload import Job, Load, fixed_list
from benchmarks.run_all import ROOT, load
from benchmarks.work import sign_test

TASKS = {t.id: t for t in load_larger()}
KNOWN = {"a.py", "b.py", "c.py"}


def plan(*parts):
    return check_plan([{"goal": g, "files": f} for g, f in parts], KNOWN)


def test_a_plan_with_separate_files_is_divided():
    assert plan(("x", ["a.py"]), ("y", ["b.py"])) == (
        [Part("x", ("a.py",)), Part("y", ("b.py",))], "divided")


def test_parts_with_a_common_file_become_one():
    parts, kind = plan(("x", ["a.py"]), ("y", ["b.py"]), ("z", ["a.py", "b.py"]))
    assert kind == "one_part" and parts[0].files == ("a.py", "b.py")
    assert plan(("x", ["a.py"]), ("x", ["b.py"]))[1] == "one_part"


@pytest.mark.parametrize("raw", [None, [], "text", [1], [{"goal": ""}], [{"files": ["a.py"]}]])
def test_a_bad_plan_is_never_used(raw):
    assert check_plan(raw, KNOWN) == ([], "bad_plan")


def test_unknown_files_are_only_dropped_and_parts_are_limited():
    assert plan(("x", ["no.py"]), ("y", ["b.py", 3]))[0] == [Part("x"), Part("y", ("b.py",))]
    assert len(plan(*[(str(i), []) for i in range(9)])[0]) == worth.MAX_PARTS


def test_a_file_belongs_to_the_first_agent_that_changes_it(tmp_path):
    claims = Claims()
    trees = []
    for n in (0, 1):
        trees.append(tmp_path / str(n))
        trees[n].mkdir()
        (trees[n] / "a.py").write_text("x = 1\n")
    first, second = (Tools(t, claims=claims, agent=n) for n, t in enumerate(trees))
    first.replace("a.py", "1", "2")
    first.replace("a.py", "2", "3")
    with pytest.raises(ToolFailed, match="another agent"):
        second.replace("a.py", "1", "9")
    second.write_file("b.py", "y = 1\n")
    target = tmp_path / "merged"
    for n in (0, 1):
        worth.copy_owned(claims, n, trees[n], target)
    assert (target / "a.py").read_text() == "x = 3\n" and (target / "b.py").exists()
    assert claims.refused == 1 and (trees[1] / "a.py").read_text() == "x = 1\n"


def test_a_second_try_needs_a_failure_time_and_room():
    base = {"failing": frozenset({"t"}), "background": False, "left": 100, "slo_s": 200, "room": True}
    assert second_try(**base) == "run"
    for change, reason in (({"failing": frozenset()}, "tests_pass"), ({"background": True}, "background"),
                           ({"left": 10}, "no_time"), ({"room": False}, "no_room")):
        assert second_try(**base | change) == reason


def test_the_names_of_failing_tests():
    assert failing_tests("x\nFAILED tests/a.py::t - boom\nERROR tests/b.py\n1 failed") == {
        "tests/a.py::t", "tests/b.py"}


def test_every_policy_gets_the_same_work():
    a, b = fixed_list(list(TASKS.values()), seed=7), fixed_list(list(TASKS.values()), seed=8)
    assert {j.task.id for j in a} == {j.task.id for j in b} == set(TASKS)
    assert [j.task.id for j in a] != [j.task.id for j in b]
    assert sum(j.background for j in a) == 4


def test_the_sign_test():
    assert sign_test(0, 0) == 1.0 and sign_test(5, 5) == 1.0
    assert sign_test(6, 0) == pytest.approx(0.03125)


# ------------------------------------------------- a whole task, with a script

class Script:
    """Plays the model: `answer(role, messages)` gives the next tool call."""

    def __init__(self, answer):
        self.answer, self.roles, self.bodies = answer, [], []

    async def handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.roles.append(request.headers["X-Agent-Role"])
        self.bodies.append(body)
        name, args = self.answer(self.roles[-1], body["messages"])
        delta = {"tool_calls": [{"index": 0, "id": "c", "type": "function", "function": {
            "name": name, "arguments": json.dumps(args)}}]}
        lines = [{"choices": [{"delta": delta}]},
                 {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}]
        return httpx.Response(200, text="".join(f"data: {json.dumps(x)}\n\n" for x in lines))


def solve(task, answer, *, load=Load(0, 0.0), background=False, monkeypatch=None):
    monkeypatch.setattr(worth, "read_load", lambda url: load)
    script, rows = Script(answer), []
    began = time.monotonic()

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(script.handle)) as client:
            return await worth.run_worth(
                Job(0, 0, task, 0.0, background), url="http://x", run_id="r", client=client,
                record=rows.append, clock=lambda: time.monotonic() - began, slo_s=60, seed=7)

    return asyncio.run(go()), script, rows


def good_model(task, *, skip=(), divide=True):
    """Plans the true parts and repairs them, except those in `skip`."""
    parts = task.parts or (task,)

    def answer(role, messages):
        if role == "manager":
            told = parts if divide else parts[:1]
            return "plan", {"parts": [{"goal": p.title, "files": list(p.files)} for p in told]}
        opening = messages[1]["content"]
        mine = [p for p in parts if f"ONLY this: {p.title}" in opening] or list(parts)
        again = "These tests still fail" in opening
        moves = [("replace", {"path": b.file, "old": b.new, "new": b.old})
                 for p in mine for b in p.breaks if again or p.id not in skip]
        moves.append(("finish", {"answer": "done"}))
        step = sum(m["role"] == "assistant" for m in messages)
        return moves[min(step, len(moves) - 1)]

    return answer


WIDE = TASKS["gamma-wide-1"]


def test_a_wide_task_is_divided_put_together_and_solved(monkeypatch):
    out, script, rows = solve(WIDE, good_model(WIDE), monkeypatch=monkeypatch)
    assert (out.outcome, out.parts_fixed, out.agents) == ("solved", 3, 3)
    assert out.decision["plan"] == "divided" and out.decision["width"] == 3
    assert out.decision["second_try"] == "tests_pass"
    assert script.roles.count("manager") == 1 and rows[0]["parse_ok"] is True
    assert script.bodies[0]["tools"][0]["function"]["name"] == "plan"


def test_the_agents_never_see_the_true_division(monkeypatch):
    _, script, _ = solve(WIDE, good_model(WIDE), monkeypatch=monkeypatch)
    text = json.dumps(script.bodies[0])
    assert "test_" not in text and not any(p.id in text for p in WIDE.parts)


def test_the_load_decides_how_many_run_and_not_how_much_is_done(monkeypatch):
    out, *_ = solve(WIDE, good_model(WIDE), load=Load(3, 0.9), monkeypatch=monkeypatch)
    assert (out.outcome, out.decision["width"], out.agents) == ("solved", 1, 3)


def test_a_missing_part_gets_one_second_try(monkeypatch):
    model = good_model(WIDE, skip={"gamma-06"})
    out, *_ = solve(WIDE, model, monkeypatch=monkeypatch)
    assert (out.outcome, out.decision["second_try"], out.agents) == ("solved", "run", 4)
    out, *_ = solve(WIDE, model, load=Load(3, 0.9), monkeypatch=monkeypatch)
    assert (out.outcome, out.decision["second_try"], out.parts_fixed) == ("wrong", "no_room", 2)
    out, *_ = solve(WIDE, model, background=True, monkeypatch=monkeypatch)
    assert (out.decision["second_try"], out.decision["width"]) == ("background", 1)


def test_one_problem_gets_one_agent(monkeypatch):
    task = TASKS["alpha-mf-04"]
    out, script, _ = solve(task, good_model(task), monkeypatch=monkeypatch)
    assert (out.outcome, out.agents, out.decision["plan"]) == ("solved", 1, "one_part")


def test_a_bad_plan_costs_one_call_only(monkeypatch):
    task = TASKS["gamma-01"]
    model = good_model(task)
    out, script, rows = solve(
        task, lambda role, m: ("plan", {"parts": 3}) if role == "manager" else model(role, m),
        monkeypatch=monkeypatch)
    assert (out.outcome, out.agents, out.decision["plan"]) == ("solved", 1, "bad_plan")


def test_a_part_that_breaks_a_passing_test_is_not_used(monkeypatch):
    model = good_model(WIDE)

    def answer(role, messages):
        opening = messages[1]["content"]
        if role == "coder" and f"ONLY this: {WIDE.parts[0].title}" in opening and len(messages) == 2:
            return "write_file", {"path": "mistune/core.py", "content": "broken ("}
        return model(role, messages)

    out, *_ = solve(WIDE, answer, load=Load(3, 0.9), monkeypatch=monkeypatch)
    assert out.decision["not_used"] == [0] and out.parts_fixed == 2


def test_an_agent_that_repeats_itself_is_stopped(monkeypatch):
    task = TASKS["gamma-01"]

    def answer(role, messages):
        return ("plan", {"parts": []}) if role == "manager" else ("run_tests", {})

    out, script, _ = solve(task, answer, load=Load(3, 0.9), monkeypatch=monkeypatch)
    assert out.agent_ends == {"0": "stuck"} and script.roles.count("coder") == 3
    assert out.outcome == "no_answer"


def test_the_race_is_unchanged_without_the_new_settings():
    assert Agent.stop_when_stuck is False and Agent.max_steps == 14
    assert workload.run.__kwdefaults__["mode"] == "race"
    assert workload.run.__kwdefaults__["tasks"] == "first"


def test_the_second_experiment_changes_only_the_policy():
    config = load(ROOT / "experiments/worth.yaml")
    arms = {}
    for run in config["runs"]:
        settings = run["settings"]
        assert settings["engine"] == config["reference"]["engine"]
        assert settings["gateway"] == config["reference"]["gateway"]
        agents = dict(settings["agents"])
        assert agents.pop("tasks") == "larger"
        arms.setdefault(run["arm"], []).append(agents)
    assert {a: sorted(x["seed"] for x in v) for a, v in arms.items()} == {
        "one agent": [7, 8], "fixed swarm": [7, 8], "worth": [7, 8]}
    assert [r["arm"] for r in config["runs"]] == [r["arm"] for r in config["runs"]][::-1]
