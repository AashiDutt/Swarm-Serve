"""The second task set is real: each bug shows, and the parts are separate."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from app.tasks.dataset import TaskError, load_tasks
from app.tasks.larger import code_lines, load_larger, divisible, load_parts, shape_of
from app.tasks.verify import FAIL, PASS, _check_bug, _pytest
from app.tasks.dataset import materialise, write_acceptance

TASKS = load_larger()
PARTS = load_parts()


def test_the_mix_and_the_size():
    shapes = [shape_of(t) for t in TASKS]
    assert {s: shapes.count(s) for s in set(shapes)} == {
        "small": 8, "coupled": 6, "wide": 10, "ordered": 8}
    assert len({t.id for t in TASKS}) == 32
    assert len(load_tasks()) == 60
    assert sum(map(code_lines, ("alpha", "beta", "gamma", "delta"))) > 9_000


def test_every_new_bug_is_a_real_task(tmp_path):
    new = [p for p in PARTS.values() if p.repo in ("gamma", "delta") and "-o" not in p.id]
    assert len(new) == 16
    with ThreadPoolExecutor(4) as pool:
        found = list(pool.map(lambda t: (t.id, _check_bug(t, tmp_path / t.id)), new))
    assert [f for f in found if f[1]] == []


def test_the_parts_of_a_wide_task_are_independent(tmp_path):
    """With only part 1 repaired, exactly part 1's hidden test passes."""
    def check(task):
        first = task.parts[0]
        rest = replace(task, breaks=tuple(b for p in task.parts[1:] for b in p.breaks))
        tree = materialise(rest, tmp_path / task.id / "tree")
        got = [_pytest(write_acceptance(p, tmp_path / task.id / "hidden"), tree) for p in task.parts]
        return task.id, first.id, got == [PASS] + [FAIL] * (len(task.parts) - 1)

    with ThreadPoolExecutor(4) as pool:
        found = list(pool.map(check, [t for t in TASKS if t.family == "wide"]))
    assert [f for f in found if not f[2]] == []


def test_an_ordered_task_really_has_an_order(tmp_path):
    """Everything repaired: all pass. One part missing: its own test fails, and
    so does each part that needs it."""
    def check(task):
        wrong = []
        for left_out in (None, *task.parts):
            breaks = left_out.breaks if left_out else ()
            tree = materialise(replace(task, breaks=breaks), tmp_path / task.id / "tree")
            got = {p.id: _pytest(write_acceptance(p, tmp_path / task.id / "hidden"), tree) == PASS
                   for p in task.parts}
            fails = {left_out.id} if left_out else set()
            for p in task.parts:
                if fails & set(p.after):
                    fails.add(p.id)
            if {i for i, ok in got.items() if not ok} != fails:
                wrong.append((task.id, left_out and left_out.id, got))
        return wrong

    with ThreadPoolExecutor(4) as pool:
        found = [w for ws in pool.map(check, [t for t in TASKS if t.family == "ordered"]) for w in ws]
    assert found == []


def test_the_known_solution_of_an_ordered_task_can_be_applied():
    for task in TASKS:
        if task.family == "ordered":
            for b in task.breaks:
                text = (task.repo_path / b.file).read_text().replace(b.old, b.new)
                assert text.count(b.new) == 1, (task.id, b.file, b.new)


def test_parts_that_share_a_file_are_refused():
    with pytest.raises(TaskError, match="same file"):
        divisible("x", [PARTS["alpha-bug-01"], PARTS["alpha-bug-02"]])
    with pytest.raises(TaskError, match="different repositories"):
        divisible("x", [PARTS["alpha-bug-01"], PARTS["gamma-01"]])
    with pytest.raises(TaskError, match="not before it"):
        divisible("x", [PARTS["alpha-o1b"], PARTS["alpha-o1a"]])


def test_the_text_does_not_name_the_file_of_a_new_bug():
    for part in PARTS.values():
        if part.repo in ("gamma", "delta") and "-o" not in part.id:
            assert not any(f in part.prompt for f in part.files), part.id
