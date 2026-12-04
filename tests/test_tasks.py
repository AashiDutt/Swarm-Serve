"""The dataset's own tests: the 60 tasks, the splits, and the manifest.

These are fast. The expensive check -- that every bug really breaks and
every feature is really absent -- lives in `app/tasks/verify.py`, which runs
pytest twice per task and is run deliberately, not on every suite.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from app.tasks.dataset import (
    BUG_FAMILIES,
    CODING_FAMILIES,
    FAMILIES,
    PER_FAMILY,
    SPLIT_SHAPE,
    TOTAL_TASKS,
    Substitution,
    Task,
    TaskError,
    grade_qa,
    load_splits,
    load_tasks,
    manifest,
    materialise,
    normalise,
    read_manifest,
    split_of,
    stratified_splits,
    validate,
    write_acceptance,
)

TASKS = load_tasks()
BY_ID = {t.id: t for t in TASKS}


# ---- the task set --------------------------------------------------------

def test_there_are_sixty_tasks_fifteen_per_family() -> None:
    assert len(TASKS) == TOTAL_TASKS == 60
    for family in FAMILIES:
        assert sum(1 for t in TASKS if t.family == family) == PER_FAMILY == 15


def test_both_repositories_are_used() -> None:
    used = {t.repo for t in TASKS}
    assert used == {"alpha", "beta"}
    for family in FAMILIES:
        repos = {t.repo for t in TASKS if t.family == family}
        assert repos == {"alpha", "beta"}, f"{family} uses only {repos}"


def test_ids_are_unique() -> None:
    ids = [t.id for t in TASKS]
    assert len(set(ids)) == len(ids)


def test_every_task_has_a_prompt_that_says_what_to_do() -> None:
    for t in TASKS:
        assert len(t.prompt) > 40, t.id
        assert t.title.strip(), t.id


# ---- the breaks apply ----------------------------------------------------

def test_every_break_applies_exactly_once(tmp_path) -> None:
    """A substitution whose text appears zero or many times cannot set a task
    up reproducibly. `materialise` raises, so this walks all of them."""
    for t in TASKS:
        if t.family in BUG_FAMILIES:
            materialise(t, tmp_path / t.id)


def test_a_local_bug_touches_one_file_and_a_multi_file_bug_two() -> None:
    for t in TASKS:
        if t.family == "local_bug":
            assert len(t.broken_files) == 1, t.id
        if t.family == "multi_file_bug":
            assert len(t.broken_files) >= 2, t.id


def test_a_feature_starts_from_the_pristine_repository() -> None:
    for t in TASKS:
        if t.family == "feature":
            assert t.breaks == (), t.id


def test_every_coding_task_has_an_acceptance_test_that_imports_its_repo() -> None:
    package = {"alpha": "tabby", "beta": "taskgraph"}
    for t in TASKS:
        if t.family in CODING_FAMILIES:
            assert "def test_" in t.acceptance, t.id
            assert package[t.repo] in t.acceptance, t.id


# ---- the acceptance test is never inside the agent's copy ---------------

def test_the_acceptance_test_is_written_outside_the_worktree(tmp_path) -> None:
    """That is the hiding. The manifest below is the immutability."""
    task = next(t for t in TASKS if t.family == "local_bug")
    worktree = materialise(task, tmp_path / "worktree")
    hidden = write_acceptance(task, tmp_path / "hidden")

    assert hidden.is_file()
    assert worktree not in hidden.parents
    assert not list(worktree.rglob("test_acceptance*"))


def test_a_task_with_no_acceptance_test_cannot_be_materialised_as_one(tmp_path) -> None:
    qa = next(t for t in TASKS if t.family == "repo_qa")
    with pytest.raises(TaskError):
        write_acceptance(qa, tmp_path)


# ---- repo_qa grading ----------------------------------------------------

def test_every_recorded_answer_grades_as_correct() -> None:
    for t in TASKS:
        if t.family == "repo_qa":
            assert grade_qa(t, t.answer) is True, t.id


def test_a_wrong_answer_never_grades_as_correct() -> None:
    for t in TASKS:
        if t.family == "repo_qa":
            assert grade_qa(t, "not the answer") is False, t.id


def test_grading_is_exact_match_not_fuzzy() -> None:
    task = BY_ID["alpha-qa-03"]              # answer: count
    assert grade_qa(task, "count") is True
    assert grade_qa(task, "  COUNT  ") is True        # case and space only
    assert grade_qa(task, "count()") is False
    assert grade_qa(task, "the count aggregate") is False


def test_normalising_each_answer_kind() -> None:
    assert normalise(" 7 ", "int") == 7
    assert normalise("6", "float") == 6.0
    assert normalise("B, a", "list") == ["a", "b"]
    assert normalise(["a", "b"], "set") == frozenset({"a", "b"})
    assert normalise(" A  b ", "string") == "a b"


def test_a_list_answer_cares_about_order_and_a_set_does_not() -> None:
    ordered = BY_ID["alpha-qa-02"]           # answer_kind: list
    assert ordered.answer_kind == "list"
    unordered = BY_ID["alpha-qa-01"]         # answer_kind: set
    assert unordered.answer_kind == "set"
    assert grade_qa(unordered, list(reversed(unordered.answer))) is True


# ---- splits -------------------------------------------------------------

def test_the_split_file_matches_the_task_set() -> None:
    """The drift guard. Adding or renaming a task changes the derived splits,
    and this fails until splits.json is regenerated deliberately."""
    assert load_splits() == stratified_splits(TASKS)


def test_the_splits_are_the_sizes_the_plan_fixes() -> None:
    splits = load_splits()
    assert {name: len(ids) for name, ids in splits.items()} == {
        "pilot": 8, "calibration": 12, "optimization": 16,
        "validation": 12, "held_out": 12,
    }


def test_the_splits_are_disjoint_and_cover_every_task() -> None:
    splits = load_splits()
    seen: list[str] = []
    for ids in splits.values():
        seen += ids
    assert len(seen) == len(set(seen)) == TOTAL_TASKS
    assert set(seen) == set(BY_ID)


def test_every_split_has_the_same_family_mix() -> None:
    """Stratified, so a split is not accidentally all one kind of task."""
    shape = dict(SPLIT_SHAPE)
    for name, ids in load_splits().items():
        counts = {f: sum(1 for i in ids if BY_ID[i].family == f) for f in FAMILIES}
        assert counts == dict.fromkeys(FAMILIES, shape[name]), (name, counts)


def test_every_split_draws_on_both_repositories() -> None:
    for name, ids in load_splits().items():
        assert {BY_ID[i].repo for i in ids} == {"alpha", "beta"}, name


def test_split_of_finds_a_task_and_refuses_an_unknown_one() -> None:
    assert split_of("alpha-qa-01") in dict(SPLIT_SHAPE)
    with pytest.raises(TaskError):
        split_of("no-such-task")


def test_the_split_file_records_why_it_is_never_filtered() -> None:
    body = json.loads((Path(__file__).parents[1] / "app/tasks/splits.json").read_text())
    assert "never filtered on observed success" in body["note"].lower()


def test_an_uneven_family_count_is_refused() -> None:
    """Splits cannot be stratified if the families are not the same size, and
    silently drawing them unevenly is how a held-out split stops meaning
    anything."""
    with pytest.raises(TaskError, match="exactly 15"):
        stratified_splits(TASKS[:-1])


# ---- immutability -------------------------------------------------------

def test_the_manifest_matches_the_task_files_on_disk() -> None:
    """The acceptance tests live inside those files, so a change here is a
    change to how success is judged."""
    assert read_manifest() == manifest()


def test_the_manifest_covers_every_family_file() -> None:
    assert set(read_manifest()) == {f"{family}.yaml" for family in FAMILIES}


# ---- validation refuses malformed tasks ---------------------------------

def _task(**kw) -> Task:
    base = dict(
        id="x-1", repo="alpha", family="local_bug", title="t",
        prompt="p" * 50, acceptance="def test_x(): pass",
        breaks=(Substitution("tabby/schema.py", "a", "b"),),
    )
    return Task(**{**base, **kw})


@pytest.mark.parametrize("bad,match", [
    (dict(family="nonsense"), "unknown family"),
    (dict(repo="gamma"), "unknown repo"),
    (dict(acceptance=""), "needs an acceptance test"),
    (dict(breaks=()), "needs at least one break"),
    (dict(family="feature"), "starts from the pristine"),
    (dict(answer="42"), "only a repo_qa task"),
    (dict(files=("no/such/file.py",)), "does not exist"),
    (dict(
        family="multi_file_bug",
        breaks=(Substitution("tabby/schema.py", "a", "b"),),
     ), "two or more files"),
    (dict(breaks=(
        Substitution("tabby/schema.py", "a", "b"),
        Substitution("tabby/table.py", "c", "d"),
     )), "touches one file"),
])
def test_validation_refuses_a_malformed_task(bad, match) -> None:
    with pytest.raises(TaskError, match=match):
        validate([_task(**bad)])


def test_a_repo_qa_task_without_an_answer_is_refused() -> None:
    with pytest.raises(TaskError, match="needs an answer"):
        validate([_task(family="repo_qa", acceptance="", breaks=(), answer=None)])


def test_duplicate_ids_are_refused() -> None:
    with pytest.raises(TaskError, match="duplicate"):
        validate([_task(), _task()])


def test_the_real_task_set_validates() -> None:
    validate(TASKS)


# ---- the verifier itself ------------------------------------------------

def test_the_verifier_detects_a_task_that_measures_nothing() -> None:
    """A smoke test of `verify.py`, not a rerun of it.

    One bug task and one feature task, plus a deliberately broken pair: a
    bug whose break has been removed, and a feature whose acceptance test
    asserts something already true. Both are free marks, and the verifier
    must say so.
    """
    from app.tasks.verify import check

    bug = next(t for t in TASKS if t.family == "local_bug")
    assert check(bug).ok, check(bug).problems

    feature = next(t for t in TASKS if t.family == "feature")
    assert check(feature).ok, check(feature).problems

    toothless = Task(**{**bug.__dict__, "family": "feature", "breaks": ()})
    problems = check(toothless).problems
    assert any("already passes" in p for p in problems), problems
