"""The 60-task dataset: schema, loader, splits, and how a task is set up.

Four families, 15 tasks each:

| family | what the agent is asked | how success is judged |
|---|---|---|
| `repo_qa` | a question about the code | structured exact match against a fixed answer |
| `local_bug` | fix a bug inside one file | hidden acceptance test, plus the repo's own suite |
| `multi_file_bug` | fix a bug that spans two or more files | the same |
| `feature` | implement behaviour that does not exist yet | the same |

**Bugs are introduced, not shipped.** Both repositories are checked in
pristine and pass their own suites. A bug task carries substitutions —
`(file, old, new)` — applied to a throwaway copy at run time. A substitution
whose `old` text does not appear exactly once is a broken task, not a
silently skipped one, which is what `verify.py` checks.

**Acceptance tests are inline and never written into the agent's copy.**
They live in this module's data, and the runner materialises them in a
directory outside the worktree. That is the hiding. The immutability is the
SHA-256 manifest: a determined agent with a shell can read whatever it can
reach, so secrecy is not the guarantee — detection is.

**Splits are fixed by family and never filtered on observed success.** Each
family contributes the same shape to every split:

| split | per family | total | used for |
|---|---|---|---|
| pilot | 2 | 8 | model selection only |
| calibration | 3 | 12 | difficulty only; never in a results table |
| optimization | 4 | 16 | candidate benchmarking |
| validation | 3 | 12 | promotion decisions |
| held_out | 3 | 12 | E8, once |

15 per family, 4 families, 60 tasks; 2+3+4+3+3 = 15. The arithmetic closes
exactly, which is why the splits can be stratified rather than drawn.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
REPOS = HERE.parent / "repos"
SPLITS_FILE = HERE / "splits.json"
MANIFEST_FILE = HERE / "MANIFEST.sha256"

FAMILIES = ("repo_qa", "local_bug", "multi_file_bug", "feature")
CODING_FAMILIES = ("local_bug", "multi_file_bug", "feature")
BUG_FAMILIES = ("local_bug", "multi_file_bug")
REPOS_NAMES = ("alpha", "beta")

#: Tasks per family in each split. The order is the order they are taken in.
SPLIT_SHAPE = (
    ("pilot", 2),
    ("calibration", 3),
    ("optimization", 4),
    ("validation", 3),
    ("held_out", 3),
)
PER_FAMILY = sum(n for _name, n in SPLIT_SHAPE)
TOTAL_TASKS = PER_FAMILY * len(FAMILIES)


class TaskError(ValueError):
    """A task that is not well formed. Never skipped quietly."""


@dataclass(frozen=True)
class Substitution:
    file: str
    old: str
    new: str


@dataclass(frozen=True)
class Task:
    id: str
    repo: str
    family: str
    title: str
    prompt: str
    #: `repo_qa` only: the expected answer and how to compare it.
    answer: object = None
    answer_kind: str = "string"
    #: Bug families: how the bug is introduced into a throwaway copy.
    breaks: tuple[Substitution, ...] = ()
    #: Coding families: the hidden pytest source.
    acceptance: str = ""
    #: Files the task is about. A hint for the agent, and a check on the task.
    files: tuple[str, ...] = ()
    #: A task that can be divided (app/tasks/larger): its true parts.
    #: The grader uses them. An agent or a manager never sees them.
    parts: tuple[Task, ...] = ()
    #: A part of an ordered task: the ids of the parts it needs first.
    after: tuple[str, ...] = ()

    @property
    def repo_path(self) -> Path:
        return REPOS / self.repo

    @property
    def broken_files(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(s.file for s in self.breaks))


# ---- loading -------------------------------------------------------------


def _task_from_dict(raw: dict) -> Task:
    missing = [k for k in ("id", "repo", "family", "title", "prompt") if not raw.get(k)]
    if missing:
        raise TaskError(f"task {raw.get('id', '?')} is missing: {', '.join(missing)}")
    return Task(
        id=raw["id"],
        repo=raw["repo"],
        family=raw["family"],
        title=raw["title"],
        prompt=raw["prompt"].strip(),
        answer=raw.get("answer"),
        answer_kind=raw.get("answer_kind", "string"),
        breaks=tuple(Substitution(**s) for s in raw.get("breaks", ())),
        acceptance=(raw.get("acceptance") or "").strip(),
        files=tuple(raw.get("files", ())),
    )


def load_tasks(directory: Path | None = None) -> list[Task]:
    """Every task, in `id` order. Validated; a bad task raises."""
    directory = directory or HERE / "families"
    tasks: list[Task] = []
    for path in sorted(directory.glob("*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or []
        if not isinstance(data, list):
            raise TaskError(f"{path.name} should hold a list of tasks")
        tasks += [_task_from_dict(raw) for raw in data]
    validate(tasks)
    return sorted(tasks, key=lambda t: t.id)


def validate(tasks: list[Task]) -> None:
    """Every rule a task must satisfy, checked where it cannot be ignored."""
    ids = [t.id for t in tasks]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise TaskError(f"duplicate task ids: {', '.join(duplicates)}")

    for t in tasks:
        if t.family not in FAMILIES:
            raise TaskError(f"{t.id}: unknown family {t.family!r}")
        if t.repo not in REPOS_NAMES:
            raise TaskError(f"{t.id}: unknown repo {t.repo!r}")
        if not t.repo_path.is_dir():
            raise TaskError(f"{t.id}: no repository at {t.repo_path}")

        if t.family == "repo_qa":
            if t.answer is None:
                raise TaskError(f"{t.id}: a repo_qa task needs an answer")
            if t.answer_kind not in ("string", "int", "float", "list", "set"):
                raise TaskError(f"{t.id}: unknown answer_kind {t.answer_kind!r}")
            if t.acceptance or t.breaks:
                raise TaskError(f"{t.id}: a repo_qa task has no acceptance test or break")
        else:
            if not t.acceptance:
                raise TaskError(f"{t.id}: a {t.family} task needs an acceptance test")
            if t.answer is not None:
                raise TaskError(f"{t.id}: only a repo_qa task has an answer")

        if t.family in BUG_FAMILIES and not t.breaks:
            raise TaskError(f"{t.id}: a {t.family} task needs at least one break")
        if t.family == "feature" and t.breaks:
            raise TaskError(f"{t.id}: a feature task starts from the pristine repo")
        if t.family == "local_bug" and len(t.broken_files) != 1:
            raise TaskError(
                f"{t.id}: a local_bug touches one file, not {len(t.broken_files)}"
            )
        if t.family == "multi_file_bug" and len(t.broken_files) < 2:
            raise TaskError(
                f"{t.id}: a multi_file_bug must span two or more files, not "
                f"{len(t.broken_files)}"
            )
        for name in t.files:
            if not (t.repo_path / name).exists():
                raise TaskError(f"{t.id}: names a file that does not exist: {name}")


# ---- splits --------------------------------------------------------------


def stratified_splits(tasks: list[Task]) -> dict[str, list[str]]:
    """The split assignment, derived once from the task ids.

    Deterministic, and stratified so every split has the same family mix.
    Nothing here looks at an outcome: filtering a dataset on observed
    success would inflate every number downstream.
    """
    counts = {f: sum(1 for t in tasks if t.family == f) for f in FAMILIES}
    wrong = {f: n for f, n in counts.items() if n != PER_FAMILY}
    if wrong:
        raise TaskError(
            f"each family needs exactly {PER_FAMILY} tasks; got {wrong}"
        )

    splits: dict[str, list[str]] = {name: [] for name, _n in SPLIT_SHAPE}
    for family in FAMILIES:
        members = _interleave_by_repo(tasks, family)
        at = 0
        for name, n in SPLIT_SHAPE:
            splits[name] += members[at:at + n]
            at += n
    return {name: sorted(ids) for name, ids in splits.items()}


def _interleave_by_repo(tasks: list[Task], family: str) -> list[str]:
    """One family's ids, alternating between the repositories.

    Taking them in `id` order would put every `alpha-` task before every
    `beta-` one, so the first slice -- the pilot split, which picks the model
    -- would see only one repository and the last -- the held-out split --
    only the other. E8 would then be measuring generalisation to a different
    codebase while calling itself a held-out evaluation of the same work.

    Interleaving fixes that and stays deterministic. The longer group leads,
    so no slice of two or more can land inside one repository.
    """
    per_repo = [
        sorted(t.id for t in tasks if t.family == family and t.repo == repo)
        for repo in REPOS_NAMES
    ]
    per_repo.sort(key=len, reverse=True)
    out: list[str] = []
    for i in range(max((len(group) for group in per_repo), default=0)):
        for group in per_repo:
            if i < len(group):
                out.append(group[i])
    return out


def load_splits(path: Path | None = None) -> dict[str, list[str]]:
    data = json.loads((path or SPLITS_FILE).read_text(encoding="utf-8"))
    return {name: list(ids) for name, ids in data["splits"].items()}


def write_splits(tasks: list[Task], path: Path | None = None) -> Path:
    path = path or SPLITS_FILE
    splits = stratified_splits(tasks)
    families = {t.id: t.family for t in tasks}
    body = {
        "note": (
            "Fixed by family, once, before any optimization. Never filtered on "
            "observed success: dropping tasks the model fails would inflate every "
            "number downstream. Regenerating this file is a deliberate act, and "
            "tests/test_tasks.py fails if it drifts from the task set."
        ),
        "shape_per_family": dict(SPLIT_SHAPE),
        "splits": splits,
        "families": {
            name: {f: sum(1 for i in ids if families[i] == f) for f in FAMILIES}
            for name, ids in splits.items()
        },
    }
    path.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    return path


def split_of(task_id: str, splits: dict[str, list[str]] | None = None) -> str:
    splits = splits or load_splits()
    for name, ids in splits.items():
        if task_id in ids:
            return name
    raise TaskError(f"{task_id} is in no split")


# ---- setting a task up ---------------------------------------------------


def materialise(task: Task, destination: Path) -> Path:
    """Copy the task's repository to `destination` and introduce its bug.

    The copy is what the agent works in. The acceptance test is never put
    inside it.
    """
    destination = Path(destination)
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(task.repo_path, destination, ignore=shutil.ignore_patterns(
        "__pycache__", "*.pyc", ".pytest_cache",
        # Only a user's own folder has these. An agent must not read a secret.
        ".git", ".env*", ".venv", "venv", "node_modules",
    ))
    for sub in task.breaks:
        target = destination / sub.file
        if not target.exists():
            raise TaskError(f"{task.id}: break names a missing file {sub.file}")
        text = target.read_text(encoding="utf-8")
        found = text.count(sub.old)
        if found != 1:
            raise TaskError(
                f"{task.id}: break text appears {found} times in {sub.file}, "
                "not once -- the task cannot be set up reproducibly"
            )
        target.write_text(text.replace(sub.old, sub.new), encoding="utf-8")
    return destination


def write_acceptance(task: Task, directory: Path) -> Path:
    """Put the hidden acceptance test somewhere outside the agent's copy."""
    if not task.acceptance:
        raise TaskError(f"{task.id} has no acceptance test")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"test_acceptance_{task.id.replace('-', '_')}.py"
    path.write_text(task.acceptance + "\n", encoding="utf-8")
    return path


# ---- repo_qa grading ----------------------------------------------------

_WHITESPACE = re.compile(r"\s+")


def normalise(value: object, kind: str) -> object:
    """One answer, in the form its kind is compared in."""
    if kind == "int":
        return int(str(value).strip())
    if kind == "float":
        return round(float(str(value).strip()), 6)
    if kind in ("list", "set"):
        if isinstance(value, str):
            items = [p.strip() for p in re.split(r"[,\n]", value) if p.strip()]
        else:
            items = [str(v).strip() for v in value]
        items = [_WHITESPACE.sub(" ", i).lower() for i in items]
        return sorted(items) if kind == "list" else frozenset(items)
    return _WHITESPACE.sub(" ", str(value).strip()).lower()


def grade_qa(task: Task, given: object) -> bool:
    """Structured exact match: no partial credit, no fuzzy matching."""
    if task.family != "repo_qa":
        raise TaskError(f"{task.id} is not a repo_qa task")
    try:
        return normalise(given, task.answer_kind) == normalise(task.answer, task.answer_kind)
    except (TypeError, ValueError):
        return False


# ---- immutability -------------------------------------------------------


def manifest(directory: Path | None = None) -> dict[str, str]:
    """SHA-256 of every task file, so a change to one is detectable."""
    directory = directory or HERE / "families"
    out = {}
    for path in sorted(directory.glob("*.yaml")):
        out[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def write_manifest(directory: Path | None = None, path: Path | None = None) -> Path:
    path = path or MANIFEST_FILE
    lines = [f"{digest}  {name}" for name, digest in manifest(directory).items()]
    path.write_text(
        "# SHA-256 of the task files. The acceptance tests live inside them, so a\n"
        "# change here is a change to how success is judged. Regenerate only on a\n"
        "# deliberate dataset change, and say so in the commit.\n"
        + "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    return path


def read_manifest(path: Path | None = None) -> dict[str, str]:
    text = (path or MANIFEST_FILE).read_text(encoding="utf-8")
    out = {}
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        out[name.strip()] = digest
    return out
