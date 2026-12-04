# The 60-task dataset

```
families/        one YAML per family; each task is a record, acceptance test included
dataset.py       schema, loader, validation, splits, setup, grading, manifest
verify.py        checks that every task is a real task
splits.json      the fixed split assignment
MANIFEST.sha256  SHA-256 of the family files
```

## The four families

| family | 15 tasks | the agent is asked | success is |
|---|---|---|---|
| `repo_qa` | questions | a question about the code | structured exact match against a fixed answer |
| `local_bug` | one file | fix a bug in one file | the hidden acceptance test passes **and** the repository's own suite still passes |
| `multi_file_bug` | two or more files | fix one mistake spread across two files | the same |
| `feature` | pristine repo | build behaviour that does not exist | the same |

## Bugs are introduced, not shipped

Both repositories are checked in pristine and pass their own suites. A bug
task carries substitutions — `(file, old, new)` — applied to a throwaway copy
at run time. A substitution whose `old` text does not appear **exactly once**
raises rather than being skipped, so a task can never set itself up
differently from one run to the next.

## Acceptance tests are hidden and immutable, by different means

They live inside the family YAML and are materialised into a directory
outside the agent's copy, so they are never in the worktree. That is the
hiding. `MANIFEST.sha256` is the immutability: an agent with a shell can read
whatever it can reach, so secrecy is not the guarantee — detection is. A
change to a family file changes how success is judged, and the manifest test
fails until it is regenerated deliberately.

## Splits are fixed, stratified, and never filtered on success

| split | per family | total | used for |
|---|---|---|---|
| pilot | 2 | 8 | model selection only |
| calibration | 3 | 12 | difficulty only; never in a results table |
| optimization | 4 | 16 | candidate benchmarking |
| validation | 3 | 12 | promotion decisions |
| held_out | 3 | 12 | E8, once |

Stratified by family **and** by repository. Taking ids in order would have
put every `alpha-` task before every `beta-` one, leaving the pilot split
inside one repository and the held-out split inside the other — E8 would
then have measured generalisation to a different codebase while calling
itself a held-out evaluation.

No task is ever removed for being too hard. Dropping tasks the model fails
would inflate every number downstream.

## Verifying the dataset

`verify.py` is what makes the dataset trustworthy rather than merely
present. For each task it asserts the thing that would otherwise be assumed:

* a bug task: the break applies; **with** the bug the acceptance test fails
  and the repository's own suite fails; **without** it both pass.
* a feature task: on the pristine repository the acceptance test **fails**.
  A feature whose test already passes is a free mark.
* a `repo_qa` task: the recorded answer grades correct, a wrong one does not.

```bash
python app/tasks/verify.py
```

It runs pytest twice per task, so it is run deliberately rather than in
every suite; `tests/test_tasks.py` covers the fast invariants and smoke-tests
the verifier itself.

**What verification cannot tell you.** That a feature is absent is checkable;
that it is *implementable without breaking the repository's own suite* is
not, short of implementing it. Three defects in the tasks were found this
way and fixed; a fourth was found in a repository's own suite, which counted
rows where it should have named them and so passed an inverted filter.
