"""The measurement scripts, dry-run on a laptop.

That is the P0 gate, and it is also the only chance to find out that a
script's own arithmetic is wrong while finding out is free. So these tests
do two things: run every script, and check that each one recovers numbers it
was *given*, which a real engine could never tell you.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "cluster" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import _artefact  # noqa: E402
import cancellation_proof  # noqa: E402
import characterise_tasks  # noqa: E402
import checkpoint as checkpoint_script  # noqa: E402
import declare_warm  # noqa: E402
import measure_calibration  # noqa: E402
import scrape_loop  # noqa: E402
import verify_engine_capabilities  # noqa: E402
from _engine import FakeEngine, HttpEngine, Sample, SyntheticTiming, engine_from_arg  # noqa: E402

from app.tasks.dataset import BUG_FAMILIES, load_tasks  # noqa: E402
from app.tasks.runner import NoSolver, OracleSolver, run_task  # noqa: E402

TASKS = load_tasks()


@pytest.fixture()
def metrics(tmp_path, monkeypatch):
    """Point every artefact write at a temporary directory."""
    out = tmp_path / "metrics"
    out.mkdir()
    monkeypatch.setattr(_artefact, "METRICS", out)
    monkeypatch.setattr(scrape_loop, "SCRAPES", out / "scrapes")
    return out


# ---- the fake is honest about being fake --------------------------------

def test_every_artefact_a_dry_run_writes_is_stamped_synthetic(metrics) -> None:
    assert verify_engine_capabilities.main(["--engine", "fake"]) == 0
    body = json.loads((metrics / "engine_capabilities.json").read_text())
    assert body["provenance"]["synthetic"] is True
    assert "Never report them" in body["provenance"]["warning"]


def test_a_synthetic_artefact_is_refused_where_a_real_one_is_needed(metrics) -> None:
    verify_engine_capabilities.main(["--engine", "fake"])
    with pytest.raises(_artefact.SyntheticArtefact, match="dry run"):
        _artefact.require_measured("engine_capabilities.json")


def test_a_measured_artefact_is_accepted(metrics) -> None:
    _artefact.write("real.json", {"x": 1}, HttpEngine("http://example.invalid"))
    assert _artefact.require_measured("real.json")["x"] == 1


def test_engine_from_arg_picks_the_right_engine() -> None:
    assert engine_from_arg("fake").kind == "fake"
    assert engine_from_arg("http://127.0.0.1:8000").kind == "http"


# ---- the fitter recovers what it was given ------------------------------

def test_the_line_fit_recovers_a_known_line() -> None:
    line = measure_calibration.fit_line([(x, 3.0 + 2.0 * x) for x in (1, 2, 5, 10)])
    assert line.intercept == pytest.approx(3.0)
    assert line.slope == pytest.approx(2.0)
    assert line.r2 == pytest.approx(1.0)


def test_the_line_fit_refuses_what_it_cannot_fit() -> None:
    with pytest.raises(measure_calibration.CalibrationError, match="at least 3"):
        measure_calibration.fit_line([(1.0, 1.0), (2.0, 2.0)])
    with pytest.raises(measure_calibration.CalibrationError, match="same x"):
        measure_calibration.fit_line([(1.0, 1.0), (1.0, 2.0), (1.0, 3.0)])


def test_r2_falls_when_the_points_are_not_a_line() -> None:
    noisy = measure_calibration.fit_line([(1, 1.0), (2, 9.0), (3, 2.0), (4, 8.0)])
    assert noisy.r2 < 0.5


def test_calibration_recovers_the_timing_model_it_was_given(metrics) -> None:
    """The point of the dry run. These are the numbers FakeEngine was told to
    produce, so recovering them means the arithmetic is right."""
    timing = SyntheticTiming(
        ttft_intercept_s=0.075, prefill_rate_tok_s=2_500.0,
        itl_s=0.020, queue_s_per_waiting=0.4,
    )
    engine = FakeEngine(timing=timing)
    prefill, _detail = measure_calibration.measure_prefill(engine)
    decode = measure_calibration.measure_decode(engine)
    queueing = measure_calibration.measure_queueing(engine)

    assert prefill.intercept == pytest.approx(0.075, abs=1e-6)
    assert 1.0 / prefill.slope == pytest.approx(2_500.0, rel=1e-6)
    assert decode["itl_p50_s"] == pytest.approx(0.020, abs=1e-6)
    assert queueing is not None
    assert queueing.slope == pytest.approx(0.4, abs=1e-6)


def test_the_derived_gates_carry_the_formula_they_came_from() -> None:
    engine = FakeEngine()
    prefill, _ = measure_calibration.measure_prefill(engine)
    gates = measure_calibration.derive_gates(
        prefill, measure_calibration.measure_decode(engine), None
    )
    assert "n_in / prefill_rate_tok_s" in gates["estimate_total_s"]["formula"]
    assert gates["queue_s_per_waiting"] is None      # not measurable, not invented


def test_calibration_runs_and_writes(metrics) -> None:
    assert measure_calibration.main(["--engine", "fake", "--profile", "severe"]) == 0
    body = json.loads((metrics / "calibration.json").read_text())
    assert body["profile"] == "severe"
    assert body["prefill"]["r2"] == pytest.approx(1.0)


# ---- warmth: three numbers, kept apart ----------------------------------

def test_warmth_reports_three_numbers_and_does_not_guess_startup(metrics) -> None:
    assert declare_warm.main(["--engine", "fake"]) == 0
    body = json.loads((metrics / "warmth.json").read_text())
    assert body["startup_s"] is None
    assert body["startup_known"] is False
    assert "cannot know when it started" in body["startup_note"]
    assert body["cold_ttft_s"] > 0 and body["warm_ttft_s"] > 0


def test_startup_is_reported_when_it_is_actually_known(metrics) -> None:
    assert declare_warm.main(["--engine", "fake", "--started-at", str(time.time() - 30)]) == 0
    body = json.loads((metrics / "warmth.json").read_text())
    assert body["startup_known"] is True
    assert body["startup_s"] == pytest.approx(30, abs=5)


def test_a_warm_probe_is_faster_than_a_cold_one(metrics) -> None:
    """Without this the dry run reports the same number twice and could not
    catch cold and warm being swapped."""
    declare_warm.main(["--engine", "fake"])
    body = json.loads((metrics / "warmth.json").read_text())
    assert body["warm_ttft_s"] < body["cold_ttft_s"]
    assert body["prefix_cache_hit"] is True


def test_warmth_is_never_called_a_kv_transfer(metrics) -> None:
    declare_warm.main(["--engine", "fake"])
    body = json.loads((metrics / "warmth.json").read_text())
    assert "No KV moved between replicas" in body["not_a_kv_transfer"]


# ---- capabilities -------------------------------------------------------

def test_capabilities_says_what_breaks_when_one_is_missing(metrics) -> None:
    verify_engine_capabilities.main(["--engine", "fake"])
    body = json.loads((metrics / "engine_capabilities.json").read_text())
    kv = body["checks"]["reports_kv_capacity"]
    assert kv["supported"] is True
    assert "defect 3" in kv["at_risk_if_absent"]


def test_abort_on_stream_close_is_unknown_in_a_dry_run(metrics) -> None:
    """The honest answer. FakeWorker.abort always works, so a pass here would
    say nothing about vLLM."""
    verify_engine_capabilities.main(["--engine", "fake"])
    body = json.loads((metrics / "engine_capabilities.json").read_text())
    assert "aborts_on_stream_close" in body["unknown"]
    assert "risk 4" in body["checks"]["aborts_on_stream_close"]["note"].lower()


# ---- cancellation -------------------------------------------------------

def test_the_cancellation_proof_records_four_assertions(metrics) -> None:
    assert cancellation_proof.main(["--engine", "fake"]) == 0
    body = json.loads((metrics / "cancellation_proof.json").read_text())
    assert [a["n"] for a in body["assertions"]] == [1, 2, 3, 4]
    assert body["failed"] == []


def test_kv_is_reported_and_never_asserted(metrics) -> None:
    """The plan's own correction: the prefix cache legitimately keeps blocks,
    so asserting a KV drop would fail against correct behaviour."""
    cancellation_proof.main(["--engine", "fake"])
    body = json.loads((metrics / "cancellation_proof.json").read_text())
    assert body["kv"]["asserted"] is False
    assert "prefix cache" in body["kv"]["why_not"]


def test_the_dry_run_does_not_claim_the_cancel_reached_the_engine(metrics) -> None:
    cancellation_proof.main(["--engine", "fake"])
    body = json.loads((metrics / "cancellation_proof.json").read_text())
    assert 2 in body["unverifiable"]
    assert body["complete"] is False          # and it does not pretend otherwise


# ---- the task runner ----------------------------------------------------

def test_the_oracle_fixes_a_bug_and_keeps_the_suite_green() -> None:
    task = next(t for t in TASKS if t.family == "multi_file_bug")
    out = run_task(task, OracleSolver())
    assert out.solved is True
    assert out.acceptance_passed is True
    assert out.regression_passed is True


def test_doing_nothing_solves_nothing() -> None:
    task = next(t for t in TASKS if t.family == "local_bug")
    out = run_task(task, NoSolver())
    assert out.solved is False
    assert out.acceptance_passed is False


def test_a_fix_that_breaks_the_repository_is_not_a_fix() -> None:
    """Both halves of the success rule. A runner that checked only the
    acceptance test would score this as solved."""
    task = next(t for t in TASKS if t.family == "local_bug")

    class Vandal(OracleSolver):
        name = "oracle-plus-vandalism"

        def attempt(self, task, worktree):
            super().attempt(task, worktree)
            # Fix the bug, then break something the repository's own suite covers.
            target = worktree / "tabby" / "table.py"
            text = target.read_text()
            target.write_text(text.replace(
                "    def limit(self, n: int) -> Table:\n        if n < 0:",
                "    def limit(self, n: int) -> Table:\n        if n < -99:",
            ))

    out = run_task(task, Vandal())
    assert out.acceptance_passed is True
    assert out.regression_passed is False
    assert out.solved is False
    assert any("not a fix" in n for n in out.notes)


def test_a_solver_that_raises_is_a_failure_not_a_crash() -> None:
    task = next(t for t in TASKS if t.family == "feature")

    class Broken(OracleSolver):
        name = "broken"

        def attempt(self, task, worktree):
            raise RuntimeError("the model lost its nerve")

    out = run_task(task, Broken())
    assert out.solved is False
    assert "lost its nerve" in out.error


def test_the_oracle_cannot_do_feature_tasks() -> None:
    """There is nothing to reverse, and it says so by failing rather than by
    appearing to succeed."""
    task = next(t for t in TASKS if t.family == "feature")
    assert run_task(task, OracleSolver()).solved is False


def test_a_repo_qa_task_needs_no_subprocess() -> None:
    task = next(t for t in TASKS if t.family == "repo_qa")
    assert run_task(task, OracleSolver()).solved is True
    assert run_task(task, NoSolver()).solved is False


# ---- characterisation never filters -------------------------------------

def test_characterisation_reports_the_band_and_never_filters(metrics) -> None:
    assert characterise_tasks.main(
        ["--split", "pilot", "--solver", "oracle"]
    ) == 0
    body = json.loads((metrics / "task_difficulty.json").read_text())
    assert body["n_tasks"] == 8
    assert "not a filter" in body["band_is_not_a_filter"]
    assert len(body["tasks"]) == 8          # every task reported, none dropped


def test_the_oracle_floor_and_ceiling_differ(metrics) -> None:
    characterise_tasks.main(["--split", "pilot", "--solver", "none", "--out", "floor.json"])
    characterise_tasks.main(["--split", "pilot", "--solver", "oracle", "--out", "ceil.json"])
    floor = json.loads((metrics / "floor.json").read_text())
    ceiling = json.loads((metrics / "ceil.json").read_text())
    assert floor["overall_rate"] == 0.0
    assert ceiling["overall_rate"] > floor["overall_rate"]
    # The oracle cannot do features, so the ceiling is not 100% either.
    assert ceiling["by_family"]["feature"] == 0.0
    assert ceiling["by_family"]["local_bug"] == 1.0


def test_an_unknown_split_is_refused(metrics) -> None:
    assert characterise_tasks.main(["--split", "nope"]) == 2


# ---- scraping -----------------------------------------------------------

def test_scraping_writes_a_header_that_refuses_per_request_attribution(metrics) -> None:
    assert scrape_loop.main(
        ["--engine", "fake", "--duration", "0.3", "--interval", "0.1", "--label", "t"]
    ) == 0
    files = list((metrics / "scrapes").glob("t-*.jsonl"))
    assert len(files) == 1
    lines = [json.loads(line) for line in files[0].read_text().splitlines()]
    assert lines[0]["header"] is True
    assert "cannot be joined" in lines[0]["no_per_request_attribution"]
    assert len(lines) > 1
    assert "engine_metrics" in lines[1]


def test_a_non_positive_interval_is_refused(metrics) -> None:
    assert scrape_loop.main(["--engine", "fake", "--interval", "0"]) == 2


# ---- checkpointing ------------------------------------------------------

def test_a_recorded_arm_is_not_pending_again(tmp_path) -> None:
    ledger = checkpoint_script.Checkpoint(tmp_path / "c.jsonl")
    assert ledger.pending(["e1", "e2"]) == ["e1", "e2"]
    ledger.record("e1", {"makespan": 12.0})
    assert ledger.done() == ["e1"]
    assert ledger.pending(["e1", "e2"]) == ["e2"]
    assert ledger.result_of("e1") == {"makespan": 12.0}


def test_each_arm_is_flushed_as_it_finishes(tmp_path) -> None:
    """So a killed run loses the arm in flight and nothing else."""
    path = tmp_path / "c.jsonl"
    ledger = checkpoint_script.Checkpoint(path)
    for i in range(3):
        ledger.record(f"e{i}", {"i": i})
        # Read it back with a fresh reader: the bytes are on disk already.
        assert len(checkpoint_script.Checkpoint(path).done()) == i + 1


def test_a_line_torn_in_half_by_a_kill_does_not_lose_the_ledger(tmp_path) -> None:
    path = tmp_path / "c.jsonl"
    ledger = checkpoint_script.Checkpoint(path)
    ledger.record("e1", {"ok": True})
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"arm": "e2", "result": {"half')      # killed mid-write
    again = checkpoint_script.Checkpoint(path)
    assert again.done() == ["e1"]
    assert len(again.corrupt()) == 1


def test_an_arm_recorded_as_incomplete_stays_pending(tmp_path) -> None:
    ledger = checkpoint_script.Checkpoint(tmp_path / "c.jsonl")
    ledger.record("e1", {}, complete=False)
    assert ledger.pending(["e1"]) == ["e1"]
    ledger.record("e1", {"done": True})
    assert ledger.pending(["e1"]) == []


# ---- the budget guard ---------------------------------------------------

def _guard(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(SCRIPTS / "budget_guard.sh"), *args],
        capture_output=True, text=True, timeout=60,
    )


def test_the_guard_refuses_to_guess_what_has_been_spent() -> None:
    out = _guard("--cap", "20", "--once")
    assert out.returncode == 2
    assert "--started-at is required" in out.stderr


def test_the_guard_computes_the_spend_from_the_rate() -> None:
    started = int(time.time()) - 3600 * 10            # ten hours
    out = _guard("--started-at", str(started), "--rate", "2.18", "--cap", "100",
                 "--once", "--dry-run")
    assert out.returncode == 0
    assert "$21.8" in out.stdout                      # 10 x 2.18
    assert "CAP REACHED" not in out.stdout            # under 100


def test_the_guard_fires_at_the_cap() -> None:
    started = int(time.time()) - 3600 * 10
    out = _guard("--started-at", str(started), "--rate", "2.18", "--cap", "20",
                 "--once", "--dry-run")
    assert "CAP REACHED" in out.stdout
    assert "would terminate" in out.stdout


def test_the_guard_warns_before_the_cap() -> None:
    started = int(time.time()) - 3600 * 10            # $21.80 of a $25 cap
    out = _guard("--started-at", str(started), "--rate", "2.18", "--cap", "25",
                 "--warn-fraction", "0.8", "--once", "--dry-run")
    assert "WARNING" in out.stdout
    assert "CAP REACHED" not in out.stdout


def test_the_guard_refuses_to_terminate_anything_it_cannot_identify() -> None:
    """Run for real, past the cap, on a machine with no GPU. It must refuse,
    loudly, rather than shutting down a laptop."""
    started = int(time.time()) - 3600 * 10
    out = _guard("--started-at", str(started), "--rate", "2.18", "--cap", "1", "--once")
    assert "REFUSED" in out.stderr
    assert "never terminate something it cannot identify" in out.stderr
    assert out.returncode != 0


def test_the_guard_sends_the_body_the_lambda_api_accepts() -> None:
    """The API takes JSON with an array of ids. Form data is refused, and the
    old `|| true` hid the refusal while the meter ran."""
    text = (SCRIPTS / "budget_guard.sh").read_text()
    assert '{\\"instance_ids\\": [\\"${LAMBDA_INSTANCE_ID}\\"]}' in text
    assert "--form-string" not in text


def test_fill_pins_sets_values_and_keeps_comments() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("fill_pins", SCRIPTS / "fill_pins.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    text = '# note\n[engine]\nversion = ""  # x\n[model]\nversion = ""\n'
    out = module.rewrite(text, {("engine", "version"): "0.36.0"})
    assert out == '# note\n[engine]\nversion = "0.36.0"\n[model]\nversion = ""\n'
    with pytest.raises(SystemExit):
        module.rewrite(text, {("engine", "nope"): 1})
