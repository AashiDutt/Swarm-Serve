"""Step 6: served is not the same as usable, and the maths that says so."""

from __future__ import annotations

import json

import pytest

from app.harness.reply import JSON, PATCH, TEXT, check_reply
from control.gateway.metrics import METRICS
from control.observability.analyse import cv2, percentile, queue_multiplier, report
from control.observability.joinlog import JoinLog

PATCH_TEXT = """diff --git a/tabby/table.py b/tabby/table.py
--- a/tabby/table.py
+++ b/tabby/table.py
@@ -10,7 +10,7 @@
-    return rows[start:end - 1]
+    return rows[start:end]
"""


# ------------------------------------------------------------- parse_ok

def test_a_patch_where_a_patch_was_asked_for():
    check = check_reply(PATCH_TEXT, expect=PATCH)
    assert check.parse_ok and not check.needs_human


def test_prose_where_a_patch_was_asked_for_is_not_served():
    """A 200 carrying this is a success everywhere else on the dashboard."""
    check = check_reply(
        "You should change the slice to rows[start:end].", expect=PATCH
    )
    assert not check.parse_ok
    assert check.needs_human


def test_a_fenced_patch_still_parses():
    check = check_reply(f"Here you go:\n\n```diff\n{PATCH_TEXT}```\n", expect=PATCH)
    assert check.parse_ok


def test_a_described_patch_is_not_a_patch():
    """A header with no hunk is a description."""
    check = check_reply("--- a/x.py\n+++ b/x.py\nand then fix the slice", expect=PATCH)
    assert not check.parse_ok


def test_json_that_does_not_load_fails():
    assert not check_reply("{nearly: json}", expect=JSON).parse_ok
    assert check_reply('{"ok": true}', expect=JSON).parse_ok


def test_free_text_always_parses():
    assert check_reply("anything at all", expect=TEXT).parse_ok


def test_an_empty_reply_is_both():
    check = check_reply("", expect=TEXT)
    assert not check.parse_ok and check.needs_human


# ---------------------------------------------------------- needs_human

def test_a_clear_refusal_is_well_formed_and_failed():
    """parse_ok and needs_human are separate because this case exists."""
    check = check_reply("I cannot do this without more information.", expect=TEXT)
    assert check.parse_ok
    assert check.needs_human


def test_a_patch_with_a_caveat_is_flagged_but_parses():
    check = check_reply(
        PATCH_TEXT + "\nI cannot tell whether the tests still pass.", expect=PATCH
    )
    assert check.parse_ok
    assert check.needs_human


def test_an_ordinary_answer_needs_nobody():
    assert not check_reply("Done. The slice now includes the last row.", expect=TEXT).needs_human


# ------------------------------------------------------------- the series

def test_the_counters_separate_shape_from_surrender():
    METRICS.reset()
    METRICS.inc_answer(parse_ok=True, needs_human=False)
    METRICS.inc_answer(parse_ok=False, needs_human=True)
    METRICS.inc_answer(parse_ok=True, needs_human=True)
    text = METRICS.render()
    assert "orch_answers_total 3" in text
    assert "orch_parse_ok_total 2" in text
    assert "orch_needs_human_total 2" in text
    METRICS.reset()


def test_the_join_log_records_an_outcome_line(tmp_path):
    log = JoinLog(tmp_path / "join.jsonl")
    log.record_outcome(
        request_id="r1", agent_id="a1", parse_ok=False, needs_human=True,
        task_id="t1", reason="asked for a patch, got prose",
    )
    rows = [json.loads(line) for line in (tmp_path / "join.jsonl").read_text().splitlines()]
    outcome = [r for r in rows if r.get("kind") == "outcome"][0]
    assert outcome["request_id"] == "r1"
    assert outcome["parse_ok"] is False
    assert outcome["needs_human"] is True


# --------------------------------------------------------------- the maths

def test_a_percentile_of_raw_samples_is_not_an_interpolation():
    assert percentile([float(i) for i in range(1, 101)], 0.99) == 100.0
    assert percentile([float(i) for i in range(1, 101)], 0.50) == 50.0


def test_no_samples_means_no_percentile():
    assert percentile([], 0.99) is None


def test_cv2_needs_two_samples():
    assert cv2([1.0]) is None
    assert cv2([1.0, 3.0]) == pytest.approx(0.5)


def test_poisson_reproduces_the_textbook_multiplier():
    """At Cv2 = 1 the formula collapses to 1/(1-rho)."""
    assert queue_multiplier(0.8, 1.0) == pytest.approx(5.0)
    assert queue_multiplier(0.5, 1.0) == pytest.approx(2.0)


def test_burstiness_is_worse_than_the_textbook_says():
    """The reason the plan refuses to call 80% a healthy cluster."""
    assert queue_multiplier(0.8, 5.0) > queue_multiplier(0.8, 1.0)
    # The course's figure: Poisson arrivals, Cs2 = 5.7, 80% busy.
    assert queue_multiplier(0.8, 5.7) == pytest.approx(14.4)
    # An idle server has no queue, however uneven the work is.
    assert queue_multiplier(0.0, 5.7) == 1.0
    assert queue_multiplier(0.8, 1.0, ca2=4.0) > queue_multiplier(0.8, 1.0)


def test_full_utilisation_has_no_answer():
    assert queue_multiplier(1.0, 1.0) is None


# -------------------------------------------------------------- the report

def _turn(**kw) -> dict:
    base = dict(status=200, ttft_s=0.2, total_s=1.0, late_by_s=0.0,
                parse_ok=True, needs_human=False)
    base.update(kw)
    return base


def test_the_report_separates_served_from_usable():
    rows = [
        _turn(),
        _turn(parse_ok=False, needs_human=True),
        _turn(status=503, reason="kv_pressure", ttft_s=None, parse_ok=None,
              needs_human=None),
    ]
    out = report(rows)
    assert out.turns == 3
    assert out.served == 2
    assert out.refused == 1
    assert out.reasons == {"kv_pressure": 1}
    assert out.judged == 2
    assert out.parse_ok == 1
    assert out.needs_human == 1


def test_the_report_warns_when_the_runner_itself_fell_behind():
    """Coordinated omission: a slow runner stops measuring its own queue."""
    out = report([_turn(late_by_s=2.5), _turn(late_by_s=3.0)])
    assert out.late_p99_s is not None and out.late_p99_s > 0
    assert any("optimistic" in line for line in out.lines())


def test_a_closed_loop_run_is_not_reported_as_late():
    """Closed mode has no timetable, so it can never fall behind one.

    Reporting a near-zero lateness there would put a coordinated-omission
    warning on a run where the idea does not apply.
    """
    out = report([_turn(late_by_s=None), _turn(late_by_s=None)])
    assert out.late_p99_s is None
    assert not any("optimistic" in line for line in out.lines())


def test_the_report_says_n_a_rather_than_zero():
    out = report([_turn(status=503, ttft_s=None, total_s=None, parse_ok=None)])
    assert out.ttft_p99 is None
    assert any("n/a" in line for line in out.lines())
