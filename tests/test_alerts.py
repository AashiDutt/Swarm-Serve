"""The alert rules name failures the serving dashboard cannot see."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

RULES = (
    Path(__file__).resolve().parents[1]
    / "cluster" / "k8s-config" / "observability" / "alerts.yaml"
)


@pytest.fixture(scope="module")
def rules() -> list[dict]:
    doc = yaml.safe_load(RULES.read_text())
    return [r for group in doc["spec"]["groups"] for r in group["rules"]]


def test_every_failure_mode_has_a_rule(rules):
    assert {r["alert"] for r in rules} == {
        "AnswersNeedAHuman",
        "ReplicaStraggler",
        "PrefixBeliefIsGhosting",
        "GatewayQueueIsTheBottleneck",
        "DecodeIsMemoryBound",
    }


def test_no_rule_fires_on_mere_busyness(rules):
    """A rule on GPU_UTIL or a bare error rate fires on every busy system."""
    for rule in rules:
        assert "DCGM_FI_DEV_GPU_UTIL" not in rule["expr"], rule["alert"]


def test_each_rule_says_what_to_do(rules):
    for rule in rules:
        description = rule["annotations"]["description"]
        assert len(description.split()) >= 12, rule["alert"]


def test_each_rule_names_the_layer_it_belongs_to(rules):
    layers = {r["labels"]["layer"] for r in rules}
    assert layers <= {"application", "gateway", "router", "engine", "device"}
    # All five layers of the diagram that can fail are covered.
    assert len(layers) == 5


def test_the_metrics_each_rule_uses_exist():
    """A rule on a series nothing emits is a rule that never fires."""
    from control.gateway.metrics import METRICS

    text = METRICS.render()
    emitted = set(re.findall(r"^([a-z_]+)(?:\{|\s)", text, re.MULTILINE))
    doc = yaml.safe_load(RULES.read_text())
    used = set()
    for group in doc["spec"]["groups"]:
        for rule in group["rules"]:
            used |= set(re.findall(r"\borch_[a-z_]+", rule["expr"]))
    missing = {name for name in used if name.rstrip("_bucket") not in emitted}
    assert not missing, f"alerts use series nothing emits: {sorted(missing)}"


def test_both_queues_appear_in_the_same_rule():
    """The bottleneck rule only means something if it compares the two."""
    doc = yaml.safe_load(RULES.read_text())
    expr = [
        r["expr"]
        for group in doc["spec"]["groups"]
        for r in group["rules"]
        if r["alert"] == "GatewayQueueIsTheBottleneck"
    ][0]
    assert "orch_gateway_queue_depth" in expr
    assert "vllm:num_requests_waiting" in expr
