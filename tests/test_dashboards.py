from __future__ import annotations

import json
from pathlib import Path

from control.observability.dashboards import DASHBOARDS, METRIC_NAMES, write_dashboards

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "cluster" / "k8s-config" / "observability" / "dashboards"

def test_dashboards_cover_each_layer() -> None:
    assert set(DASHBOARDS) == {
        "experiment",
        "overview",
        "gateway",
        "router",
        "replicas",
        "vllm",
        "keda",
        "hami",
        "mooncake",
        "cluster",
        "errors",
        "harness",
    }
    write_dashboards(DEST)
    for name, builder in DASHBOARDS.items():
        path = DEST / f"{name}.json"
        payload = json.loads(path.read_text())
        assert payload["uid"].startswith("class6-")
        assert payload == builder()
        blob = json.dumps(payload)
        for metric in METRIC_NAMES[name]:
            assert metric in blob, f"{name} missing {metric}"


def test_the_experiment_dashboard_shows_both_queues() -> None:
    """Ours and the engine's. The old pages showed only one of them."""
    payload = json.loads((DEST / "experiment.json").read_text())
    exprs = " ".join(
        t["expr"] for panel in payload["panels"] for t in panel["targets"]
    )
    assert "orch_gateway_queue_depth" in exprs
    assert "vllm:num_requests_waiting" in exprs


def test_the_experiment_dashboard_shows_served_against_usable() -> None:
    payload = json.loads((DEST / "experiment.json").read_text())
    exprs = " ".join(
        t["expr"] for panel in payload["panels"] for t in panel["targets"]
    )
    for name in ("orch_answers_total", "orch_parse_ok_total", "orch_needs_human_total"):
        assert name in exprs


def test_our_ttft_and_the_engines_sit_side_by_side() -> None:
    payload = json.loads((DEST / "experiment.json").read_text())
    exprs = " ".join(
        t["expr"] for panel in payload["panels"] for t in panel["targets"]
    )
    assert "orch_ttft_seconds_bucket" in exprs
    assert "vllm:time_to_first_token_seconds_bucket" in exprs


def test_the_dcgm_trap_is_labelled_rather_than_hidden() -> None:
    """GPU_UTIL saturates in decode. A panel that says so beats deleting it."""
    payload = json.loads((DEST / "cluster.json").read_text())
    titles = {panel["title"] for panel in payload["panels"]}
    util = [t for t in titles if "GPU util" in t]
    assert util and "saturates" in util[0]

    exprs = " ".join(
        t["expr"] for panel in payload["panels"] for t in panel["targets"]
    )
    for honest in (
        "DCGM_FI_PROF_SM_ACTIVE",
        "DCGM_FI_PROF_PIPE_TENSOR_ACTIVE",
        "DCGM_FI_PROF_DRAM_ACTIVE",
    ):
        assert honest in exprs


def test_the_notebook_is_a_skeleton_and_not_a_conclusion() -> None:
    """Part 5 must read artefacts, not carry a result written in advance."""
    nb = json.loads((ROOT / "notebook" / "part5.ipynb").read_text())
    assert nb["nbformat"] == 4
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code) >= 6
    # Nothing is pre-run: a stored output would be a number with no artefact.
    assert all(not c["outputs"] for c in code)
    text = json.dumps(nb)
    assert "n/a" in text, "a missing measurement must read n/a, never 0"
