"""The scripts of the GPU sessions: what a laptop can check before the rent starts."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cluster/scripts"))

from app.harness import pins  # noqa: E402
from benchmarks import hami  # noqa: E402
from benchmarks.alerts_seen import periods  # noqa: E402
from benchmarks.run_all import load  # noqa: E402

OLD = ROOT / "cluster/session1"


@pytest.fixture
def first_session(monkeypatch):
    monkeypatch.setattr(pins, "PINS", OLD / "pins.toml")
    monkeypatch.setattr(pins, "PROFILES", OLD / "profiles.toml")


def _pod(arm: str, i: int = 0) -> tuple[dict, dict]:
    made = hami.pod(i, hami.ARMS[arm], hami.engine_command(i, hami.SETUP), image="img", cache="/c")
    return made, made["spec"]["containers"][0]


def _flag(box: dict, name: str) -> str:
    return box["command"][box["command"].index(name) + 1]


def test_the_three_setups_differ_in_the_limits_only(first_session):
    boxes = {arm: _pod(arm)[1] for arm in hami.ARMS}
    for box in boxes.values():
        assert _flag(box, "--num-gpu-blocks-override") == "476"
        assert _flag(box, "--max-num-seqs") == "32" and _flag(box, "--host") == "127.0.0.1"
    strip = lambda box: [a for a in box["command"] if a not in ("0.425", "0.95")]      # noqa: E731
    assert strip(boxes["H1"]) == strip(boxes["H2"]) == strip(boxes["H3"])
    assert boxes["H1"]["resources"]["limits"] == {}
    assert boxes["H2"]["resources"]["limits"] == {"nvidia.com/gpu": "1", "nvidia.com/gpumem": "20610"}
    assert boxes["H3"]["resources"]["limits"]["nvidia.com/gpucores"] == "50"
    assert {"name": "GPU_CORE_UTILIZATION_POLICY", "value": "force"} in boxes["H3"]["env"]


def test_a_limited_worker_gets_the_memory_of_the_first_session(first_session):
    before = 46_068 * 0.425
    assert abs(hami.MEMORY_MIB * float(_flag(_pod("H2")[1], "--gpu-memory-utilization")) - before) < 5
    assert 2 * hami.MEMORY_MIB < 46_068


def test_only_a_limited_pod_goes_to_the_hami_scheduler(first_session):
    assert "schedulerName" not in _pod("H1")[0]["spec"]
    assert _pod("H3", 1)[0]["spec"]["schedulerName"] == "hami-scheduler"
    assert _flag(_pod("H3", 1)[1], "--port") == "8001"


def test_the_followup_runs_keep_the_load_of_the_first_session():
    old = load(ROOT / "experiments/capstone.yaml")["reference"]["agents"]
    config = load(ROOT / "experiments/followup.yaml")
    runs = {r["id"]: r["settings"] for r in config["runs"]}
    assert config["frozen"]["ttft_target_s"] == 1.793 and config["frozen"]["swarms"] == 9
    for s in runs.values():
        for key in ("task_every_s", "arrivals_s", "slo_s", "seed", "background"):
            assert s["agents"][key] == old[key]
        assert not s["agents"]["adaptive"]
    seen = {i: (s["engine"]["profile"], s["engine"]["workers"], s["gateway"]["controls"], s["agents"]["team"])
            for i, s in runs.items()}
    assert seen == {21: ("normal", 2, "off", 5), 22: ("normal", 2, "on", 5), 23: ("normal", 1, "on", 5),
                    24: ("constrained", 2, "on", 1), 25: ("constrained", 2, "on", 1)}
    assert not set(runs) & {r["id"] for r in load(ROOT / "experiments/capstone.yaml")["runs"]}


def test_another_card_or_a_smaller_pool_is_not_the_same_setup(tmp_path):
    from same_pool import differences

    same = OLD / "pins.toml", OLD / "profiles.toml"
    assert differences(46_068, *same) == []
    assert "49140 MiB" in differences(49_140, *same)[0]
    small = tmp_path / "profiles.toml"
    small.write_text((OLD / "profiles.toml").read_text().replace("kv_blocks = 1192", "kv_blocks = 1100"))
    assert "1100 blocks" in differences(46_068, same[0], small)[0]
    other = tmp_path / "pins.toml"
    other.write_text((OLD / "pins.toml").read_text().replace('version = "0.36.0"', 'version = "0.37.0"'))
    assert "0.37.0" in differences(46_068, other, same[1])[0]


def test_an_alert_that_stops_and_returns_is_two_periods():
    times = [100, 105, 110, 200, 205]
    found = periods([{"metric": {"alertname": "A"}, "values": [[t, "1"] for t in times]}], 5)
    assert [r["seconds"] for r in found] == [15, 10]


def test_every_make_target_names_something_that_exists():
    text = (ROOT / "Makefile").read_text()
    for path in re.findall(r"bash (\S+)", text):
        assert (ROOT / path).is_file(), path
    for module in re.findall(r"\$\(PYTHON\) -m ((?:app|benchmarks|control)\S+)", text):
        assert (ROOT / (module.replace(".", "/") + ".py")).is_file(), module


@pytest.mark.parametrize("script", ["cluster/scripts/box.sh", "cluster/hami/install.sh",
                                    "cluster/monitoring/test_alerts.sh"])
def test_the_scripts_parse(script):
    assert subprocess.run(["bash", "-n", str(ROOT / script)]).returncode == 0


def test_the_monitoring_files_are_yaml():
    for path in (ROOT / "cluster/monitoring").glob("*.yml"):
        text = path.read_text().replace("!override", "")
        assert yaml.safe_load(text), path.name
