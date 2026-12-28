"""The pins, the profiles and the launcher.

These files are the difference between an experiment and a run that happened.
So the tests here are mostly about refusals: what must not be allowed to
launch, and what must not be allowed to pass as measured.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from app.harness import pins as pinmod
from app.harness.pins import PinError

ROOT = Path(__file__).resolve().parents[1]
CLUSTER = ROOT / "cluster"
LAUNCH = CLUSTER / "scripts" / "launch_engine.py"


# ---- the pin file itself ------------------------------------------------

def test_the_pin_file_is_a_skeleton_and_says_so() -> None:
    """It must stay blank until P1. A plausible placeholder would pass a
    glance and pin nothing."""
    gaps = pinmod.missing()
    assert gaps, "pins.toml has values in it; they must come from the box"
    for field in ("engine.image_digest", "model.revision", "tokenizer.revision",
                  "chat_template.sha256", "chat_template.tool_call_parser"):
        assert field in gaps


def test_every_field_criterion_two_names_is_required() -> None:
    required = {f"{s}.{k}" for s, k in pinmod.REQUIRED}
    for field in (
        "engine.image_digest",      # the image, not just the version string
        "model.revision",           # a SHA, because a branch moves
        "model.precision",
        "tokenizer.repo",
        "tokenizer.revision",
        "chat_template.sha256",
        "chat_template.tool_call_parser",
        "sampling.temperature",
        "sampling.top_p",
        "sampling.seed",
    ):
        assert field in required


def test_an_unpinned_run_is_refused() -> None:
    with pytest.raises(PinError, match="could not be compared"):
        pinmod.require()


def _filled(tmp_path: Path, **overrides: object) -> Path:
    """A pins file as it will look after P1."""
    values = {
        "engine.version": '"0.11.0"',
        "engine.image_digest": '"sha256:1111"',
        "model.repo": '"Qwen/Qwen3-4B-Instruct-2507"',
        "model.revision": '"abc123"',
        "model.precision": '"bfloat16"',
        "model.max_model_len": "8192",
        "tokenizer.repo": '"Qwen/Qwen3-4B-Instruct-2507"',
        "tokenizer.revision": '"abc123"',
        "chat_template.sha256": '"deadbeef"',
        "chat_template.tool_call_parser": '"hermes"',
        "sampling.temperature": "0.2",
        "sampling.top_p": "0.9",
        "sampling.seed": "0",
    }
    values.update(overrides)  # type: ignore[arg-type]
    lines: list[str] = []
    sections: dict[str, list[str]] = {}
    for dotted, value in values.items():
        section, _, key = dotted.partition(".")
        sections.setdefault(section, []).append(f"{key} = {value}")
    for section, body in sections.items():
        lines.append(f"[{section}]")
        lines += body
        lines.append("")
    path = tmp_path / "pins.toml"
    path.write_text("\n".join(lines))
    return path


def test_a_fully_pinned_file_is_accepted(tmp_path) -> None:
    assert pinmod.missing(_filled(tmp_path)) == []
    assert pinmod.require(_filled(tmp_path))["model"]["revision"] == "abc123"


def test_a_seed_of_zero_is_a_real_pin(tmp_path) -> None:
    """Falsiness is the wrong test for blankness: seed 0 is pinned, and
    max_model_len 0 is not."""
    assert "sampling.seed" not in pinmod.missing(_filled(tmp_path, **{"sampling.seed": "0"}))
    assert "model.max_model_len" in pinmod.missing(
        _filled(tmp_path, **{"model.max_model_len": "0"})
    )


def test_sampling_must_agree_with_what_is_actually_sent(tmp_path) -> None:
    """pins.toml labels a result; providers.toml is what reaches the engine.
    If they disagree, every artefact is mislabelled."""
    path = _filled(tmp_path, **{"sampling.temperature": "0.7"})
    with pytest.raises(PinError, match="every artefact is mislabelled"):
        pinmod.require(path)


def test_the_fingerprint_changes_when_a_pin_changes(tmp_path) -> None:
    a = pinmod.fingerprint(_filled(tmp_path))
    b = pinmod.fingerprint(_filled(tmp_path, **{"engine.image_digest": '"sha256:2222"'}))
    assert a != b
    assert len(a) == 12


# ---- the profiles -------------------------------------------------------

def test_the_profile_file_is_a_skeleton() -> None:
    for name, profile in pinmod.profiles().items():
        assert not profile.measured, f"{name} has numbers that did not come from the box"


def test_running_against_a_skeleton_profile_is_refused() -> None:
    for name in pinmod.PROFILE_NAMES:
        with pytest.raises(PinError, match="skeleton"):
            pinmod.require_profile(name)


def test_an_unknown_profile_is_refused() -> None:
    with pytest.raises(PinError, match="unknown profile"):
        pinmod.require_profile("fast")


def test_the_profiles_differ_only_in_the_kv_pool() -> None:
    """Utilisation stays equal across all three, so the memory layout is the
    same and KV is the only variable. A profile that also changed the
    activation space would make E3 and E4 three unrelated runs."""
    utils = {p.gpu_memory_utilization for p in pinmod.profiles().values()}
    assert utils == {pinmod.WORKER_UTILIZATION}


def test_derivation_comes_from_the_engines_own_numbers() -> None:
    out = pinmod.derive(
        211_000, block_size=16, reservation_tokens=11_000,
        seats=32, source="metrics/calibration.json",
    )
    assert out["meta"]["usable_kv_pool_tokens"] == 200_000
    assert out["normal"]["kv_pool_tokens"] == 200_000
    assert out["constrained"]["kv_pool_tokens"] == 80_000
    assert out["severe"]["kv_pool_tokens"] == 30_000
    # Blocks, because that is the unit the override takes.
    assert out["severe"]["kv_blocks"] == 30_000 // 16
    # Normal is set explicitly too, so both workers on the card are equal.
    assert out["normal"]["kv_blocks"] == 200_000 // 16
    # Seats never vary: KV is the only thing under study.
    assert {out[n]["max_num_seqs"] for n in pinmod.PROFILE_NAMES} == {32}


def test_an_assumed_block_size_is_refused() -> None:
    """Assuming 16 would scale every constrained pool by the wrong factor."""
    with pytest.raises(PinError, match="cache_config_info"):
        pinmod.derive(211_000, block_size=0, seats=32)


def test_a_guessed_kv_pool_is_refused() -> None:
    with pytest.raises(PinError, match="engine's figure"):
        pinmod.derive(0, block_size=16, seats=32)


def test_a_reservation_that_eats_the_pool_is_refused() -> None:
    with pytest.raises(PinError, match="no KV pool at all"):
        pinmod.derive(1_000, block_size=16, reservation_tokens=1_000, seats=4)


def test_the_normal_profile_expects_no_sheds() -> None:
    profiles = pinmod.profiles()
    assert profiles["normal"].expect_sheds is False
    assert profiles["constrained"].expect_sheds is True
    assert profiles["severe"].expect_sheds is True
    # DESIGN.md Part 1 predicts KV binds first everywhere. Recorded so that
    # whether the prediction held can be checked against it.
    assert profiles["normal"].predicted_first_limiter == "kv"
    assert profiles["severe"].predicted_first_limiter == "kv"


# ---- the manifests ------------------------------------------------------

def _manifest(name: str) -> dict:
    return yaml.safe_load((CLUSTER / "engines" / f"{name}.yaml").read_text())


def test_both_workers_share_the_one_gpu() -> None:
    """A 1x A6000 box has no device 1. A worker pinned there finds no GPU."""
    zero, one = _manifest("vllm-gpu0"), _manifest("vllm-gpu1")
    assert (zero["gpu"], one["gpu"]) == (0, 0)
    # The correction to §3: two processes on one machine cannot share :8000.
    assert zero["port"] != one["port"]
    assert {zero["port"], one["port"]} == {8000, 8001}


def test_no_parallelism_of_any_kind() -> None:
    for name in ("vllm-gpu0", "vllm-gpu1"):
        args = _manifest(name)["args"]
        assert args["tensor-parallel-size"] == 1
        assert args["pipeline-parallel-size"] == 1
        assert args["data-parallel-size"] == 1


def test_the_two_manifests_differ_only_in_gpu_and_port() -> None:
    zero, one = _manifest("vllm-gpu0"), _manifest("vllm-gpu1")
    assert zero["args"] == one["args"]
    assert zero["env"] == one["env"]


def test_prefix_caching_and_priority_are_not_optional() -> None:
    """Prefix caching, or E10 is not a comparison. Priority scheduling, or the
    gateway cannot express an admission decision to the engine at all."""
    for name in ("vllm-gpu0", "vllm-gpu1"):
        args = _manifest(name)["args"]
        assert args["enable-prefix-caching"] is True
        assert args["scheduling-policy"] == "priority"


def test_capacity_is_never_hardcoded_in_a_manifest() -> None:
    """A hardcoded utilisation is how a constrained run quietly becomes a
    normal one."""
    for name in ("vllm-gpu0", "vllm-gpu1"):
        args = _manifest(name)["args"]
        assert args["gpu-memory-utilization"] == "FROM_PROFILE"
        assert args["max-num-seqs"] == "FROM_PROFILE"
        assert args["num-gpu-blocks-override"] == "FROM_PROFILE"
        assert args["max-model-len"] == "FROM_PINS"
        assert args["dtype"] == "FROM_PINS"


def test_no_kv_transfer_outside_the_stretch() -> None:
    """Only the P/D configuration may emit orch_kv_transfer_total."""
    for name in ("vllm-gpu0", "vllm-gpu1"):
        text = (CLUSTER / "engines" / f"{name}.yaml").read_text()
        assert "kv-transfer-config:" not in text


def test_the_gateway_knows_both_replicas_and_runs_aggregated() -> None:
    gw = yaml.safe_load((CLUSTER / "gateway" / "orch-serve.yaml").read_text())
    assert gw["port"] == 8080
    assert gw["env"]["LAB_TOPOLOGY"] == "aggregated"
    assert "8000" in gw["env"]["PREFILL_URLS"] and "8001" in gw["env"]["PREFILL_URLS"]


def test_overflow_is_disabled_for_the_controlled_experiments() -> None:
    """A request that leaves the cluster is not a measurement of the cluster."""
    gw = yaml.safe_load((CLUSTER / "gateway" / "orch-serve.yaml").read_text())
    assert gw["overflow"]["enabled"] is False
    assert gw["overflow"]["reason"]


# ---- the launcher -------------------------------------------------------

def _launch(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(LAUNCH), *args],
        capture_output=True, text=True, timeout=120, cwd=ROOT,
    )


def _derived_profiles(tmp_path: Path) -> Path:
    data = pinmod.derive(
        211_000, block_size=16, reservation_tokens=11_000,
        seats=32, source="metrics/calibration.json",
    )
    lines = ["[meta]"] + [f"{k} = {json.dumps(v)}" for k, v in data["meta"].items()]
    for name in pinmod.PROFILE_NAMES:
        lines.append(f"\n[{name}]")
        lines += [f"{k} = {json.dumps(v)}" for k, v in data[name].items()]
    path = tmp_path / "profiles.toml"
    path.write_text("\n".join(lines) + "\n")
    return path


def test_the_launcher_refuses_an_unpinned_replica() -> None:
    out = _launch("--engine", "cluster/engines/vllm-gpu0.yaml", "--profile", "normal")
    assert out.returncode == 2
    assert "Refusing to launch" in out.stderr
    assert "pins.toml" in out.stderr


def test_the_launcher_names_the_gaps_for_review() -> None:
    out = _launch("--engine", "cluster/engines/vllm-gpu0.yaml", "--profile", "normal",
                  "--allow-unpinned", "--print")
    assert out.returncode == 0
    assert "model.max_model_len" in out.stdout
    assert "profile gpu_memory_utilization" in out.stdout


def test_the_launcher_renders_the_command_when_everything_is_pinned(tmp_path) -> None:
    out = _launch(
        "--engine", "cluster/engines/vllm-gpu0.yaml", "--profile", "normal", "--print",
        "--pins", str(_filled(tmp_path)), "--profiles", str(_derived_profiles(tmp_path)),
    )
    assert out.returncode == 0, out.stderr
    line = out.stdout.strip()
    assert "CUDA_VISIBLE_DEVICES=0" in line
    assert "--port 8000" in line
    assert "--max-num-seqs 32" in line
    assert "--max-model-len 8192" in line
    assert "--dtype bfloat16" in line
    assert "--enable-prefix-caching" in line
    assert "--scheduling-policy priority" in line
    # Set at normal too, so that both workers hold equal pools.
    assert "--num-gpu-blocks-override 12500" in line


def test_each_worker_gets_its_own_port_on_the_same_device(tmp_path) -> None:
    pins, profiles = _filled(tmp_path), _derived_profiles(tmp_path)
    one = _launch("--engine", "cluster/engines/vllm-gpu1.yaml", "--profile", "normal",
                  "--print", "--pins", str(pins), "--profiles", str(profiles))
    assert "CUDA_VISIBLE_DEVICES=0" in one.stdout
    assert "--port 8001" in one.stdout


def test_the_constrained_profiles_actually_shrink_the_kv_pool(tmp_path) -> None:
    """The point of the whole scheme. `--max-num-seqs` alone would leave a
    full-size pool and KV would never bind."""
    pins, profiles = _filled(tmp_path), _derived_profiles(tmp_path)
    rendered = {}
    for profile in pinmod.PROFILE_NAMES:
        out = _launch("--engine", "cluster/engines/vllm-gpu0.yaml", "--profile", profile,
                      "--print", "--pins", str(pins), "--profiles", str(profiles))
        assert out.returncode == 0, out.stderr
        rendered[profile] = out.stdout
    assert "--num-gpu-blocks-override 5000" in rendered["constrained"]
    assert "--num-gpu-blocks-override 1875" in rendered["severe"]
    # Utilisation is identical, so the pool is the only difference.
    for text in rendered.values():
        assert "--gpu-memory-utilization 0.425" in text


def test_a_flag_marked_from_profile_with_no_mapping_is_a_launch_error(tmp_path) -> None:
    """A new argument cannot be added without saying where its value comes
    from, which is how a hardcoded capacity creeps back in."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("launch_engine", LAUNCH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    with pytest.raises(module.LaunchError, match="no profile field is mapped"):
        module.render(
            {"name": "x", "gpu": 0, "port": 8000, "args": {"made-up": "FROM_PROFILE"}},
            pins={}, profile=object(),
        )
