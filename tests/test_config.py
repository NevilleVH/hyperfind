"""Config merging, --set overrides, output sub-directory and device selection."""

import argparse
from pathlib import Path
import logging

import pytest
import torch
import yaml

from hyperfind.utils.config import (
    add_config_args,
    apply_output_subdir,
    apply_overrides,
    deep_merge,
    load_config,
    save_resolved_config,
)
from hyperfind.utils.device import resolve_device


# ── merging ───────────────────────────────────────────────────────────────────

def test_deep_merge_nested_and_non_mutating():
    base = {"data": {"a": 1, "b": 2}, "x": 1}
    over = {"data": {"b": 3, "c": 4}, "y": 2}
    out = deep_merge(base, over)
    assert out == {"data": {"a": 1, "b": 3, "c": 4}, "x": 1, "y": 2}
    assert base == {"data": {"a": 1, "b": 2}, "x": 1}          # inputs untouched


def test_deep_merge_replaces_lists_and_scalars():
    assert deep_merge({"l": [1, 2]}, {"l": [3]}) == {"l": [3]}


def test_load_config_merges_files_left_to_right(tmp_path):
    a, b = tmp_path / "a.yaml", tmp_path / "b.yaml"
    a.write_text(yaml.safe_dump({"data": {"max_scans": None, "root": "/x"}, "seed": 1}))
    b.write_text(yaml.safe_dump({"data": {"max_scans": 40}}))
    cfg = load_config([a, b])
    assert cfg == {"data": {"max_scans": 40, "root": "/x"}, "seed": 1}


# ── overrides ─────────────────────────────────────────────────────────────────

def test_overrides_are_typed_by_yaml():
    cfg = {"data": {"max_scans": None}, "model": {"pretrained": True}, "training": {}}
    apply_overrides(cfg, [
        "data.max_scans=40",
        "model.pretrained=false",
        "data.dataset_filter=[khula]",
        "training.lr=1.0e-3",
        "data.cache_dir=null",
    ])
    assert cfg["data"]["max_scans"] == 40
    assert cfg["model"]["pretrained"] is False
    assert cfg["data"]["dataset_filter"] == ["khula"]
    assert cfg["training"]["lr"] == pytest.approx(1e-3)
    assert cfg["data"]["cache_dir"] is None


def test_override_of_unknown_key_warns_but_applies(caplog):
    cfg = {"data": {}}
    with caplog.at_level(logging.WARNING):
        apply_overrides(cfg, ["data.max_scnas=5"])          # typo
    assert "typo" in caplog.text
    assert cfg["data"]["max_scnas"] == 5


def test_override_of_existing_key_does_not_warn(caplog):
    with caplog.at_level(logging.WARNING):
        apply_overrides({"data": {"max_scans": None}}, ["data.max_scans=5"])
    assert caplog.text == ""


@pytest.mark.parametrize("bad", ["novalue", "=3"])
def test_malformed_override_raises(bad):
    with pytest.raises(ValueError):
        apply_overrides({}, [bad])


def test_cli_arguments_parse():
    p = argparse.ArgumentParser()
    add_config_args(p)
    args = p.parse_args(["--config", "a.yaml", "b.yaml", "--set", "x=1", "--set", "y.z=2"])
    assert args.config == ["a.yaml", "b.yaml"]
    assert args.overrides == ["x=1", "y.z=2"]


# ── output sub-directory ──────────────────────────────────────────────────────

def test_subdir_redirects_run_and_nested_cache():
    cfg = {"output": {"run_dir": "runs/rf_baseline",
                      "cache_dir": "runs/rf_baseline/iqm_cache", "subdir": "local"}}
    apply_output_subdir(cfg)
    assert cfg["output"]["run_dir"] == "runs/local/rf_baseline"
    assert cfg["output"]["cache_dir"] == "runs/local/rf_baseline/iqm_cache"


def test_subdir_redirects_synthetic_output_dir():
    cfg = {"output": {"synthetic_dir": "data/synthetic_poor", "run_dir": "runs/synthetic_validation/tb",
                      "subdir": "local"}}
    apply_output_subdir(cfg)
    assert cfg["output"]["synthetic_dir"] == "data/local/synthetic_poor"


def test_subdir_redirects_external_and_data_caches():
    cfg = {"output": {"run_dir": "runs/r", "cache_dir": "elsewhere/cache", "subdir": "local"},
           "data": {"cache_dir": "data/volume_cache_128x128x32"}}
    apply_output_subdir(cfg)
    assert cfg["output"]["cache_dir"] == "elsewhere/local/cache"
    assert cfg["data"]["cache_dir"] == "data/local/volume_cache_128x128x32"


@pytest.mark.parametrize("subdir", [None, ""])
def test_no_subdir_leaves_paths_alone(subdir):
    cfg = {"output": {"run_dir": "runs/r", "cache_dir": "runs/r/c", "subdir": subdir}}
    apply_output_subdir(cfg)
    assert cfg["output"]["run_dir"] == "runs/r" and cfg["output"]["cache_dir"] == "runs/r/c"


def test_shipped_local_example_is_valid_and_merges_with_every_model_config():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "configs"
    for model_cfg in ("rf.yaml", "cnn.yaml", "resnet3d.yaml"):
        cfg = load_config([root / model_cfg, root / "local.example.yaml"])
        assert cfg["data"]["max_scans"] == 40
        assert "local" in cfg["output"]["run_dir"]
        assert cfg["data"]["num_workers"] == 0 and cfg["num_workers"] == 0


# ── device ────────────────────────────────────────────────────────────────────

def test_device_auto_and_cpu():
    expected = "cuda" if torch.cuda.is_available() else "cpu"
    assert resolve_device("auto").type == expected
    assert resolve_device(None).type == expected
    assert resolve_device("CPU").type == "cpu"


def test_device_unknown_raises():
    with pytest.raises(ValueError, match="Unknown device"):
        resolve_device("tpu")


@pytest.mark.skipif(torch.cuda.is_available(), reason="CUDA present")
def test_explicit_cuda_without_cuda_raises():
    with pytest.raises(RuntimeError, match="CUDA"):
        resolve_device("cuda")


def test_explicit_mps_unavailable_raises(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="MPS"):
        resolve_device("mps")


# ── recording the config a run used ───────────────────────────────────────────

def test_save_resolved_config_writes_what_the_run_used(tmp_path):
    cfg = {"seed": 3, "split_seed": 42, "data": {"label_files": ["a.xlsx", "b.xlsx"]},
           "loss": {"use_emd": False, "focal_gamma": 0}, "model": {"max_depth": None}}
    path = save_resolved_config(cfg, tmp_path)
    assert path == tmp_path / "config_resolved.yaml"
    assert yaml.safe_load(path.read_text()) == cfg


def test_save_resolved_config_never_stops_a_run(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        assert save_resolved_config({"x": object()}, tmp_path) is None
        assert save_resolved_config({"x": 1}, tmp_path / "missing_dir") is None
    assert caplog.text.count("Could not save the resolved config") == 2


# ── ${NAME} / ${NAME:-default} from the environment ──────────────────────────

from hyperfind.utils.config import expand_env  # noqa: E402


def test_expand_env_uses_the_variable_then_the_default():
    assert expand_env("${W:-.}/runs/x", {"W": "/scratch/u"}) == "/scratch/u/runs/x"
    assert expand_env("${W:-.}/runs/x", {}) == "./runs/x"
    assert expand_env("${W:-.}/runs/x", {"W": ""}) == "./runs/x"          # empty counts as unset
    assert expand_env("${W:-}x", {}) == "x"                              # empty default is allowed
    assert expand_env(["${A}", {"k": "${A}/b"}, 3, None], {"A": "z"}) == ["z", {"k": "z/b"}, 3, None]


def test_expand_env_without_a_default_is_an_error_when_unset():
    with pytest.raises(ValueError, match="NOPE"):
        expand_env("${NOPE}/x", {})


def test_load_config_expands_files_and_overrides(tmp_path, monkeypatch):
    f = tmp_path / "c.yaml"
    f.write_text("output:\n  run_dir: ${HYPERFIND_WORKDIR:-.}/runs/r\n  cache_dir: ${HYPERFIND_WORKDIR:-.}/runs/r/cache\n")
    monkeypatch.delenv("HYPERFIND_WORKDIR", raising=False)
    assert load_config(f)["output"]["run_dir"] == "./runs/r"
    monkeypatch.setenv("HYPERFIND_WORKDIR", "/scratch/u")
    cfg = load_config(f, ["output.other=${HYPERFIND_WORKDIR}/o"])
    assert cfg["output"]["run_dir"] == "/scratch/u/runs/r" and cfg["output"]["other"] == "/scratch/u/o"
    cfg = load_config(f, ["output.subdir=local"])                         # subdir logic sees the expanded paths
    assert cfg["output"]["run_dir"] == "/scratch/u/runs/local/r"
    assert cfg["output"]["cache_dir"] == "/scratch/u/runs/local/r/cache"


@pytest.mark.parametrize("name", ["rf", "cnn", "resnet3d", "synthetic"])
def test_shipped_configs_keep_outputs_under_the_workdir_when_set(name, monkeypatch):
    repo = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("HYPERFIND_WORKDIR", "/scratch/u")
    cfg = load_config(repo / "configs" / f"{name}.yaml")
    paths = [cfg["output"].get(k) for k in ("run_dir", "cache_dir", "synthetic_dir")] + [cfg.get("data", {}).get("cache_dir")]
    assert [p for p in paths if p] and all(p.startswith("/scratch/u/") for p in paths if p)
    monkeypatch.delenv("HYPERFIND_WORKDIR")
    cfg = load_config(repo / "configs" / f"{name}.yaml")                  # elsewhere: relative, as before
    assert all(not p.startswith("/") for p in (cfg["output"].get("run_dir"),) if p)


def test_slurm_scripts_layer_local_yaml_after_the_model_config():
    repo = Path(__file__).resolve().parents[1]
    for script in ("slurm_train.sh", "slurm_rf.sh"):
        text = (repo / "scripts" / script).read_text()
        assert "configs/local.yaml" in text and "--config ${CONFIGS}" in text
        assert text.index('CONFIGS="/workspace/${CONFIG}"') < text.index('CONFIGS="${CONFIGS} /workspace/configs/local.yaml"')


def test_slurm_scripts_end_with_the_training_exit_code():
    repo = Path(__file__).resolve().parents[1]
    for script in ("slurm_train.sh", "slurm_rf.sh"):
        lines = [l for l in (repo / "scripts" / script).read_text().splitlines() if l.strip()]
        assert lines[-1] == 'exit "${STATUS}"'
        assert any(l.startswith("STATUS=$?") for l in lines)
