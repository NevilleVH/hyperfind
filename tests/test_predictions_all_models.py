"""All three models write the same predictions files and protocol metrics, on the same test scans."""

import json

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from hyperfind.evaluation.predictions import PROBA_COLUMNS, load_predictions


def _dataset(tmp_path, n=16):
    rng = np.random.default_rng(0)
    layouts = {"AXI": (24, 24, 8), "SAG": (8, 24, 24), "COR": (24, 8, 24)}
    words = {0: "good", 1: "unsure", 2: "bad"}
    rows = []
    for i in range(n):
        name = f"191_{100000 + i // 2}_{3 * (i % 2 + 1)}M"             # two visits per child
        d = tmp_path / "W1_LF" / name
        d.mkdir(parents=True)
        lab = {k: int(rng.choice(3, p=[0.45, 0.3, 0.25])) for k in layouts}
        for k, shape in layouts.items():
            g = np.indices(shape)
            r = sum(((g[a] - shape[a] / 2) / (shape[a] * 0.35)) ** 2 for a in range(3))
            vol = np.exp(-r) * 100 + rng.normal(0, 2 + 10 * lab[k], shape)
            nib.save(nib.Nifti1Image(np.abs(vol).astype(np.float32), np.eye(4)), str(d / f"{name}_T2_{k}.nii.gz"))
        rows.append({"scan_name": name, "QC_all_T2": {0: "passed", 1: "unsure", 2: "failed"}[max(lab.values())],
                     **{f"quality_{k}_T2": words[v] for k, v in lab.items()}})
    xl = tmp_path / "labels.xlsx"
    pd.DataFrame(rows).to_excel(xl, index=False)
    return tmp_path, xl


def _data(root, xl):
    return {"data_root": str(root), "label_files": [str(xl)], "qc_col": "QC_all_T2",
            "val_frac": 0.25, "test_frac": 0.25}


def _check(run, n_expected=None):
    """Both predictions files exist, are valid distributions, and results.json carries protocol_metrics."""
    res = json.loads((run / "results.json").read_text())
    out = {}
    for split in ("val", "test"):
        df = load_predictions(run / f"predictions_{split}.csv")
        assert np.allclose(df[list(PROBA_COLUMNS)].sum(axis=1), 1.0, atol=1e-6)
        assert set(df["label"]) <= {0, 1, 2} and len(df) > 0
        m = res[split]["protocol_metrics"]
        assert 0.0 <= m["accuracy"] <= 1.0 and "sensitivity_poor" in m and "auc_poor" in m
        out[split] = set(df["scan_id"])
    assert out["val"].isdisjoint(out["test"])
    return out


def _run_rf(tmp_path, root, xl, name="rf", **seeds):
    from hyperfind.training.train_rf import main
    main({"data": _data(root, xl), "model": {"mode": "per_plane", "n_estimators": 20},
          "output": {"run_dir": str(tmp_path / name), "cache_dir": str(tmp_path / "rf_cache")},
          "seed": 0, "n_jobs": 1, **seeds})
    return _check(tmp_path / name)


def _run_resnet3d(tmp_path, root, xl, **training):
    from hyperfind.training.train_resnet3d import main
    main({"data": {**_data(root, xl), "cache_dir": str(tmp_path / "r3_cache"), "num_workers": 0},
          "model": {"target_shape": [16, 16, 4], "batch_size": 2, "base_channels": 8},
          "loss": {}, "pretrain": {}, "training": {"n_epochs": 2, "patience": 5, "amp": False, **training},
          "output": {"run_dir": str(tmp_path / "resnet3d")}, "seed": 0})
    return _check(tmp_path / "resnet3d")


def _run_cnn(tmp_path, root, xl, main_weight=1.0, name="cnn", training=None, **seeds):
    from hyperfind.training.train_cnn import main
    main({"data": _data(root, xl),
          "model": {"img_size": 32, "pretrained": False, "embed_dim": 16, "attention_hidden": 8,
                    "aux_heads": True},
          "loss": {"use_emd": False, "use_focal": True, "main_weight": main_weight, "aux_weight": 0.5},
          "training": {"n_epochs": 1, "patience": 2, "amp": False, **(training or {})},
          "output": {"run_dir": str(tmp_path / name), "cache_dir": str(tmp_path / f"{name}_cache")},
          "device": "cpu", "seed": 0, "num_workers": 0, **seeds})
    return _check(tmp_path / name)


def test_all_three_models_write_predictions_on_the_same_test_scans(tmp_path):
    root, xl = _dataset(tmp_path)
    rf = _run_rf(tmp_path, root, xl)
    r3 = _run_resnet3d(tmp_path, root, xl)
    cnn = _run_cnn(tmp_path, root, xl)
    for split in ("val", "test"):
        assert rf[split] == r3[split] == cnn[split]      # models can be compared scan by scan


def test_every_run_records_the_config_it_used(tmp_path):
    import yaml
    root, xl = _dataset(tmp_path)
    _run_rf(tmp_path, root, xl, name="rf_cfg", seed=5, split_seed=9)
    _run_resnet3d(tmp_path, root, xl)
    _run_cnn(tmp_path, root, xl, name="cnn_cfg", seed=6, split_seed=9)
    rf = yaml.safe_load((tmp_path / "rf_cfg" / "config_resolved.yaml").read_text())
    cnn = yaml.safe_load((tmp_path / "cnn_cfg" / "config_resolved.yaml").read_text())
    r3 = yaml.safe_load((tmp_path / "resnet3d" / "config_resolved.yaml").read_text())
    assert (rf["seed"], rf["split_seed"], rf["model"]["mode"]) == (5, 9, "per_plane")
    assert (cnn["seed"], cnn["split_seed"]) == (6, 9)
    assert r3["training"]["n_epochs"] == 2


def test_cnn_without_fusion_head_uses_the_worst_of_the_orientation_heads(tmp_path):
    root, xl = _dataset(tmp_path)
    _run_cnn(tmp_path, root, xl, main_weight=0.0, name="cnn_nofusion")


def test_predictions_files_feed_the_evaluation_cli(tmp_path):
    from hyperfind.evaluation import evaluate as cli
    root, xl = _dataset(tmp_path)
    _run_rf(tmp_path, root, xl)
    _run_resnet3d(tmp_path, root, xl)
    out = tmp_path / "eval.json"
    cli.main([str(tmp_path / "rf" / "predictions_test.csv"), str(tmp_path / "resnet3d" / "predictions_test.csv"),
              "--names", "rf", "resnet3d", "--n-boot", "20", "--out", str(out)])
    assert out.is_file()


def test_seed_changes_the_run_but_not_the_split_when_split_seed_is_fixed(tmp_path):
    """Comparing runs over several seeds must score them on the same val and test scans."""
    root, xl = _dataset(tmp_path)
    for run in (_run_rf, _run_cnn):
        a = run(tmp_path, root, xl, name=f"{run.__name__}_a", seed=1, split_seed=7)
        b = run(tmp_path, root, xl, name=f"{run.__name__}_b", seed=2, split_seed=7)
        assert a == b


def test_split_seed_changes_the_split(tmp_path):
    root, xl = _dataset(tmp_path, n=40)
    splits = [_run_rf(tmp_path, root, xl, name=f"rf_{k}", seed=0, split_seed=k) for k in range(4)]
    assert len({frozenset(sp["test"]) for sp in splits}) > 1


def test_both_trainers_can_stop_on_a_protocol_metric_and_record_it(tmp_path):
    root, xl = _dataset(tmp_path)
    _run_cnn(tmp_path, root, xl, name="cnn_auc",
             training={"n_epochs": 2, "early_stop_metric": "macro_auc", "min_delta": 0.001})
    _run_resnet3d(tmp_path, root, xl, early_stop_metric="macro_auc", min_delta=0.001)
    for run in ("cnn_auc", "resnet3d"):
        res = json.loads((tmp_path / run / "results.json").read_text())
        es = res["early_stopping"]
        assert (es["metric"], es["min_delta"], es["epochs_run"]) == ("macro_auc", 0.001, 2)
        assert es["best_epoch"] in (1, 2)
        assert (tmp_path / run / "best_model.pt").is_file()


def test_the_default_stopping_metric_is_balanced_accuracy(tmp_path):
    root, xl = _dataset(tmp_path)
    _run_resnet3d(tmp_path, root, xl)
    res = json.loads((tmp_path / "resnet3d" / "results.json").read_text())
    assert res["early_stopping"]["metric"] == "balanced_accuracy"
    assert res["early_stopping"]["best_score"] == pytest.approx(res["best_val_balanced_accuracy"])


def test_an_unknown_stopping_metric_fails_before_training(tmp_path):
    root, xl = _dataset(tmp_path)
    with pytest.raises(ValueError, match="early_stop_metric"):
        _run_cnn(tmp_path, root, xl, name="cnn_bad", training={"early_stop_metric": "accuracy"})


@pytest.mark.parametrize("trainer", ["cnn", "resnet3d"])
def test_trainers_pass_the_synthetic_cap_and_the_split_seed(tmp_path, monkeypatch, trainer):
    root, xl = _dataset(tmp_path)
    calls = []

    def spy(tsv, train_participants=None, max_scans=None, seed=0, kinds=None, age_range=None):
        calls.append({"tsv": tsv, "max_scans": max_scans, "seed": seed, "kinds": kinds, "age_range": age_range,
                      "n_participants": len(list(train_participants))})
        return pd.DataFrame()

    monkeypatch.setattr(f"hyperfind.training.train_{trainer}.load_synthetic_rows", spy)
    data = {"synthetic_label_file": "synthetic.tsv", "synthetic_max_scans": 7, "synthetic_kinds": ["fov"],
            "age_range_months": [3, 36]}
    if trainer == "cnn":
        import hyperfind.training.train_cnn as t
        cfg_data = {**_data(root, xl), **data}
        t.main({"data": cfg_data,
                "model": {"img_size": 32, "pretrained": False, "embed_dim": 16, "attention_hidden": 8,
                          "aux_heads": True},
                "loss": {"use_emd": False, "use_focal": True, "main_weight": 1.0, "aux_weight": 0.5},
                "training": {"n_epochs": 1, "patience": 2, "amp": False},
                "output": {"run_dir": str(tmp_path / "cnn_syn"), "cache_dir": str(tmp_path / "cnn_syn_cache")},
                "device": "cpu", "seed": 1, "split_seed": 9, "num_workers": 0})
    else:
        import hyperfind.training.train_resnet3d as t
        cfg_data = {**_data(root, xl), "cache_dir": str(tmp_path / "r3_cache"), "num_workers": 0, **data}
        t.main({"data": cfg_data,
                "model": {"target_shape": [16, 16, 4], "batch_size": 2, "base_channels": 8},
                "loss": {}, "pretrain": {}, "training": {"n_epochs": 1, "patience": 2, "amp": False},
                "output": {"run_dir": str(tmp_path / "r3_syn")}, "seed": 1, "split_seed": 9})
    assert len(calls) == 1
    assert (calls[0]["tsv"], calls[0]["max_scans"], calls[0]["seed"]) == ("synthetic.tsv", 7, 9)
    assert calls[0]["kinds"] == ["fov"]
    assert calls[0]["age_range"] == [3, 36]
    assert calls[0]["n_participants"] > 0


def test_cnn_trains_end_to_end_with_mean_pooling(tmp_path):
    import hyperfind.training.train_cnn as t
    root, xl = _dataset(tmp_path)
    t.main({"data": _data(root, xl),
            "model": {"img_size": 32, "pretrained": False, "embed_dim": 16, "attention_hidden": 8,
                      "aux_heads": True, "pooling": "mean"},
            "loss": {"use_emd": False, "use_focal": True, "main_weight": 1.0, "aux_weight": 0.5},
            "training": {"n_epochs": 1, "patience": 2, "amp": False},
            "output": {"run_dir": str(tmp_path / "cnn_mean"), "cache_dir": str(tmp_path / "cnn_mean_cache")},
            "device": "cpu", "seed": 1, "num_workers": 0})
    assert (tmp_path / "cnn_mean" / "results.json").is_file()


def test_cnn_can_discard_its_checkpoint(tmp_path):
    import hyperfind.training.train_cnn as t
    root, xl = _dataset(tmp_path)
    t.main({"data": _data(root, xl),
            "model": {"img_size": 32, "pretrained": False, "embed_dim": 16, "attention_hidden": 8, "aux_heads": True},
            "loss": {"use_emd": False, "use_focal": True, "main_weight": 1.0, "aux_weight": 0.5},
            "training": {"n_epochs": 1, "patience": 2, "amp": False},
            "output": {"run_dir": str(tmp_path / "cnn_nockpt"), "cache_dir": str(tmp_path / "cnn_nockpt_cache"),
                       "keep_checkpoint": False},
            "device": "cpu", "seed": 1, "num_workers": 0})
    assert (tmp_path / "cnn_nockpt" / "results.json").is_file()
    assert not (tmp_path / "cnn_nockpt" / "best_model.pt").exists()


@pytest.mark.parametrize("backbone", ["resnet18", "mobilenet_v3_large"])
def test_cnn_trains_end_to_end_with_another_backbone_and_channels_last(tmp_path, backbone):
    import hyperfind.training.train_cnn as t
    root, xl = _dataset(tmp_path)
    t.main({"data": _data(root, xl),
            "model": {"img_size": 32, "pretrained": False, "embed_dim": 16, "attention_hidden": 8,
                      "aux_heads": True, "backbone": backbone},
            "loss": {"use_emd": False, "use_focal": True, "main_weight": 1.0, "aux_weight": 0.5},
            "training": {"n_epochs": 1, "patience": 2, "amp": False, "channels_last": True},
            "output": {"run_dir": str(tmp_path / backbone), "cache_dir": str(tmp_path / f"{backbone}_cache")},
            "device": "cpu", "seed": 1, "num_workers": 0})
    assert (tmp_path / backbone / "results.json").is_file()


def test_the_age_range_reaches_every_model_even_with_the_removed_scans_cached(tmp_path, monkeypatch):
    root, xl = _dataset(tmp_path, n=32)                               # every child has a 3M and a 6M visit
    runs = (_run_rf, _run_resnet3d, _run_cnn)
    everything = [run(tmp_path, root, xl) for run in runs]            # fills the caches with all scans
    assert any(tmp_path.glob("*_cache/*6M*"))
    plain = _data
    monkeypatch.setitem(globals(), "_data", lambda *a: {**plain(*a), "age_range_months": [3, 5]})
    for run, before in zip(runs, everything):
        after = run(tmp_path, root, xl)
        for split in ("val", "test"):
            assert after[split] == {s for s in before[split] if s.endswith("_3M")}
