"""The final test-set evaluation: thresholds are frozen without test data, then the test set is scored once."""
import json
import shutil

import numpy as np
import pandas as pd
import pytest

from hyperfind.evaluation import final_test as ft
from hyperfind.evaluation.kfold import choose_threshold

N_VAL, N_TRAIN, N_TEST = 60, 140, 60


def _write(path, ids, labels, rng):
    logits = rng.normal(0, 1, (len(ids), 3)) + 2 * np.eye(3)[labels]
    p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"scan_id": ids, "label": labels, "p_good": p[:, 0], "p_unsure": p[:, 1], "p_poor": p[:, 2]}).to_csv(path, index=False)


@pytest.fixture
def runs(tmp_path, monkeypatch):
    monkeypatch.setattr(ft, "N_SCANS", {"val": N_VAL, "oof": N_VAL + N_TRAIN, "test": N_TEST})
    monkeypatch.setattr(ft, "N_BOOT", 40)
    rng = np.random.default_rng(0)
    n = N_VAL + N_TRAIN + N_TEST
    ids, y = np.array([f"191_{i}_{[3, 6, 36][i % 3]}M" for i in range(n)]), rng.choice([0, 1, 2], n, p=[.5, .3, .2])
    pool, test = slice(0, N_VAL + N_TRAIN), slice(N_VAL + N_TRAIN, n)
    o, k = tmp_path / "o", tmp_path / "k"
    pooled, manifest = k / "kfold" / "seeds_1-2-3-4-5", {}
    for m, ref in ft.MODELS.items():
        for s in ft.SEEDS:
            d = o / f"{ref}_s{s}"
            _write(d / "predictions_val.csv", ids[:N_VAL], y[:N_VAL], rng)
            _write(d / "predictions_test.csv", ids[test], y[test], rng)
            (d / "results.json").write_text("not read")
            _write(pooled / f"oof_{m}_s{s}.csv", ids[pool], y[pool], rng)
            manifest[f"{m}@s{s}"] = ref.replace("/", ":")
    (pooled / "manifest.json").write_text(json.dumps(manifest))
    return o, k, tmp_path / "out"


def _mean_p(o, models, name):
    return np.mean([pd.read_csv(o / f"{ft.MODELS[m]}_s{s}" / name).sort_values("scan_id")["p_poor"].to_numpy()
                    for m in models for s in ft.SEEDS], axis=0)


def test_freeze_uses_the_averaged_validation_scores_and_never_reads_the_test_files(runs):
    o, k, out = runs
    for p in o.rglob("predictions_test.csv"):
        p.write_text("unreadable")
    rec = ft.freeze(o, k, out)
    val = pd.read_csv(o / "cnn_grid/backbone_mobilenet_v3_s1/predictions_val.csv").sort_values("scan_id")
    poor = (val["label"] == 2).to_numpy()
    for name, parts in {"cnn": ["cnn"], "rf": ["rf"], "cnn_resnet": ["cnn", "resnet"]}.items():
        p, t = _mean_p(o, parts, "predictions_val.csv"), rec["thresholds"][name]["primary"]
        assert t == pytest.approx(choose_threshold(p, poor, 0.85), abs=1e-12)
        assert (p[~poor] < t + 1e-12).mean() >= 0.85
    assert set(rec["thresholds"]) == {"cnn", "resnet", "rf", "cnn_resnet"}
    assert rec["thresholds"]["cnn"]["primary"] != rec["thresholds"]["cnn"]["secondary"]
    with pytest.raises(SystemExit, match="already exists"):
        ft.freeze(o, k, out)


def test_score_applies_the_frozen_thresholds_once_and_prints_no_ids(runs, capsys):
    o, k, out = runs
    with pytest.raises(SystemExit, match="freeze step first"):
        ft.score(out)
    rec = ft.main(["freeze", "--runs-root", str(o), "--kfold-root", str(k), "--out-dir", str(out)])
    res = ft.main(["score", "--out-dir", str(out)])
    test = pd.read_csv(o / "cnn_grid/backbone_mobilenet_v3_s1/predictions_test.csv").sort_values("scan_id")
    poor, p = (test["label"] == 2).to_numpy(), _mean_p(o, ["cnn", "resnet"], "predictions_test.csv")
    for role in ("primary", "secondary"):
        got, call = res["models"]["cnn_resnet"][role], p >= rec["thresholds"]["cnn_resnet"][role]
        assert got["sensitivity"]["estimate"] == pytest.approx(call[poor].mean())
        assert got["specificity"]["estimate"] == pytest.approx((~call[~poor]).mean())
    assert len(res["holm_adjusted_p"]) == 9 and not any("cnn_resnet" in c for c in res["comparisons"])
    text = capsys.readouterr().out
    assert "191_" not in text and "Success criteria" in text
    with pytest.raises(SystemExit, match="scored once"):
        ft.score(out)


def test_criteria_need_every_lower_limit_above_its_floor():
    op = lambda se, sp: {"sensitivity": {"ci_low": se}, "specificity": {"ci_low": sp}}
    assert ft.criteria(op(0.61, 0.81), {"ci_low": 0.81})["met"]
    assert not ft.criteria(op(0.60, 0.81), {"ci_low": 0.81})["met"]          # equal is not above
    assert not ft.criteria(op(0.61, 0.79), {"ci_low": 0.81})["met"]
    assert not ft.criteria(op(0.61, 0.81), {"ci_low": 0.79})["met"]


def test_freeze_stops_on_a_missing_run_or_the_wrong_scans(runs, monkeypatch):
    o, k, out = runs
    shutil.move(o / "rf_mode/baseline_s4", o / "moved")
    with pytest.raises(SystemExit, match="baseline_s4"):
        ft.freeze(o, k, out)
    shutil.move(o / "moved", o / "rf_mode/baseline_s4")
    monkeypatch.setitem(ft.N_SCANS, "val", N_VAL + 1)
    with pytest.raises(ValueError, match="wrong folder"):
        ft.freeze(o, k, out)
    assert not (out / "thresholds.json").exists()


def test_score_stops_if_a_run_changed_after_the_freeze(runs):
    o, k, out = runs
    ft.freeze(o, k, out)
    p = o / "resnet3d_grid/lr_lower_s2/predictions_val.csv"
    p.write_text(p.read_text() + "\n")
    with pytest.raises(SystemExit, match="changed after"):
        ft.score(out)
    assert not (out / "results.json").exists()


def test_score_stops_if_a_test_participant_was_trained_on(runs):
    o, k, out = runs
    ft.freeze(o, k, out)
    for p in o.rglob("predictions_test.csv"):
        d = pd.read_csv(p)
        d.loc[0, "scan_id"] = "191_0_3M"
        d.to_csv(p, index=False)
    with pytest.raises(ValueError, match="training and validation"):
        ft.score(out)
