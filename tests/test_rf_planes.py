"""Per-plane Random Forest (Model A): modes, worst-of aggregation, masking, end-to-end run."""

import json

import numpy as np
import pandas as pd
import pytest

from hyperfind.evaluation.predictions import PROBA_COLUMNS, load_predictions
from hyperfind.features.iqm import FEATURE_NAMES
from hyperfind.models.rf_planes import IGNORE, MODES, PLANES, PlaneFeatures, PlaneRF

D = len(FEATURE_NAMES)
RF = dict(n_estimators=40, random_state=0, n_jobs=1)


def _features(n=240, seed=0, planes_signal=(True, True, True)):
    """
    Plane p's first feature carries plane p's label (0/1/2) plus noise; overall = worst plane.
    Planes are independent, as in the data (separate acquisitions).
    """
    rng = np.random.default_rng(seed)
    probs = [0.6, 0.25, 0.15]
    planes = rng.choice(3, size=(n, 3), p=probs)
    F = rng.normal(0, 1, (n, 3, D)).astype(np.float32)
    for p in range(3):
        if planes_signal[p]:
            F[:, p, 0] += 4.0 * planes[:, p]
    return PlaneFeatures(F, np.ones((n, 3), bool), planes.astype(int), planes.max(axis=1),
                         [f"s{i}" for i in range(n)])


# ── modes ─────────────────────────────────────────────────────────────────────

def test_invalid_mode_rejected():
    for bad in ("axial", "bogus"):
        with pytest.raises(ValueError, match="mode"):
            PlaneRF(bad)
    assert "axial" not in MODES


@pytest.mark.parametrize("mode", ["per_plane", "shared"])
def test_per_plane_modes_learn_planes_and_overall_is_worst_of(mode):
    train, test = _features(300, seed=0), _features(150, seed=1)
    m = PlaneRF(mode, **RF).fit(train)
    pp = m.predict_planes(test)
    assert pp.shape == (150, 3)
    for p in range(3):
        assert (pp[:, p] == test.planes[:, p]).mean() > 0.8
    np.testing.assert_array_equal(m.predict(test), pp.max(axis=1))       # overall = worst plane
    assert (m.predict(test) == test.y).mean() > 0.7


def test_concat_predicts_overall_directly_and_has_no_plane_outputs():
    train, test = _features(300, seed=0), _features(150, seed=1)
    m = PlaneRF("concat", **RF).fit(train)
    assert not m.has_plane_outputs
    with pytest.raises(RuntimeError, match="per-plane"):
        m.predict_planes(test)
    assert (m.predict(test) == test.y).mean() > 0.6


def test_per_plane_trains_one_forest_per_plane_and_shared_one():
    f = _features(120)
    assert set(PlaneRF("per_plane", **RF).fit(f).models) == set(PLANES)
    assert set(PlaneRF("shared", **RF).fit(f).models) == {"shared"}
    assert set(PlaneRF("concat", **RF).fit(f).models) == {"concat"}


def test_plane_with_no_signal_is_not_trusted_but_others_still_are():
    train = _features(300, seed=0, planes_signal=(False, True, True))
    test = _features(150, seed=1, planes_signal=(False, True, True))
    pp = PlaneRF("per_plane", **RF).fit(train).predict_planes(test)
    assert (pp[:, 1] == test.planes[:, 1]).mean() > 0.8
    assert (pp[:, 0] == test.planes[:, 0]).mean() < 0.75               # axial carries no information here


def test_importances_and_oob_per_group():
    m = PlaneRF("per_plane", **RF).fit(_features(150))
    assert set(m.oob_scores()) == set(PLANES)
    imps = m.top_importances(3)
    assert all(len(v) == 3 for v in imps.values())
    assert imps["cor"][0][0] == FEATURE_NAMES[0]                        # the informative feature ranks first
    shared = PlaneRF("shared", **RF).fit(_features(150))
    assert "plane_axi" in shared.models["shared"].feature_names
    concat = PlaneRF("concat", **RF).fit(_features(150))
    assert f"cor_{FEATURE_NAMES[0]}" in concat.models["concat"].feature_names


# ── masking and missing labels ────────────────────────────────────────────────

def test_unusable_plane_is_ignored_when_taking_the_worst():
    f = _features(200)
    m = PlaneRF("per_plane", **RF).fit(f)
    g = f.select(np.ones(len(f), bool))
    g.valid = g.valid.copy()
    g.valid[:, 1] = False                                               # coronal unusable everywhere
    pp = m.predict_planes(g)
    assert (pp[:, 1] == IGNORE).all()
    np.testing.assert_array_equal(m.predict(g), pp[:, [0, 2]].max(axis=1))


def test_training_skips_rows_without_a_plane_label():
    f = _features(200)
    f.planes[:100, 2] = IGNORE                                          # half the sagittal labels unknown
    PlaneRF("per_plane", **RF).fit(f)                                   # does not raise
    f.planes[:, 2] = IGNORE
    with pytest.raises(ValueError, match="quality_SAG_T2"):
        PlaneRF("per_plane", **RF).fit(f)


def test_concat_requires_complete_scans():
    f = _features(120)
    m = PlaneRF("concat", **RF).fit(f)
    f.valid[0, 0] = False
    with pytest.raises(ValueError, match="complete"):
        m.predict(f)
    assert len(m.predict(f.complete())) == 119


def test_save_and_load_roundtrip(tmp_path):
    f = _features(120)
    m = PlaneRF("shared", **RF).fit(f)
    m.save(tmp_path / "m.joblib")
    np.testing.assert_array_equal(PlaneRF.load(tmp_path / "m.joblib").predict(f), m.predict(f))


# ── end to end ────────────────────────────────────────────────────────────────

nib = pytest.importorskip("nibabel")
pytest.importorskip("openpyxl")


def _dataset(tmp_path, n_participants=14):
    """On-disk Swoop-style data with per-plane labels; plane quality changes the image noise."""
    rng = np.random.default_rng(0)
    layouts = {"AXI": (20, 20, 8), "SAG": (8, 20, 20), "COR": (20, 8, 20)}
    rows = []
    for i in range(n_participants):
        name = f"191_{100000 + i}_3M"
        d = tmp_path / "W1_LF" / name
        d.mkdir(parents=True)
        lab = {k: int(rng.choice(3, p=[0.5, 0.3, 0.2])) for k in ("AXI", "COR", "SAG")}
        for k, shape in layouts.items():
            g = np.indices(shape)
            r = sum(((g[a] - shape[a] / 2) / (shape[a] * 0.35)) ** 2 for a in range(3))
            vol = np.exp(-r) * 100 + rng.normal(0, 2 + 10 * lab[k], shape)
            nib.save(nib.Nifti1Image(np.abs(vol).astype(np.float32), np.eye(4)),
                     str(d / f"{name}_T2_{k}.nii.gz"))
        words = {0: "good", 1: "unsure", 2: "bad"}
        worst = max(lab.values())
        rows.append({"scan_name": name, "QC_all_T2": {0: "passed", 1: "unsure", 2: "failed"}[worst],
                     "quality_AXI_T2": words[lab["AXI"]], "quality_COR_T2": words[lab["COR"]],
                     "quality_SAG_T2": words[lab["SAG"]]})
    xl = tmp_path / "labels.xlsx"
    pd.DataFrame(rows).to_excel(xl, index=False)
    return tmp_path, xl


@pytest.mark.parametrize("mode", ["per_plane", "shared", "concat"])
def test_train_rf_end_to_end(tmp_path, mode):
    from hyperfind.training.train_rf import main
    root, xl = _dataset(tmp_path)
    cfg = {
        "data": {"data_root": str(root), "label_files": [str(xl)], "qc_col": "QC_all_T2",
                 "val_frac": 0.2, "test_frac": 0.2},
        "model": {"mode": mode, "n_estimators": 20},
        "output": {"run_dir": str(tmp_path / "run"), "cache_dir": str(tmp_path / "cache")},
        "seed": 0, "n_jobs": 1,
    }
    main(cfg)
    res = json.loads((tmp_path / "run" / "results.json").read_text())
    assert res["mode"] == mode
    for split in ("val", "test"):
        assert 0.0 <= res[split]["overall"]["balanced_accuracy"] <= 1.0
        assert ("planes" in res[split]) == (mode != "concat")
    assert len(list((tmp_path / "cache").glob("*_iqm.npy"))) == 14 * 3     # three planes per scan
    assert (tmp_path / "run" / "rf_model.joblib").is_file()
    for split in ("val", "test"):
        pred = load_predictions(tmp_path / "run" / f"predictions_{split}.csv")
        assert len(pred) == sum(map(sum, res[split]["overall"]["confusion_matrix"]))
        assert np.allclose(pred[list(PROBA_COLUMNS)].sum(axis=1), 1.0)
        assert set(pred["label"]) <= {0, 1, 2}
        assert 0.0 <= res[split]["protocol_metrics"]["accuracy"] <= 1.0


def test_unknown_mode_in_config_is_rejected(tmp_path):
    from hyperfind.training.train_rf import main
    root, xl = _dataset(tmp_path, 8)
    cfg = {"data": {"data_root": str(root), "label_files": [str(xl)]},
           "model": {"mode": "axial"}, "output": {"run_dir": str(tmp_path / "run")}}
    with pytest.raises(ValueError, match="model.mode"):
        main(cfg)


# ── probabilities ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("mode", MODES)
def test_predict_proba_is_a_distribution_over_the_three_grades(mode):
    f = _features(300, seed=1)
    m = PlaneRF(mode, **RF).fit(f)
    p = m.predict_proba(f)
    assert p.shape == (len(f), 3)
    assert np.allclose(p.sum(axis=1), 1.0) and (p >= 0).all()
    # the planes carry the signal, so the most probable grade is right far more often than chance
    assert (p.argmax(1) == f.y).mean() > 0.6


def test_overall_proba_is_worst_of_the_planes():
    f = _features(240, seed=2)
    m = PlaneRF("per_plane", **RF).fit(f)
    pp = m.predict_planes_proba(f)
    assert pp.shape == (len(f), 3, 3)
    p = m.predict_proba(f)
    # P(Good overall) is the product of the planes' P(Good)
    assert np.allclose(p[:, 0], pp[:, :, 0].prod(axis=1))


def test_unusable_plane_drops_out_of_the_overall_probability():
    f = _features(240, seed=3)
    m = PlaneRF("per_plane", **RF).fit(f)
    pp = m.predict_planes_proba(f)
    valid = f.valid.copy()
    valid[:, 2] = False
    g = PlaneFeatures(f.F, valid, f.planes, f.y, f.names)
    p = m.predict_proba(g)
    assert np.allclose(p[:, 0], pp[:, :2, 0].prod(axis=1))
    assert np.allclose(p.sum(axis=1), 1.0)


def test_grade_missing_from_training_gets_zero_probability():
    f = _features(200, seed=4)
    keep = (f.planes != 2).all(axis=1)               # no Poor in any plane
    g = f.select(keep)
    m = PlaneRF("per_plane", **RF).fit(g)
    p = m.predict_proba(g)
    assert p.shape == (len(g), 3)
    assert np.allclose(p[:, 2], 0.0)
