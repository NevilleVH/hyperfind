"""Age groups from scan names, within-age metrics in the k-fold report, and the RF's age adjustment."""
import numpy as np
import pandas as pd
import pytest

from hyperfind.evaluation import kfold
from hyperfind.evaluation.strata import age_group, age_months, dataset, group_order, stratum, within_group_auc
from hyperfind.features.age_adjust import AgeReference
from hyperfind.models.rf_planes import PlaneFeatures


def test_age_groups_from_scan_names():
    assert age_months("191_123_12M") == 12 and dataset("191_123_12M") == "Khula"
    assert [age_group(f"191_1_{m}M") for m in (3, 6, 12, 18, 24, 36, 54)] == [
        "3M", "6M", "12M", "18-24M", "18-24M", "36M+", "36M+"]
    assert dataset("582_5_T3") == "SPACE"


def test_space_visits_are_mapped_to_ages():
    assert [age_months(f"582_1_T{v}") for v in range(1, 6)] == [3, 6, 12, 18, 24]
    assert [age_group(f"582_1_T{v}") for v in range(1, 6)] == ["3M", "6M", "12M", "18-24M", "18-24M"]
    assert stratum("582_9_T1") == "SPACE 3M" and stratum("191_9_3M") == "Khula 3M"
    assert np.isnan(age_months("582_9_T9")) and age_group("582_9_T9").startswith("unknown age")


def test_strata_are_ordered_khula_first_youngest_first():
    got = group_order(["SPACE 6M", "Khula 36M+", "Khula 3M", "SPACE 3M", "unknown age (T9)", "Khula 12M"])
    assert got == ["Khula 3M", "Khula 12M", "Khula 36M+", "SPACE 3M", "SPACE 6M", "unknown age (T9)"]


def test_within_group_auc_ignores_an_age_trend():
    rng = np.random.default_rng(0)
    n = 4000
    young = rng.random(n) < 0.5
    poor = rng.random(n) < np.where(young, 0.5, 0.1)               # young children are more often Poor
    score = np.where(young, 0.7, 0.2) + rng.normal(0, 0.05, n)      # the score knows only the age
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(poor, score) > 0.7                        # pooled: looks good
    assert abs(within_group_auc(poor, score, young.astype(int)) - 0.5) < 0.05
    informative = score + 0.3 * poor
    assert within_group_auc(poor, informative, young.astype(int)) > 0.9


def test_within_group_auc_skips_groups_without_both_classes():
    poor = np.array([1, 0, 1, 0, 0, 0])
    score = np.array([0.9, 0.1, 0.8, 0.2, 0.3, 0.4])
    groups = np.array(["a", "a", "a", "a", "b", "b"])                # b has no Poor
    assert within_group_auc(poor, score, groups) == 1.0


def _write(root, n_part=120, folds=4):
    rng = np.random.default_rng(1)
    tps = ["3M", "6M", "12M", "T1", "T2"]
    ids = [f"{191 if t.endswith('M') else 582}_{i}_{t}" for i, t in enumerate(rng.choice(tps, n_part))]
    y = rng.choice([0, 1, 2], n_part, p=[0.5, 0.3, 0.2])
    fold_of = np.arange(n_part) % folds
    for f in range(folds):
        idx = np.flatnonzero(fold_of == f)
        p = np.exp(rng.normal(0, 1, (len(idx), 3)) + 2 * np.eye(3)[y[idx]])
        p /= p.sum(1, keepdims=True)
        d = root / "spec" / f"v_f{f}_s1"
        d.mkdir(parents=True)
        pd.DataFrame({"scan_id": [ids[i] for i in idx], "label": y[idx], "p_good": p[:, 0], "p_unsure": p[:, 1],
                      "p_poor": p[:, 2]}).to_csv(d / "predictions_oof.csv", index=False)


def test_report_has_within_age_auc_and_by_age_table(tmp_path, capsys):
    _write(tmp_path)
    raw = kfold.main(["--runs-root", str(tmp_path), "--n-folds", "4", "--seeds", "1", "--model", "m=spec:v",
                      "--n-boot", "40", "--by-age"])
    out = capsys.readouterr().out
    est, lo, hi = raw["m"]["poor_auc_within_dataset_age"]
    assert 0.5 < est <= 1 and lo <= est <= hi
    assert "Poor AUC within dataset+age" in out and "By dataset and age group" in out
    assert "Khula 3M" in out and "SPACE 3M" in out and "SPACE 6M" in out
    pooled = pd.read_csv(tmp_path / "kfold" / "seeds_1" / "oof_m.csv")
    assert set(pooled["age_group"]) == {"3M", "6M", "12M"}                 # SPACE T1, T2 -> 3M, 6M


def test_by_age_marks_a_group_with_too_few_poor_scans(tmp_path, capsys):
    _write(tmp_path, n_part=40)
    kfold.main(["--runs-root", str(tmp_path), "--n-folds", "4", "--seeds", "1", "--model", "m=spec:v",
                "--n-boot", "20", "--by-age"])
    assert "Poor)" in capsys.readouterr().out                         # e.g. "(<8 Poor)"


# ── the RF's age adjustment ───────────────────────────────────────────────────

def _features(names, y, shift_by_tp, poor_shift=0.0, seed=0):
    rng = np.random.default_rng(seed)
    n, d = len(names), 4
    F = rng.normal(0, 0.1, (n, 3, d)).astype(np.float32)
    for i, name in enumerate(names):
        F[i] += shift_by_tp[name.rsplit("_", 1)[-1]] + poor_shift * (y[i] == 2)
    valid = np.ones((n, 3), bool)
    return PlaneFeatures(F, valid, np.tile(np.asarray(y)[:, None], (1, 3)), np.asarray(y), list(names))


def test_age_adjustment_removes_the_age_shift_and_keeps_the_poor_shift():
    shift = {"3M": 5.0, "12M": 1.0, "T1": -2.0}
    rng = np.random.default_rng(0)
    names = [f"{191 if t != 'T1' else 582}_{i}_{t}" for i, t in enumerate(rng.choice(list(shift), 600))]
    y = rng.choice([0, 2], 600)
    f = _features(names, y, shift, poor_shift=1.0)
    adj = AgeReference(min_good=20).fit(f).apply(f)
    tps = np.array([n.rsplit("_", 1)[-1] for n in names])
    for tp in shift:
        good = (tps == tp) & (y == 0)
        poor = (tps == tp) & (y == 2)
        assert abs(adj.F[good].mean()) < 0.05                      # Good scans centred at every age
        assert abs(adj.F[poor].mean() - 1.0) < 0.05                # Poor scans keep their own shift


def test_age_reference_uses_training_scans_only_and_falls_back():
    shift = {"3M": 5.0, "6M": 3.0}
    train_names = [f"191_{i}_3M" for i in range(40)] + [f"191_{i}_6M" for i in range(40, 45)]   # 6M: 5 Good < min_good
    train = _features(train_names, [0] * 45, shift)
    ref = AgeReference(min_good=20).fit(train)
    other = _features(["191_900_3M", "191_901_6M", "191_902_24M"], [0, 0, 0], {"3M": 5.0, "6M": 3.0, "24M": 1.0})
    adj = ref.apply(other)
    assert abs(adj.F[0].mean()) < 0.1                               # known timepoint: its own median
    dataset_median = np.median(train.F[:, 0], axis=0)               # 6M and 24M use the Khula-wide median instead
    np.testing.assert_allclose(adj.F[1, 0], other.F[1, 0] - dataset_median, atol=1e-4)
    np.testing.assert_allclose(adj.F[2, 0], other.F[2, 0] - dataset_median, atol=1e-4)


def test_age_adjustment_leaves_unusable_planes_at_zero():
    f = _features([f"191_{i}_3M" for i in range(30)], [0] * 30, {"3M": 2.0})
    f.valid[0, 1] = False
    f.F[0, 1] = 0
    adj = AgeReference().fit(f).apply(f)
    assert (adj.F[0, 1] == 0).all() and adj.valid[0, 1] == False  # noqa: E712


def test_age_reference_needs_good_scans():
    f = _features([f"191_{i}_3M" for i in range(5)], [2] * 5, {"3M": 1.0})
    with pytest.raises(ValueError, match="Good"):
        AgeReference().fit(f)
