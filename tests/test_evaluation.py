"""Three-class metrics, participant-level bootstrap and model comparison (hyperfind/evaluation)."""

import itertools
import json

import numpy as np
import pytest
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score

from hyperfind.evaluation import evaluate as evaluate_cli
from hyperfind.evaluation.metrics import (
    cluster_bootstrap, confusion_matrix, error_breakdown, evaluate_predictions, holm, mcnemar_exact,
    paired_bootstrap, point_metrics, sensitivity_specificity, worst_of_proba)
from hyperfind.evaluation.predictions import load_predictions, participant_from_scan_name, save_predictions


def onehot(pred):
    return np.eye(3)[np.asarray(pred)]


def noisy_proba(y, rng, sharpness=1.0):
    """Probabilities that favour the true grade by an amount that makes the classifier imperfect."""
    logits = rng.normal(size=(len(y), 3)) + sharpness * np.eye(3)[y]
    e = np.exp(logits)
    return e / e.sum(1, keepdims=True)


# ── point metrics ─────────────────────────────────────────────────────────────

Y = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, 2])
PRED = np.array([0, 0, 0, 1, 1, 1, 0, 2, 1, 0])
CM = np.array([[3, 1, 0],
               [1, 2, 0],
               [1, 1, 1]])


def test_confusion_matrix_rows_are_rated_grade():
    assert (confusion_matrix(Y, PRED) == CM).all()


def test_one_versus_rest_sensitivity_and_specificity_by_hand():
    sens, spec = sensitivity_specificity(CM)
    np.testing.assert_allclose(sens, [3 / 4, 2 / 3, 1 / 3])
    # Good: tp 3, fn 1, fp 2, tn 4.  Unsure: tp 2, fn 1, fp 2, tn 5.  Poor: tp 1, fn 2, fp 0, tn 7.
    np.testing.assert_allclose(spec, [4 / 6, 5 / 7, 7 / 7])


def test_macro_sensitivity_is_balanced_accuracy_and_kappa_matches_sklearn():
    m = point_metrics(Y, onehot(PRED))
    assert m["macro_sensitivity"] == pytest.approx(balanced_accuracy_score(Y, PRED))
    assert m["quadratic_kappa"] == pytest.approx(cohen_kappa_score(Y, PRED, weights="quadratic"))
    assert m["accuracy"] == pytest.approx(0.6)


def test_error_breakdown_by_hand():
    e = error_breakdown(CM)
    # 4 errors: Good->Unsure, Unsure->Good, Poor->Unsure (all adjacent) and Poor->Good.
    assert e["adjacent_error_share"] == pytest.approx(3 / 4)       # (0,1), (1,0), (2,1)
    assert e["good_poor_error_share"] == pytest.approx(1 / 4)      # (2,0)
    assert e["poor_predicted_good_rate"] == pytest.approx(1 / 3)


def test_perfect_predictions():
    m = point_metrics(Y, onehot(Y))
    for k in ("sensitivity_good", "specificity_poor", "auc_unsure", "macro_auc", "quadratic_kappa", "accuracy"):
        assert m[k] == pytest.approx(1.0)
    assert np.isnan(m["adjacent_error_share"])          # no errors, no share


def test_grade_absent_from_data_gives_nan_and_macro_skips_it():
    y = np.array([0, 0, 2, 2])
    m = point_metrics(y, onehot(y))
    assert np.isnan(m["sensitivity_unsure"]) and np.isnan(m["auc_unsure"])
    assert m["macro_sensitivity"] == pytest.approx(1.0)
    assert m["macro_auc"] == pytest.approx(1.0)


def test_good_vs_not_good_is_the_good_grade_with_roles_swapped():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 200)
    p = noisy_proba(y, rng)
    m = point_metrics(y, p)
    from sklearn.metrics import roc_auc_score
    assert m["auc_good"] == pytest.approx(roc_auc_score(y > 0, p[:, 1] + p[:, 2]))
    assert m["auc_poor"] == pytest.approx(roc_auc_score(y == 2, p[:, 2]))


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        point_metrics(np.array([0, 1]), np.array([[0.5, 0.5, 0.5], [1, 0, 0]]))     # rows do not sum to 1
    with pytest.raises(ValueError):
        point_metrics(np.array([0, 3]), np.full((2, 3), 1 / 3))                     # label out of range
    with pytest.raises(ValueError):
        point_metrics(np.array([0, 1]), np.full((3, 3), 1 / 3))                     # length mismatch


# ── overall grade from planes ────────────────────────────────────────────────

def test_worst_of_proba_certain_planes():
    planes = np.stack([onehot([0, 0, 1, 2]), onehot([0, 1, 1, 0]), onehot([0, 0, 0, 0])], axis=1)   # (4, 3, 3)
    np.testing.assert_allclose(worst_of_proba(planes).argmax(1), [0, 1, 1, 2])


def test_worst_of_proba_matches_brute_force_enumeration():
    rng = np.random.default_rng(1)
    p = rng.dirichlet(np.ones(3), size=(5, 3))
    got = worst_of_proba(p)
    for n in range(5):
        want = np.zeros(3)
        for combo in itertools.product(range(3), repeat=3):
            want[max(combo)] += np.prod([p[n, pl, g] for pl, g in enumerate(combo)])
        np.testing.assert_allclose(got[n], want)
    np.testing.assert_allclose(got.sum(1), 1.0)


def test_worst_of_proba_ignores_unusable_planes_and_needs_one_usable():
    p = np.stack([onehot([0]), onehot([2]), onehot([0])], axis=1)
    assert worst_of_proba(p, np.array([[True, False, True]])).argmax() == 0
    with pytest.raises(ValueError):
        worst_of_proba(p, np.array([[False, False, False]]))


# ── bootstrap ─────────────────────────────────────────────────────────────────

def _children_data(n_children=40, visits=5, seed=0):
    """Each child's scans are copies, so scans of one child are perfectly correlated."""
    rng = np.random.default_rng(seed)
    y_c = rng.integers(0, 3, n_children)
    p_c = noisy_proba(y_c, rng, sharpness=1.5)
    y = np.repeat(y_c, visits)
    p = np.repeat(p_c, visits, axis=0)
    groups = np.repeat(np.arange(n_children), visits)
    return y, p, groups


def test_bootstrap_is_deterministic_and_interval_contains_estimate():
    y, p, g = _children_data()
    a = cluster_bootstrap(y, p, g, n_boot=200, seed=3)
    b = cluster_bootstrap(y, p, g, n_boot=200, seed=3)
    assert a == b
    for k in ("macro_auc", "macro_sensitivity", "quadratic_kappa"):
        assert a[k]["ci_low"] <= a[k]["estimate"] <= a[k]["ci_high"]


def test_resampling_participants_gives_wider_intervals_than_resampling_scans_when_scans_are_correlated():
    y, p, g = _children_data()
    by_child = cluster_bootstrap(y, p, g, n_boot=300, seed=0)["macro_auc"]
    by_scan = cluster_bootstrap(y, p, None, n_boot=300, seed=0)["macro_auc"]
    assert (by_child["ci_high"] - by_child["ci_low"]) > 1.5 * (by_scan["ci_high"] - by_scan["ci_low"])


def test_undefined_replicates_are_counted_not_averaged_in():
    y = np.array([0] * 30 + [2] * 30 + [1] * 2)             # the Unsure grade is rare
    rng = np.random.default_rng(0)
    p = noisy_proba(y, rng)
    r = cluster_bootstrap(y, p, None, n_boot=200, seed=0)["sensitivity_unsure"]
    assert r["n_valid"] < 200 and np.isfinite(r["ci_low"])


def test_stratum_with_too_few_scans_is_descriptive_only():
    rng = np.random.default_rng(0)
    y = np.concatenate([rng.integers(0, 3, 90), np.array([0, 0, 1, 1, 2, 2])])
    p = noisy_proba(y, rng)
    strata = np.array(["big"] * 90 + ["small"] * 6)
    r = evaluate_predictions(y, p, np.arange(len(y)), strata, n_boot=50, min_per_class=10)["strata"]
    assert r["small"]["adequate"] is False and "ci_low" not in r["small"]["metrics"]["macro_auc"]
    assert r["big"]["adequate"] is True and "ci_low" in r["big"]["metrics"]["macro_auc"]


# ── comparison ────────────────────────────────────────────────────────────────

def test_mcnemar_exact_matches_hand_calculation():
    y = np.zeros(14, int)
    pa = onehot([0] * 10 + [1] * 2 + [0] * 2)             # A right on 12, wrong on 2
    pb = onehot([1] * 10 + [0] * 2 + [0] * 2)             # B right on 4, wrong on 10
    r = mcnemar_exact(y, pa, pb)
    assert (r["a_correct_only"], r["b_correct_only"]) == (10, 2)
    assert r["p_value"] == pytest.approx(2 * (1 + 12 + 66) / 4096)   # exact two-sided binomial(12, 0.5), X <= 2
    assert mcnemar_exact(y, pa, pa)["p_value"] == 1.0


def test_holm_adjustment():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})


def test_paired_bootstrap_identical_models_have_zero_difference():
    y, p, g = _children_data()
    r = paired_bootstrap(y, p, p, g, n_boot=100)
    assert r["macro_auc"]["difference"] == 0 and r["macro_auc"]["p_value"] == 1.0


def test_paired_bootstrap_detects_a_clearly_better_model():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 300)
    good, bad = noisy_proba(y, rng, 4.0), noisy_proba(y, rng, 0.2)
    r = paired_bootstrap(y, good, bad, None, n_boot=200)
    assert r["macro_auc"]["difference"] > 0.2 and r["macro_auc"]["p_value"] < 0.05


# ── files and command line ───────────────────────────────────────────────────

def test_participant_from_scan_name():
    assert participant_from_scan_name("191_11173897_3M") == "191_11173897"
    assert participant_from_scan_name("582_10001210_T2") == "582_10001210"


def test_predictions_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 6)
    p = noisy_proba(y, rng)
    path = save_predictions(tmp_path / "a" / "p.csv", [f"191_{i}_3M" for i in range(6)], y, p, age_group=["3M"] * 6)
    df = load_predictions(path)
    np.testing.assert_allclose(df[["p_good", "p_unsure", "p_poor"]].to_numpy(), p)
    assert list(df["participant_id"]) == [f"191_{i}" for i in range(6)] and "age_group" in df


def test_cli_compares_models_and_writes_json(tmp_path):
    rng = np.random.default_rng(0)
    n = 120
    ids = [f"191_{i // 3}_{['3M', '6M', '12M'][i % 3]}" for i in range(n)]
    y = rng.integers(0, 3, n)
    age = [i.split("_")[2] for i in ids]
    for name, sharp in (("rf", 1.0), ("cnn", 3.0)):
        save_predictions(tmp_path / name / "test_predictions.csv", ids, y, noisy_proba(y, rng, sharp), age_group=age)
    out = tmp_path / "eval.json"
    res = evaluate_cli.main([str(tmp_path / "rf" / "test_predictions.csv"), str(tmp_path / "cnn" / "test_predictions.csv"),
                             "--strata-col", "age_group", "--n-boot", "50", "--min-per-class", "3", "--out", str(out)])
    assert set(res["models"]) == {"rf", "cnn"} and "rf vs cnn" in res["comparisons"]
    assert "rf vs cnn | mcnemar" in res["holm_adjusted_p"] and len(res["holm_adjusted_p"]) == 3
    assert res["models"]["rf"]["n_participants"] == 40
    assert json.loads(out.read_text())["models"]["cnn"]["metrics"]["macro_auc"]["estimate"] > \
        res["models"]["rf"]["metrics"]["macro_auc"]["estimate"]


# ── export_predictions / softmax (shared by the three training scripts) ───────

def test_softmax_is_stable_and_normalised():
    from hyperfind.evaluation.predictions import softmax
    p = softmax(np.array([[1000.0, 1001.0, 999.0], [0.0, 0.0, 0.0]]))
    assert np.isfinite(p).all() and np.allclose(p.sum(axis=1), 1.0)
    assert np.allclose(p[1], 1 / 3) and p[0].argmax() == 1


def test_export_predictions_writes_a_loadable_file_and_matching_metrics(tmp_path):
    from hyperfind.evaluation.predictions import export_predictions, load_predictions
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 60)
    proba = rng.dirichlet(np.ones(3), 60)
    ids = [f"191_{1000 + i // 2}_{3 * (i % 2 + 1)}M" for i in range(60)]
    out = export_predictions(tmp_path / "run", "test", ids, y, proba)
    df = load_predictions(tmp_path / "run" / "predictions_test.csv")
    assert list(df["scan_id"]) == ids and (df["label"].to_numpy() == y).all()
    assert np.allclose(df[["p_good", "p_unsure", "p_poor"]].to_numpy(), proba)
    assert out == point_metrics(y, proba)
