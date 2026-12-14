"""
Three-class evaluation metrics for HYPERFIND, with participant-level confidence intervals.

The three ordered grades are Good (0), Unsure/Borderline (1) and Poor (2).  A model's output is a
probability for each grade; the predicted grade is the most probable one.

Definitions (all on the 3 x 3 confusion matrix, rows = rated grade, columns = predicted grade)
  sensitivity / specificity   one-versus-rest for each grade: that grade is positive, the other two negative.
  macro_sensitivity           unweighted mean over the grades that occur (= balanced accuracy).
  macro_specificity           likewise.
  auc_<grade>                 ROC AUC of the grade's predicted probability, one-versus-rest.
  macro_auc                   unweighted mean of the per-grade AUCs.
  quadratic_kappa             quadratic-weighted Cohen's kappa; errors are penalised by their distance.
  adjacent_error_share        fraction of errors between neighbouring grades (Good-Unsure, Unsure-Poor).
  good_poor_error_share       fraction of errors between Good and Poor.
  poor_predicted_good_rate    fraction of Poor scans predicted Good (the error that lets unusable data in).

The two binary comparisons "Good versus Unsure-or-Poor" and "Good-or-Unsure versus Poor" are not computed
separately: they are the one-versus-rest Good and Poor results.  Good versus not-Good has the same AUC
(score 1 - P(Good) = P(Unsure) + P(Poor)), and its sensitivity and specificity are the Good grade's
specificity and sensitivity swapped.  Poor versus not-Poor is the Poor grade's own result.

A grade absent from the data (or only grade present) gives NaN for its own metrics, and the macro averages
skip it.

Uncertainty
  Intervals come from resampling participants (the unit that is split between train, validation and test),
  so repeat visits of one child stay together.  Percentile intervals; replicates in which a metric is
  undefined are left out of that metric's interval and counted in ``n_valid``.
  Model comparisons use the same resampled participants for both models (paired bootstrap), plus an exact
  McNemar test on whether each scan was classified correctly.
"""

from __future__ import annotations

import warnings
from typing import Callable, Mapping, Optional, Sequence

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import cohen_kappa_score, roc_auc_score

from hyperfind.data.swoop_dataset import INT_TO_STR, N_CLASSES

CLASS_NAMES: tuple[str, ...] = tuple(INT_TO_STR[i] for i in range(N_CLASSES))
CLASS_KEYS: tuple[str, ...] = ("good", "unsure", "poor")        # metric-name suffixes
_PROBA_TOL = 1e-3


# ── validation ────────────────────────────────────────────────────────────────

def _check(y: np.ndarray, proba: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y)
    proba = np.asarray(proba, dtype=float)
    if proba.ndim != 2 or proba.shape[1] != N_CLASSES:
        raise ValueError(f"proba must have shape (n, {N_CLASSES}), got {proba.shape}")
    if y.shape != (proba.shape[0],):
        raise ValueError(f"y has shape {y.shape} but proba has {proba.shape[0]} rows")
    if not np.isin(y, range(N_CLASSES)).all():
        raise ValueError(f"labels must be integers in 0..{N_CLASSES - 1}")
    if not np.isfinite(proba).all() or (proba < -_PROBA_TOL).any() or not np.allclose(proba.sum(1), 1.0, atol=_PROBA_TOL):
        raise ValueError("each row of proba must be non-negative and sum to 1")
    return y.astype(int), proba


# ── point metrics ─────────────────────────────────────────────────────────────

def confusion_matrix(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """(3, 3) counts, rows = rated grade, columns = predicted grade."""
    y, pred = np.asarray(y, int), np.asarray(pred, int)
    return np.bincount(y * N_CLASSES + pred, minlength=N_CLASSES ** 2).reshape(N_CLASSES, N_CLASSES)


def sensitivity_specificity(cm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One-versus-rest sensitivity and specificity of each grade (NaN where undefined)."""
    cm = np.asarray(cm, float)
    tp = np.diag(cm)
    fn = cm.sum(1) - tp
    fp = cm.sum(0) - tp
    tn = cm.sum() - tp - fn - fp
    with np.errstate(divide="ignore", invalid="ignore"):
        sens = np.where(tp + fn > 0, tp / (tp + fn), np.nan)
        spec = np.where(tn + fp > 0, tn / (tn + fp), np.nan)
    return sens, spec


def _auc(y_pos: np.ndarray, score: np.ndarray) -> float:
    if y_pos.min() == y_pos.max():
        return float("nan")
    return float(roc_auc_score(y_pos, score))


def _nanmean(a) -> float:
    a = np.asarray(a, float)
    return float(np.nanmean(a)) if np.isfinite(a).any() else float("nan")


def point_metrics(y: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    """Every scalar metric for one set of scans (see the module docstring)."""
    y, proba = _check(y, proba)
    pred = proba.argmax(1)
    cm = confusion_matrix(y, pred)
    sens, spec = sensitivity_specificity(cm)
    auc = np.array([_auc((y == k).astype(int), proba[:, k]) for k in range(N_CLASSES)])

    out: dict[str, float] = {"accuracy": float((pred == y).mean())}
    for k, key in enumerate(CLASS_KEYS):
        out[f"sensitivity_{key}"] = float(sens[k])
        out[f"specificity_{key}"] = float(spec[k])
        out[f"auc_{key}"] = float(auc[k])
    out["macro_sensitivity"] = _nanmean(sens)
    out["macro_specificity"] = _nanmean(spec)
    out["macro_auc"] = _nanmean(auc)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kappa = cohen_kappa_score(y, pred, weights="quadratic", labels=list(range(N_CLASSES)))
    out["quadratic_kappa"] = float(kappa)
    out.update(error_breakdown(cm))
    return out


def error_breakdown(cm: np.ndarray) -> dict[str, float]:
    """Where the errors fall on the ordered scale (NaN shares if there are no errors)."""
    cm = np.asarray(cm, float)
    errors = cm.sum() - np.trace(cm)
    good_poor = cm[0, 2] + cm[2, 0]
    adjacent = cm[0, 1] + cm[1, 0] + cm[1, 2] + cm[2, 1]
    poor_row = cm[2].sum()
    return {
        "adjacent_error_share": float(adjacent / errors) if errors else float("nan"),
        "good_poor_error_share": float(good_poor / errors) if errors else float("nan"),
        "poor_predicted_good_rate": float(cm[2, 0] / poor_row) if poor_row else float("nan"),
    }


# ── overall grade from per-plane probabilities ───────────────────────────────

def worst_of_proba(plane_proba: np.ndarray, valid: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Probability of each overall grade when the overall grade is the worst grade over the planes.

    ``plane_proba`` is (n, planes, 3).  Treating the planes as independent given the scan,
    P(overall <= g) is the product over usable planes of P(plane <= g), so
    P(Good) = prod P(plane Good), P(Unsure) = prod P(plane <= Unsure) - P(Good), P(Poor) = 1 - prod P(plane <= Unsure).
    The independence assumption is an approximation; planes of one scan are probably correlated.
    ``valid`` (n, planes) marks usable planes; a scan with none has no overall probability and raises.
    """
    p = np.asarray(plane_proba, float)
    if p.ndim != 3 or p.shape[2] != N_CLASSES:
        raise ValueError(f"plane_proba must have shape (n, planes, {N_CLASSES}), got {p.shape}")
    ok = np.ones(p.shape[:2], bool) if valid is None else np.asarray(valid, bool)
    if ok.shape != p.shape[:2]:
        raise ValueError(f"valid has shape {ok.shape}, expected {p.shape[:2]}")
    if not ok.any(axis=1).all():
        raise ValueError("every scan needs at least one usable plane")
    cdf = np.cumsum(p, axis=2)[:, :, :2]                                  # P(plane <= Good), P(plane <= Unsure)
    cdf = np.where(ok[:, :, None], cdf, 1.0)                              # unusable planes drop out of the product
    both = cdf.prod(axis=1)                                               # (n, 2)
    return np.stack([both[:, 0], both[:, 1] - both[:, 0], 1.0 - both[:, 1]], axis=1).clip(0.0, 1.0)


# ── confidence intervals (participant-level bootstrap) ───────────────────────

def _members(groups: Optional[Sequence], n: int) -> list[np.ndarray]:
    """Row indices of each participant (every scan is its own participant if ``groups`` is None)."""
    if groups is None:
        return [np.array([i]) for i in range(n)]
    g = np.asarray(groups)
    if g.shape != (n,):
        raise ValueError(f"groups has shape {g.shape}, expected ({n},)")
    _, inverse = np.unique(g, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    return np.split(order, np.cumsum(np.bincount(inverse))[:-1])


def _draw(members: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    picked = rng.integers(0, len(members), size=len(members))
    return np.concatenate([members[i] for i in picked])


def cluster_bootstrap(
    y: np.ndarray,
    proba: np.ndarray,
    groups: Optional[Sequence] = None,
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
    metrics_fn: Callable[[np.ndarray, np.ndarray], Mapping[str, float]] = point_metrics,
) -> dict[str, dict[str, float]]:
    """Point estimate and percentile interval of every metric, resampling participants."""
    y, proba = _check(y, proba)
    members = _members(groups, len(y))
    point = metrics_fn(y, proba)
    rng = np.random.default_rng(seed)
    reps = {k: [] for k in point}
    for _ in range(n_boot):
        idx = _draw(members, rng)
        for k, v in metrics_fn(y[idx], proba[idx]).items():
            reps[k].append(v)
    out = {}
    for k, est in point.items():
        r = np.asarray(reps[k], float)
        r = r[np.isfinite(r)]
        lo, hi = (np.percentile(r, [100 * alpha / 2, 100 * (1 - alpha / 2)]) if r.size else (np.nan, np.nan))
        out[k] = {"estimate": float(est), "ci_low": float(lo), "ci_high": float(hi), "n_valid": int(r.size)}
    return out


# ── model comparison ──────────────────────────────────────────────────────────

def mcnemar_exact(y: np.ndarray, proba_a: np.ndarray, proba_b: np.ndarray) -> dict[str, float]:
    """Exact McNemar test on whether each scan is classified correctly by model A and by model B."""
    y, proba_a = _check(y, proba_a)
    _, proba_b = _check(y, proba_b)
    ok_a, ok_b = proba_a.argmax(1) == y, proba_b.argmax(1) == y
    a_only, b_only = int((ok_a & ~ok_b).sum()), int((~ok_a & ok_b).sum())
    n = a_only + b_only
    p = 1.0 if n == 0 else float(binomtest(min(a_only, b_only), n, 0.5).pvalue)
    return {"a_correct_only": a_only, "b_correct_only": b_only, "p_value": p}


def paired_bootstrap(
    y: np.ndarray,
    proba_a: np.ndarray,
    proba_b: np.ndarray,
    groups: Optional[Sequence] = None,
    metrics: Sequence[str] = ("macro_auc", "quadratic_kappa"),
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, dict[str, float]]:
    """
    Difference (A - B) in each metric, with a percentile interval and an approximate two-sided p-value
    (twice the smaller tail of the bootstrap differences), resampling the same participants for both models.
    """
    y, proba_a = _check(y, proba_a)
    _, proba_b = _check(y, proba_b)
    members = _members(groups, len(y))
    rng = np.random.default_rng(seed)
    diff0 = {m: point_metrics(y, proba_a)[m] - point_metrics(y, proba_b)[m] for m in metrics}
    reps = {m: [] for m in metrics}
    for _ in range(n_boot):
        idx = _draw(members, rng)
        a, b = point_metrics(y[idx], proba_a[idx]), point_metrics(y[idx], proba_b[idx])
        for m in metrics:
            reps[m].append(a[m] - b[m])
    out = {}
    for m in metrics:
        r = np.asarray(reps[m], float)
        r = r[np.isfinite(r)]
        if r.size:
            lo, hi = np.percentile(r, [100 * alpha / 2, 100 * (1 - alpha / 2)])
            p = min(1.0, 2.0 * min((np.sum(r <= 0) + 1) / (r.size + 1), (np.sum(r >= 0) + 1) / (r.size + 1)))
        else:
            lo = hi = p = float("nan")
        out[m] = {"difference": float(diff0[m]), "ci_low": float(lo), "ci_high": float(hi),
                  "p_value": float(p), "n_valid": int(r.size)}
    return out


def holm(p_values: Mapping[str, float]) -> dict[str, float]:
    """Holm-adjusted p-values (step-down), keyed like the input."""
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m, running, adj = len(items), 0.0, {}
    for rank, (key, p) in enumerate(items):
        running = max(running, min(1.0, (m - rank) * p))
        adj[key] = running
    return {k: adj[k] for k in p_values}


# ── one-call evaluation ───────────────────────────────────────────────────────

def evaluate_predictions(
    y: np.ndarray,
    proba: np.ndarray,
    groups: Optional[Sequence] = None,
    strata: Optional[Sequence] = None,
    n_boot: int = 1000,
    seed: int = 0,
    min_per_class: int = 10,
) -> dict:
    """
    Metrics with participant-level intervals, and the same per stratum (for example age group).

    A stratum with fewer than ``min_per_class`` scans of any grade is reported descriptively: point
    estimates only, ``adequate`` False, no interval.
    """
    y, proba = _check(y, proba)
    counts = np.bincount(y, minlength=N_CLASSES)
    result = {
        "n": int(len(y)),
        "n_participants": int(len(_members(groups, len(y)))),
        "class_counts": {name: int(c) for name, c in zip(CLASS_NAMES, counts)},
        "confusion_matrix": confusion_matrix(y, proba.argmax(1)).tolist(),
        "metrics": cluster_bootstrap(y, proba, groups, n_boot, seed),
    }
    if strata is not None:
        s = np.asarray(strata)
        if s.shape != (len(y),):
            raise ValueError(f"strata has shape {s.shape}, expected ({len(y)},)")
        g = None if groups is None else np.asarray(groups)
        result["strata"] = {}
        for value in sorted(set(s.tolist()), key=str):
            m = s == value
            c = np.bincount(y[m], minlength=N_CLASSES)
            adequate = bool((c >= min_per_class).all())
            entry = {"n": int(m.sum()), "class_counts": {n: int(x) for n, x in zip(CLASS_NAMES, c)},
                     "adequate": adequate}
            if adequate:
                entry["metrics"] = cluster_bootstrap(y[m], proba[m], None if g is None else g[m], n_boot, seed)
            else:
                entry["metrics"] = {k: {"estimate": v} for k, v in point_metrics(y[m], proba[m]).items()}
            result["strata"][str(value)] = entry
    return result
