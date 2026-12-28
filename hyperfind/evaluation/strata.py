"""
Age groups from scan names, and metrics computed within them.

A scan name is ``{study}_{participant}_{timepoint}``.  Khula timepoints are ages in months (``3M``, ``12M``, ...);
SPACE timepoints are visits (``T1`` ... ``T5``), which ``SPACE_VISIT_MONTHS`` maps to ages.  Ages are grouped as
3M / 6M / 12M / 18-24M / 36M+ (``age_group``), and ``stratum`` adds the dataset (``Khula 3M``, ``SPACE 3M``) so the
two datasets can be compared at the same age.  Younger children are more often rated Poor, so a model that scores
younger scans higher looks better on pooled data than it is at telling good scans from bad ones of the same age.
``within_group_auc`` removes that: it compares Poor with the rest only inside a group and averages the groups' AUCs,
weighted by the number of Poor x rest pairs each contributes.
"""

from __future__ import annotations

import re

import numpy as np
from sklearn.metrics import roc_auc_score

from hyperfind.evaluation.metrics import _draw, _members

# Nominal age (months) of SPACE visits T1..T5.  Checked against the ``age`` column (days) of the SPACE label file:
# median age at T1..T5 is 90, 192, 345, 513 and 720 days (about 3, 6, 11, 17 and 24 months; ranges 69-151, 130-296,
# 282-505, 471-668 and 702-793 days).  Khula scans carry only their nominal timepoint, so SPACE uses the nominal age too.
SPACE_VISIT_MONTHS = {"T1": 3, "T2": 6, "T3": 12, "T4": 18, "T5": 24}
AGE_GROUPS = ("3M", "6M", "12M", "18-24M", "36M+")


def timepoint(scan_id: str) -> str:
    return str(scan_id).rsplit("_", 1)[-1]


def dataset(scan_id: str) -> str:
    """``Khula`` (timepoint ``<n>M``) or ``SPACE`` (any other timepoint)."""
    return "Khula" if re.fullmatch(r"\d+M", timepoint(scan_id)) else "SPACE"


def age_months(scan_id: str) -> float:
    """Age in months: from the timepoint for Khula, from ``SPACE_VISIT_MONTHS`` for SPACE; NaN for an unknown visit."""
    tp = timepoint(scan_id)
    m = re.fullmatch(r"(\d+)M", tp)
    return float(m.group(1)) if m else float(SPACE_VISIT_MONTHS.get(tp, np.nan))


def age_group(scan_id: str) -> str:
    months = age_months(scan_id)
    if np.isnan(months):
        return f"unknown age ({timepoint(scan_id)})"
    return AGE_GROUPS[0 if months <= 3 else 1 if months <= 6 else 2 if months <= 12 else 3 if months <= 24 else 4]


def stratum(scan_id: str) -> str:
    """Dataset and age group, e.g. ``Khula 3M`` or ``SPACE 18-24M``."""
    return f"{dataset(scan_id)} {age_group(scan_id)}"


def group_order(groups) -> list:
    """Khula before SPACE, youngest first; anything unrecognised last."""
    def key(g):
        ds, _, age = g.partition(" ")
        if age in AGE_GROUPS:
            return (0 if ds == "Khula" else 1, AGE_GROUPS.index(age), g)
        return (2, AGE_GROUPS.index(g) if g in AGE_GROUPS else len(AGE_GROUPS), g)
    return sorted(set(groups), key=key)


def within_group_auc(is_pos: np.ndarray, score: np.ndarray, groups: np.ndarray) -> float:
    """Mean over groups of the positive-vs-rest AUC, weighted by each group's number of positive x rest pairs."""
    num = den = 0.0
    for g in np.unique(groups):
        m = groups == g
        pos = int(is_pos[m].sum())
        neg = int(m.sum()) - pos
        if pos == 0 or neg == 0:
            continue
        w = pos * neg
        num += w * roc_auc_score(is_pos[m], score[m])
        den += w
    return num / den if den else float("nan")


def bootstrap_within_group_auc(is_pos, score, groups, participants, n_boot=1000, seed=0) -> tuple:
    """(estimate, low, high): ``within_group_auc`` with a 95% interval from resampling participants."""
    est = within_group_auc(is_pos, score, groups)
    members = _members(participants, len(score))
    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(n_boot):
        i = _draw(members, rng)
        reps.append(within_group_auc(is_pos[i], score[i], groups[i]))
    lo, hi = np.nanpercentile(reps, [2.5, 97.5])
    return float(est), float(lo), float(hi)
