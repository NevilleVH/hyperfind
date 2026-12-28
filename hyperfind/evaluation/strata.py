"""
Age groups from scan names, and metrics computed within them.

A scan name is ``{study}_{participant}_{timepoint}``.  Khula timepoints are ages in months (``3M``, ``12M``,
...), grouped as 3M / 6M / 12M / 18-24M / 36M+; SPACE timepoints are visits (``T1``, ``T2``, ...) and each is its
own group.  Younger children are more often rated Poor, so a model that scores younger scans higher looks better
on pooled data than it is at telling good scans from bad ones of the same age.  ``within_group_auc`` removes that:
it compares Poor with the rest only inside a group and averages the groups' AUCs, weighted by the number of
Poor x rest pairs each contributes.
"""

from __future__ import annotations

import re

import numpy as np
from sklearn.metrics import roc_auc_score

from hyperfind.evaluation.metrics import _draw, _members

KHULA_GROUPS = ("Khula 3M", "Khula 6M", "Khula 12M", "Khula 18-24M", "Khula 36M+")


def timepoint(scan_id: str) -> str:
    return str(scan_id).rsplit("_", 1)[-1]


def age_months(scan_id: str) -> float:
    """Age in months for a Khula scan (``..._12M``), NaN for anything else (SPACE visits)."""
    m = re.fullmatch(r"(\d+)M", timepoint(scan_id))
    return float(m.group(1)) if m else float("nan")


def age_group(scan_id: str) -> str:
    months = age_months(scan_id)
    if np.isnan(months):
        return f"SPACE {timepoint(scan_id)}"
    return KHULA_GROUPS[0 if months <= 3 else 1 if months <= 6 else 2 if months <= 12 else 3 if months <= 24 else 4]


def group_order(groups) -> list:
    rank = {g: i for i, g in enumerate(KHULA_GROUPS)}
    return sorted(set(groups), key=lambda g: (rank.get(g, len(rank)), g))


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
