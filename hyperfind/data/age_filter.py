"""
Age filter: keep only the scans inside ``data.age_range_months`` (the protocol covers 3 to 36 months).

It is applied to the views *after* the participant split (``hyperfind.data.splits.make_splits``), never before.
The split is stratified on each participant's most common grade and drawn from the list of participants, so dropping
scans first would give a different split and could move children between train, validation, test and folds.  Applied
afterwards, every remaining scan stays where it was.  ``python -m hyperfind.data.check_age_filter`` checks that on
the real data.

Ages come from the scan name (``hyperfind.evaluation.strata.age_months``): Khula ``<n>M`` is an age, SPACE ``T1`` to
``T5`` are nominal visit ages.  A scan whose age is not known is an error, so that none is kept or dropped by accident.
"""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np

from hyperfind.evaluation.strata import age_months


def check_age_range(age_range) -> Optional[tuple[float, float]]:
    """``(low, high)`` in months, or None for no filter; anything else is an error."""
    if age_range is None:
        return None
    try:
        lo, hi = (float(v) for v in age_range)
    except (TypeError, ValueError):
        raise ValueError(f"data.age_range_months must be [low, high], got {age_range!r}") from None
    if not 0.0 <= lo <= hi:
        raise ValueError(f"data.age_range_months needs 0 <= low <= high, got [{lo}, {hi}]")
    return lo, hi


def in_age_range(scan_names: Iterable[str], age_range) -> np.ndarray:
    """True for every scan whose age is inside ``age_range`` (both ends included; None keeps every scan)."""
    names = [str(n) for n in scan_names]
    bounds = check_age_range(age_range)
    if bounds is None:
        return np.ones(len(names), dtype=bool)
    ages = np.array([age_months(n) for n in names], dtype=float)
    unknown = [n for n, a in zip(names, ages) if np.isnan(a)]
    if unknown:
        raise ValueError(f"data.age_range_months is set but {len(unknown)} scan(s) have no known age, e.g. {unknown[:3]}")
    return (ages >= bounds[0]) & (ages <= bounds[1])
