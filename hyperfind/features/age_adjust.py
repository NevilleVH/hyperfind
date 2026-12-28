"""
Age adjustment of IQMs (Model A, ``model.age_adjust: true``).

IQMs drift with a child's age (head size, how much of the field of view the head fills, how still the child lies),
and younger children are more often rated Poor.  A forest on raw IQMs can therefore score every young scan higher:
in a 5-fold run its Good scans' P(Poor) correlated -0.58 with age and 47% of Good 3-month scans were flagged against
0% at 36 months, so its pooled AUC overstated how well it separates good from bad scans of the same age.

``AgeReference`` removes that.  Fitted on the *training* scans only, it stores for every timepoint (``3M``, ``12M``,
``T1``, ...) and plane the median of each IQM over the training scans rated Good, and subtracts it, so a feature
reads "how far from a typical Good scan of this age".  A timepoint with fewer than ``min_good`` Good scans, or one
the training set never saw, uses the median of its dataset (Khula months or SPACE visits); with none, all Good scans.
Only Good scans set the reference, so the real shift of Poor scans from Good ones is kept.
"""

from __future__ import annotations

import numpy as np

from hyperfind.evaluation.strata import age_months, timepoint


def _dataset(scan_name: str) -> str:
    return "space" if np.isnan(age_months(scan_name)) else "khula"


class AgeReference:
    def __init__(self, min_good: int = 20):
        self.min_good = min_good

    def fit(self, f) -> "AgeReference":
        """``f`` is the training ``PlaneFeatures``; its ``y`` is the overall grade (0 = Good)."""
        names = np.asarray(f.names)
        tp = np.array([timepoint(n) for n in names])
        ds = np.array([_dataset(n) for n in names])
        good = f.y == 0
        if not good.any():
            raise ValueError("no Good training scans to build the age reference from")

        def median(mask):
            """(planes, features) median of the valid planes of ``mask`` scans, NaN where a plane has none."""
            out = np.full(f.F.shape[1:], np.nan, np.float32)
            for p in range(f.F.shape[1]):
                rows = mask & f.valid[:, p]
                if rows.any():
                    out[p] = np.median(f.F[rows, p], axis=0)
            return out

        self.overall = median(good)
        self.by_dataset = {d: median(good & (ds == d)) for d in np.unique(ds)}
        self.by_timepoint = {t: median(good & (tp == t)) for t in np.unique(tp) if (good & (tp == t)).sum() >= self.min_good}
        return self

    def reference(self, scan_name: str) -> np.ndarray:
        ref = self.by_timepoint.get(timepoint(scan_name))
        if ref is None:
            ref = self.by_dataset.get(_dataset(scan_name), self.overall)
        # a plane with no Good reference at this level falls back to the next one
        fallback = self.by_dataset.get(_dataset(scan_name), self.overall)
        ref = np.where(np.isnan(ref), fallback, ref)
        return np.where(np.isnan(ref), self.overall, ref)

    def apply(self, f):
        """A copy of ``f`` with the reference subtracted from every usable plane (unusable planes stay zero)."""
        F = f.F.copy()
        for i, name in enumerate(f.names):
            ref = np.nan_to_num(self.reference(name))
            F[i] = np.where(f.valid[i][:, None], F[i] - ref, 0.0)
        return type(f)(F, f.valid, f.planes, f.y, f.names)
