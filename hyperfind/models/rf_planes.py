"""
Per-plane Random Forest QC classifier (Model A).

The overall QC label (``QC_all_T2``) is the worst of the three per-orientation
labels, and the three orientations are separate acquisitions, so the forest has to
see every plane.  IQMs are extracted from each plane's native volume (``axi``,
``cor``, ``sag``) and combined in one of three ways:

``per_plane``  one forest per plane, trained on that plane's label;
               overall prediction = worst (max) of the plane predictions
``shared``     one forest on all planes (rows = scan x plane, plane one-hot as extra
               features), trained on the plane labels; overall = worst of the planes
``concat``     one forest on the three planes' IQMs concatenated, trained directly on
               the overall label
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np

from hyperfind.data.swoop_dataset import N_CLASSES
from hyperfind.evaluation.metrics import worst_of_proba
from hyperfind.features.iqm import FEATURE_NAMES
from hyperfind.models.random_forest import HyperfindRF

logger = logging.getLogger(__name__)

PLANES = ("axi", "cor", "sag")
MODES = ("per_plane", "shared", "concat")
IGNORE = -1


@dataclass
class PlaneFeatures:
    """
    IQMs of every plane of every scan.

    F       (n, 3, d) float32   IQMs, plane order PLANES (zeros where invalid)
    valid   (n, 3) bool         plane volume usable (not blank / non-finite)
    planes  (n, 3) int          per-plane labels, IGNORE where unknown
    y       (n,) int            overall label
    names   list[str]           scan names
    """
    F: np.ndarray
    valid: np.ndarray
    planes: np.ndarray
    y: np.ndarray
    names: list

    def __len__(self) -> int:
        return len(self.y)

    def complete(self) -> "PlaneFeatures":
        """Only scans with all three planes usable (needed by ``concat``)."""
        return self.select(self.valid.all(axis=1))

    def select(self, mask: np.ndarray) -> "PlaneFeatures":
        names = [n for n, k in zip(self.names, mask) if k]
        return PlaneFeatures(self.F[mask], self.valid[mask], self.planes[mask], self.y[mask], names)


def _onehot(plane_idx: int, n: int) -> np.ndarray:
    oh = np.zeros((n, len(PLANES)), dtype=np.float32)
    oh[:, plane_idx] = 1.0
    return oh


class PlaneRF:
    """Random Forest over the three orientations; see the module docstring."""

    def __init__(self, mode: str = "per_plane", **rf_kwargs):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.mode = mode
        self.rf_kwargs = rf_kwargs
        self.models: dict[str, HyperfindRF] = {}
        self._fitted = False

    # ── fit ──────────────────────────────────────────────────────────────────

    def fit(self, f: PlaneFeatures) -> "PlaneRF":
        d = f.F.shape[2]
        if self.mode == "per_plane":
            for p, plane in enumerate(PLANES):
                m = f.valid[:, p] & (f.planes[:, p] != IGNORE)
                self._check_rows(m, plane, f.planes[:, p])
                self.models[plane] = HyperfindRF(**self.rf_kwargs).fit(
                    f.F[m, p, :], f.planes[m, p], feature_names=FEATURE_NAMES
                )
        elif self.mode == "shared":
            X, y = [], []
            for p, plane in enumerate(PLANES):
                m = f.valid[:, p] & (f.planes[:, p] != IGNORE)
                self._check_rows(m, plane, f.planes[:, p])
                X.append(np.hstack([f.F[m, p, :], _onehot(p, int(m.sum()))]))
                y.append(f.planes[m, p])
            self.models["shared"] = HyperfindRF(**self.rf_kwargs).fit(
                np.vstack(X), np.concatenate(y),
                feature_names=list(FEATURE_NAMES) + [f"plane_{p}" for p in PLANES],
            )
        else:  # concat
            m = f.valid.all(axis=1)
            if not m.any():
                raise ValueError("concat mode needs scans whose three planes are all usable")
            names = [f"{plane}_{n}" for plane in PLANES for n in FEATURE_NAMES]
            self.models["concat"] = HyperfindRF(**self.rf_kwargs).fit(
                f.F[m].reshape(int(m.sum()), len(PLANES) * d), f.y[m], feature_names=names
            )
        self._fitted = True
        return self

    @staticmethod
    def _check_rows(mask: np.ndarray, plane: str, labels: np.ndarray) -> None:
        if not mask.any():
            raise ValueError(
                f"No usable {plane} scans with a {plane} label. Per-orientation labels "
                f"(quality_{plane.upper()}_T2) are needed for this mode."
            )
        if len(np.unique(labels[mask])) < 2:
            logger.warning("Only one %s class in the training data; its forest will be trivial.", plane)

    # ── predict ──────────────────────────────────────────────────────────────

    @property
    def has_plane_outputs(self) -> bool:
        return self.mode != "concat"

    def predict_planes(self, f: PlaneFeatures) -> np.ndarray:
        """(n, 3) per-plane predictions, IGNORE where the plane is unusable."""
        self._check_fitted()
        if not self.has_plane_outputs:
            raise RuntimeError("concat mode has no per-plane outputs")
        out = np.full((len(f), len(PLANES)), IGNORE, dtype=int)
        for p, plane in enumerate(PLANES):
            m = f.valid[:, p]
            if not m.any():
                continue
            if self.mode == "per_plane":
                out[m, p] = self.models[plane].predict(f.F[m, p, :])
            else:
                X = np.hstack([f.F[m, p, :], _onehot(p, int(m.sum()))])
                out[m, p] = self.models["shared"].predict(X)
        return out

    def predict(self, f: PlaneFeatures) -> np.ndarray:
        """Overall prediction: worst plane (per_plane, shared) or direct (concat)."""
        self._check_fitted()
        if self.mode == "concat":
            if not f.valid.all():
                raise ValueError("concat mode needs all three planes of every scan "
                                 "(use PlaneFeatures.complete())")
            return self.models["concat"].predict(f.F.reshape(len(f), -1))
        planes = self.predict_planes(f)
        if (planes == IGNORE).all(axis=1).any():
            raise ValueError("a scan has no usable plane")
        return planes.max(axis=1)

    def _proba(self, key: str, X: np.ndarray) -> np.ndarray:
        """(n, 3) grade probabilities from one forest; a grade absent from its training data gets probability 0."""
        model = self.models[key]
        raw = model.predict_proba(X)
        out = np.zeros((len(X), N_CLASSES))
        out[:, np.asarray(model.clf.classes_, int)] = raw
        return out

    def predict_planes_proba(self, f: PlaneFeatures) -> np.ndarray:
        """(n, 3, 3) per-plane grade probabilities (rows of unusable planes are zeros; use ``f.valid``)."""
        self._check_fitted()
        if not self.has_plane_outputs:
            raise RuntimeError("concat mode has no per-plane outputs")
        out = np.zeros((len(f), len(PLANES), N_CLASSES))
        for p, plane in enumerate(PLANES):
            m = f.valid[:, p]
            if not m.any():
                continue
            if self.mode == "per_plane":
                out[m, p] = self._proba(plane, f.F[m, p, :])
            else:
                out[m, p] = self._proba("shared", np.hstack([f.F[m, p, :], _onehot(p, int(m.sum()))]))
        return out

    def predict_proba(self, f: PlaneFeatures) -> np.ndarray:
        """
        (n, 3) probability of each overall grade (Good, Unsure/Borderline, Poor).

        ``concat`` reads it from its single forest.  ``per_plane`` and ``shared`` combine the planes'
        probabilities as the worst grade of the usable planes, assuming the planes are independent
        (see ``worst_of_proba``).  The predicted grade is the most probable one, which can differ from
        ``predict`` (the worst of the planes' individual predictions) when a plane is uncertain.
        """
        self._check_fitted()
        if self.mode == "concat":
            if not f.valid.all():
                raise ValueError("concat mode needs all three planes of every scan "
                                 "(use PlaneFeatures.complete())")
            return self._proba("concat", f.F.reshape(len(f), -1))
        return worst_of_proba(self.predict_planes_proba(f), f.valid)

    # ── diagnostics ──────────────────────────────────────────────────────────

    def oob_scores(self) -> dict[str, float]:
        self._check_fitted()
        return {k: m.oob_score for k, m in self.models.items()}

    def top_importances(self, n: int = 10) -> dict[str, list[tuple[str, float]]]:
        self._check_fitted()
        return {k: m.sorted_importances()[:n] for k, m in self.models.items()}

    # ── persistence ──────────────────────────────────────────────────────────

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> "PlaneRF":
        return joblib.load(path)

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("Model is not fitted. Call .fit() first.")
