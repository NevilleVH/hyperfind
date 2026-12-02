"""
Random Forest model wrapper for HYPERFIND (Model A).

Wraps sklearn's RandomForestClassifier with:
  - standard fit/predict interface
  - feature importance retrieval
  - save / load via joblib
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

from hyperfind.data.swoop_dataset import N_CLASSES, INT_TO_STR


class HyperfindRF:
    """
    Three-class Random Forest QC classifier.

    Parameters
    ----------
    n_estimators : int
        Number of trees.
    max_depth : int | None
        Maximum tree depth (None = fully grown).
    class_weight : str | dict | None
        'balanced' recommended for the skewed label distribution.
    random_state : int
        Seed for reproducibility.
    """

    def __init__(
        self,
        n_estimators: int = 500,
        max_depth: Optional[int] = None,
        min_samples_leaf: int = 2,
        class_weight: str | dict | None = "balanced",
        random_state: int = 42,
        n_jobs: int = -1,
    ):
        self.clf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            class_weight=class_weight,
            random_state=random_state,
            n_jobs=n_jobs,
            oob_score=True,
        )
        self.scaler = StandardScaler()
        self.feature_names: list[str] = []
        self._fitted = False

    # ── fit / predict ──────────────────────────────────────────────────────────

    def fit(self, X: np.ndarray, y: np.ndarray, feature_names: Optional[list[str]] = None):
        """
        Fit the RF on feature matrix X (n_samples × n_features) and labels y.
        StandardScaler is applied (RF doesn't need it, but useful for feature
        analysis and future model comparisons on the same features).
        """
        self.scaler.fit(X)
        X_scaled = self.scaler.transform(X)
        self.clf.fit(X_scaled, y)
        self.feature_names = feature_names or [f"f{i}" for i in range(X.shape[1])]
        self._fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        return self.clf.predict(self.scaler.transform(X))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return (n_samples, 3) probability array."""
        self._check_fitted()
        return self.clf.predict_proba(self.scaler.transform(X))

    # ── diagnostics ───────────────────────────────────────────────────────────

    @property
    def oob_score(self) -> float:
        self._check_fitted()
        return self.clf.oob_score_

    def feature_importances(self) -> dict[str, float]:
        """Return mean-decrease-impurity importances as a name → value dict."""
        self._check_fitted()
        return dict(zip(self.feature_names, self.clf.feature_importances_))

    def sorted_importances(self) -> list[tuple[str, float]]:
        return sorted(
            self.feature_importances().items(), key=lambda kv: kv[1], reverse=True
        )

    # ── persistence ───────────────────────────────────────────────────────────

    def save(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"clf": self.clf, "scaler": self.scaler,
                     "feature_names": self.feature_names}, path)

    @classmethod
    def load(cls, path: str | Path) -> "HyperfindRF":
        data = joblib.load(path)
        obj = cls.__new__(cls)
        obj.clf = data["clf"]
        obj.scaler = data["scaler"]
        obj.feature_names = data["feature_names"]
        obj._fitted = True
        return obj

    # ── private ───────────────────────────────────────────────────────────────

    def _check_fitted(self):
        if not self._fitted:
            raise RuntimeError("Model is not fitted. Call .fit() first.")
