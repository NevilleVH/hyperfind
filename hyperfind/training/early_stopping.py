"""
Early stopping on a validation score, shared by the 2D CNN and the 3D ResNet.

After every epoch the trainer gives the stopper one score.  If it beats the best so far by more than
``min_delta`` the epoch is the new best (the trainer saves a checkpoint) and the counter of epochs without
improvement is reset; otherwise the counter goes up, and training stops once it reaches ``patience``.  The
best checkpoint, not the last epoch, is used for the final predictions.

The defaults (``balanced_accuracy``, ``min_delta`` 0) are the original rule.  Balanced accuracy at the
arg-max is a noisy score on a small validation set, so ``macro_auc`` (mean one-vs-rest AUC over the three
grades) and a small ``min_delta`` are available.
"""

from __future__ import annotations

import math
from typing import Mapping

# score name -> direction.  ``balanced_accuracy``, ``quadratic_kappa`` and ``loss`` come from the trainer;
# the others are the protocol metrics of the validation predictions (``evaluation.metrics.point_metrics``).
METRICS = {
    "balanced_accuracy": "max",
    "quadratic_kappa": "max",
    "macro_auc": "max",
    "auc_poor": "max",
    "macro_sensitivity": "max",
    "loss": "min",
}
DEFAULT_METRIC = "balanced_accuracy"


class EarlyStopper:
    def __init__(self, metric: str = DEFAULT_METRIC, patience: int = 10, min_delta: float = 0.0):
        if metric not in METRICS:
            raise ValueError(f"early_stop_metric {metric!r} is not one of {sorted(METRICS)}")
        if patience < 1:
            raise ValueError(f"patience must be at least 1, got {patience}")
        if min_delta < 0:
            raise ValueError(f"min_delta must be >= 0, got {min_delta}")
        self.metric = metric
        self.mode = METRICS[metric]
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.best: float | None = None
        self.best_epoch: int | None = None
        self.epochs_without_improvement = 0
        self.epochs_run = 0

    def score(self, scores: Mapping[str, float]) -> float:
        """This stopper's metric out of the epoch's scores."""
        if self.metric not in scores:
            raise KeyError(f"epoch scores have no {self.metric!r} (have {sorted(scores)})")
        return float(scores[self.metric])

    def update(self, value: float, epoch: int) -> bool:
        """Record one epoch's score; True if it is the new best (save a checkpoint)."""
        self.epochs_run += 1
        if self._improves(value):
            self.best, self.best_epoch = float(value), int(epoch)
            self.epochs_without_improvement = 0
            return True
        self.epochs_without_improvement += 1
        return False

    def _improves(self, value: float) -> bool:
        if self.best is None:
            return True                       # the first epoch always gives a checkpoint, even if undefined
        if math.isnan(value):
            return False                      # an undefined score never counts as better
        if math.isnan(self.best):
            return True                       # the first defined score replaces an undefined one
        if self.mode == "max":
            return value > self.best + self.min_delta
        return value < self.best - self.min_delta

    @property
    def should_stop(self) -> bool:
        return self.epochs_without_improvement >= self.patience

    def summary(self) -> dict:
        """What to record in results.json."""
        return {"metric": self.metric, "patience": self.patience, "min_delta": self.min_delta,
                "best_score": self.best, "best_epoch": self.best_epoch, "epochs_run": self.epochs_run,
                "stopped_early": self.should_stop}


def from_config(training_cfg: Mapping) -> EarlyStopper:
    """Build the stopper from a ``training`` config section."""
    return EarlyStopper(training_cfg.get("early_stop_metric", DEFAULT_METRIC),
                        patience=training_cfg.get("patience", 10),
                        min_delta=training_cfg.get("min_delta", 0.0))
