"""
Composable loss function for ordinal three-class QC classification.

Three components, each independently togglable via config:

  EMD   — Earth Mover's Distance loss.  Penalises misclassifications in
           proportion to their ordinal distance (Good↔Poor penalised more
           than Good↔Borderline).  Computed as the L1 distance between
           predicted and target CDFs over the ordered class axis.

  Focal — Focal loss (Lin et al., 2017).  Down-weights easy examples
           (high-confidence correct predictions) so training focuses on
           hard ones.  Partially addresses class imbalance via training
           dynamics.

  Class weights — Static inverse-frequency scaling.  Each sample's loss
           is multiplied by the weight of its true class, explicitly
           rebalancing gradient contributions across classes.  Primarily
           useful when the Borderline class is underrepresented even after
           synthetic augmentation.

Any subset of the three can be used:

    loss_fn = HyperfindLoss(
        use_emd=True,
        use_focal=True,
        class_weights=weights,   # None to disable
        focal_gamma=2.0,
        emd_weight=1.0,
        focal_weight=1.0,
    )
    loss = loss_fn(logits, labels)

Config-driven construction via HyperfindLoss.from_config(cfg, class_weights).

References
----------
Lin et al. (2017) "Focal Loss for Dense Object Detection." ICCV.
González López et al. — combined Focal + EMD for MRI quality grading.
Hou et al. (2016) "Squared Earth Mover's Distance-based Loss for
  Training Deep Neural Networks on Ordered Classes." arXiv:1611.05916.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


# ── Individual loss components ────────────────────────────────────────────────

def emd_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int = 3,
) -> torch.Tensor:
    """
    Earth Mover's Distance loss for ordered classes.

    Computes the L1 distance between the predicted CDF and the target CDF
    for each sample, then averages over the batch.

    For three ordered classes [Good=0, Borderline=1, Poor=2] the CDF has
    two thresholds (between 0-1 and between 1-2):

        target CDF for class k:  [k>0, k>1]  (i.e. [0,0], [1,0], [1,1])
        predicted CDF:           [p0, p0+p1]

        EMD = mean(|pred_CDF - target_CDF|)

    Parameters
    ----------
    logits  : (B, C) unnormalised scores
    targets : (B,)  integer class labels in [0, C-1]
    num_classes : C (must match logits.shape[1])

    Returns
    -------
    Scalar mean EMD loss.
    """
    probs = F.softmax(logits, dim=1)                        # (B, C)
    B     = probs.shape[0]

    # Build cumulative sum of predicted probabilities: (B, C-1) thresholds
    pred_cdf = torch.cumsum(probs, dim=1)[:, :-1]           # (B, C-1)

    # Build target CDF: for class k, CDF[i] = P(class <= i) = 1 if k <= i else 0
    # i.e. for the threshold between class i and i+1, target is 1 iff k <= i
    target_cdf = torch.zeros(B, num_classes - 1, device=logits.device)
    for threshold in range(num_classes - 1):
        target_cdf[:, threshold] = (targets <= threshold).float()

    return (pred_cdf - target_cdf).abs().mean()


def focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    gamma: float = 2.0,
    class_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Focal loss: FL = -(1 - p_t)^gamma * log(p_t)

    Parameters
    ----------
    logits        : (B, C) unnormalised scores
    targets       : (B,)  integer class labels
    gamma         : focusing parameter (0 = standard cross-entropy)
    class_weights : (C,) optional per-class weights (applied inside log-softmax)

    Returns
    -------
    Scalar mean Focal loss.
    """
    # log-softmax for numerical stability
    log_probs = F.log_softmax(logits, dim=1)                # (B, C)
    probs     = log_probs.exp()                             # (B, C)

    # Gather the log-prob and prob of the true class for each sample
    # targets unsqueeze: (B,) → (B, 1)
    log_pt = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)  # (B,)
    pt     = probs.gather(1, targets.unsqueeze(1)).squeeze(1)       # (B,)

    focal_factor = (1.0 - pt) ** gamma
    loss_per_sample = -focal_factor * log_pt                        # (B,)

    if class_weights is not None:
        w = class_weights[targets]                                  # (B,)
        loss_per_sample = loss_per_sample * w

    return loss_per_sample.mean()


# ── Composable wrapper ────────────────────────────────────────────────────────

class HyperfindLoss(nn.Module):
    """
    Composable loss for HYPERFIND QC classification.

    Parameters
    ----------
    use_emd : bool
        Include Earth Mover's Distance component.
    use_focal : bool
        Include Focal loss component.
    class_weights : Tensor | None
        Per-class weights (C,) for explicit imbalance correction.
        Applied to whichever component(s) are active.
        Pass None to disable.
    num_classes : int
        Number of ordered classes (default 3).
    focal_gamma : float
        Focal loss gamma parameter (default 2.0).
    emd_weight : float
        Scalar multiplier for the EMD term in the combined loss.
    focal_weight : float
        Scalar multiplier for the Focal term in the combined loss.

    At least one of use_emd or use_focal must be True.

    Examples
    --------
    # All three components (recommended default):
    loss_fn = HyperfindLoss(use_emd=True, use_focal=True,
                            class_weights=weights)

    # EMD only (no imbalance correction):
    loss_fn = HyperfindLoss(use_emd=True, use_focal=False,
                            class_weights=None)

    # Focal + class weights only (no ordinal penalty):
    loss_fn = HyperfindLoss(use_emd=False, use_focal=True,
                            class_weights=weights)
    """

    def __init__(
        self,
        use_emd: bool = True,
        use_focal: bool = True,
        class_weights: Optional[torch.Tensor] = None,
        num_classes: int = 3,
        focal_gamma: float = 2.0,
        emd_weight: float = 1.0,
        focal_weight: float = 1.0,
    ):
        super().__init__()
        if not use_emd and not use_focal:
            raise ValueError("At least one of use_emd or use_focal must be True.")

        self.use_emd       = use_emd
        self.use_focal     = use_focal
        self.num_classes   = num_classes
        self.focal_gamma   = focal_gamma
        self.emd_weight    = emd_weight
        self.focal_weight  = focal_weight

        if class_weights is not None:
            self.register_buffer("class_weights", class_weights.float())
        else:
            self.class_weights = None

        components = []
        if use_focal:
            components.append(
                f"Focal(γ={focal_gamma}, w={focal_weight}"
                + (", class_weights" if class_weights is not None else "") + ")"
            )
        if use_emd:
            components.append(f"EMD(w={emd_weight})")
        logger.info("Loss function: %s", " + ".join(components))

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        logits  : (B, num_classes) unnormalised scores
        targets : (B,) integer labels in [0, num_classes-1]

        Returns
        -------
        Scalar combined loss.
        """
        loss = torch.tensor(0.0, device=logits.device)

        if self.use_focal:
            fl = focal_loss(
                logits, targets,
                gamma=self.focal_gamma,
                class_weights=self.class_weights,
            )
            loss = loss + self.focal_weight * fl

        if self.use_emd:
            el = emd_loss(logits, targets, num_classes=self.num_classes)
            loss = loss + self.emd_weight * el

        return loss

    @classmethod
    def from_config(
        cls,
        cfg: dict,
        class_weights: Optional[torch.Tensor] = None,
    ) -> "HyperfindLoss":
        """
        Construct from a config dict (the 'loss' section of a YAML config).

        Expected keys (all optional — defaults shown):
            use_emd:      true
            use_focal:    true
            focal_gamma:  2.0
            emd_weight:   1.0
            focal_weight: 1.0

        Class weights are passed separately (computed from the training set
        after synthetic data is added).
        """
        loss_cfg = cfg.get("loss", {})
        return cls(
            use_emd=loss_cfg.get("use_emd", True),
            use_focal=loss_cfg.get("use_focal", True),
            class_weights=class_weights,
            num_classes=cfg.get("num_classes", 3),
            focal_gamma=loss_cfg.get("focal_gamma", 2.0),
            emd_weight=loss_cfg.get("emd_weight", 1.0),
            focal_weight=loss_cfg.get("focal_weight", 1.0),
        )
