"""
Tests for the composable HyperfindLoss module.
Run with: pytest tests/test_losses.py -v
"""

import pytest
import torch
import torch.nn.functional as F

from hyperfind.training.losses import HyperfindLoss, emd_loss, focal_loss


# ── Helpers ───────────────────────────────────────────────────────────────────

def _logits(probs):
    """Convert a probability vector to logits (log of probs, before softmax)."""
    p = torch.tensor(probs, dtype=torch.float32).unsqueeze(0)
    return torch.log(p + 1e-9)

def _uniform_logits(B=4, C=3):
    return torch.zeros(B, C)

def _weights():
    return torch.tensor([1.0, 2.0, 1.5])


# ── EMD loss ──────────────────────────────────────────────────────────────────

class TestEMDLoss:

    def test_perfect_prediction_zero_loss(self):
        """When predicted class = true class, EMD should be 0."""
        for k in range(3):
            one_hot = [0.0, 0.0, 0.0]
            one_hot[k] = 1.0
            logits  = _logits(one_hot)
            targets = torch.tensor([k])
            loss    = emd_loss(logits, targets)
            assert loss.item() < 1e-4, f"class {k}: expected ~0, got {loss.item()}"

    def test_ordinal_penalty_scales_with_distance(self):
        """
        Predicting Good (0) when truth is Poor (2) should cost more
        than predicting Good when truth is Borderline (1).
        """
        logits_good = _logits([0.98, 0.01, 0.01])  # confident Good prediction

        loss_vs_poor       = emd_loss(logits_good, torch.tensor([2]))
        loss_vs_borderline = emd_loss(logits_good, torch.tensor([1]))

        assert loss_vs_poor > loss_vs_borderline, (
            f"EMD(pred=Good, truth=Poor)={loss_vs_poor:.4f} should be > "
            f"EMD(pred=Good, truth=Borderline)={loss_vs_borderline:.4f}"
        )

    def test_symmetric_ordinal_penalty(self):
        """
        Predicting Poor when truth is Good should cost the same as
        predicting Good when truth is Poor (symmetric distance).
        """
        logits_good = _logits([0.98, 0.01, 0.01])
        logits_poor = _logits([0.01, 0.01, 0.98])

        loss_good_vs_poor = emd_loss(logits_good, torch.tensor([2]))
        loss_poor_vs_good = emd_loss(logits_poor, torch.tensor([0]))

        assert abs(loss_good_vs_poor.item() - loss_poor_vs_good.item()) < 1e-4

    def test_output_is_scalar(self):
        logits  = _uniform_logits(B=4)
        targets = torch.tensor([0, 1, 2, 0])
        loss    = emd_loss(logits, targets)
        assert loss.shape == torch.Size([])

    def test_no_nan(self):
        logits  = _uniform_logits(B=8)
        targets = torch.randint(0, 3, (8,))
        loss    = emd_loss(logits, targets)
        assert not torch.isnan(loss)

    def test_loss_non_negative(self):
        logits  = torch.randn(16, 3)
        targets = torch.randint(0, 3, (16,))
        assert emd_loss(logits, targets).item() >= 0


# ── Focal loss ────────────────────────────────────────────────────────────────

class TestFocalLoss:

    def test_gamma_zero_equals_cross_entropy(self):
        """focal_loss with gamma=0 should equal standard cross-entropy."""
        torch.manual_seed(0)
        logits  = torch.randn(8, 3)
        targets = torch.randint(0, 3, (8,))

        fl = focal_loss(logits, targets, gamma=0.0)
        ce = F.cross_entropy(logits, targets)

        assert abs(fl.item() - ce.item()) < 1e-5, (
            f"focal(γ=0)={fl:.6f} vs CE={ce:.6f}"
        )

    def test_focal_le_ce_for_easy_examples(self):
        """
        For a highly confident correct prediction, focal loss < cross-entropy
        because the modulating factor (1-p_t)^γ < 1.
        """
        logits  = _logits([0.99, 0.005, 0.005])
        targets = torch.tensor([0])

        fl = focal_loss(logits, targets, gamma=2.0)
        ce = F.cross_entropy(logits, targets)

        assert fl.item() < ce.item()

    def test_class_weights_scale_loss(self):
        logits  = _uniform_logits(B=4)
        targets = torch.tensor([0, 0, 0, 0])  # all class 0

        weights_low  = torch.tensor([0.5, 1.0, 1.0])
        weights_high = torch.tensor([2.0, 1.0, 1.0])

        fl_low  = focal_loss(logits, targets, class_weights=weights_low)
        fl_high = focal_loss(logits, targets, class_weights=weights_high)

        assert fl_high.item() > fl_low.item()

    def test_no_nan(self):
        logits  = torch.randn(16, 3)
        targets = torch.randint(0, 3, (16,))
        assert not torch.isnan(focal_loss(logits, targets, gamma=2.0))

    def test_output_is_scalar(self):
        logits  = _uniform_logits(B=4)
        targets = torch.tensor([0, 1, 2, 0])
        assert focal_loss(logits, targets).shape == torch.Size([])


# ── HyperfindLoss (combined) ──────────────────────────────────────────────────

class TestHyperfindLoss:

    def test_all_components_enabled(self):
        loss_fn = HyperfindLoss(use_emd=True, use_focal=True,
                                class_weights=_weights())
        logits  = torch.randn(4, 3)
        targets = torch.randint(0, 3, (4,))
        loss    = loss_fn(logits, targets)
        assert loss.shape == torch.Size([])
        assert not torch.isnan(loss)

    def test_emd_only(self):
        loss_fn = HyperfindLoss(use_emd=True, use_focal=False,
                                class_weights=None)
        logits  = torch.randn(4, 3)
        targets = torch.randint(0, 3, (4,))
        loss    = loss_fn(logits, targets)
        assert not torch.isnan(loss)

    def test_focal_only(self):
        loss_fn = HyperfindLoss(use_emd=False, use_focal=True,
                                class_weights=None)
        logits  = torch.randn(4, 3)
        targets = torch.randint(0, 3, (4,))
        loss    = loss_fn(logits, targets)
        assert not torch.isnan(loss)

    def test_raises_if_both_disabled(self):
        with pytest.raises(ValueError):
            HyperfindLoss(use_emd=False, use_focal=False)

    def test_weights_affect_loss(self):
        """Higher class weight for a class → higher loss when that class is predicted wrong."""
        logits  = _logits([0.98, 0.01, 0.01])      # confident Good
        targets = torch.tensor([2])                  # truth = Poor

        loss_no_weights = HyperfindLoss(
            use_emd=True, use_focal=True, class_weights=None
        )(logits, targets)

        weights_high_poor = torch.tensor([1.0, 1.0, 5.0])
        loss_high_poor = HyperfindLoss(
            use_emd=True, use_focal=True, class_weights=weights_high_poor
        )(logits, targets)

        assert loss_high_poor.item() > loss_no_weights.item()

    def test_emd_weight_scales_contribution(self):
        loss_fn_1 = HyperfindLoss(use_emd=True, use_focal=False, emd_weight=1.0)
        loss_fn_2 = HyperfindLoss(use_emd=True, use_focal=False, emd_weight=2.0)
        logits    = torch.randn(4, 3)
        targets   = torch.randint(0, 3, (4,))
        assert loss_fn_2(logits, targets).item() == pytest.approx(
            2.0 * loss_fn_1(logits, targets).item(), rel=1e-5
        )

    def test_focal_weight_scales_contribution(self):
        loss_fn_1 = HyperfindLoss(use_emd=False, use_focal=True, focal_weight=1.0)
        loss_fn_2 = HyperfindLoss(use_emd=False, use_focal=True, focal_weight=3.0)
        logits    = torch.randn(4, 3)
        targets   = torch.randint(0, 3, (4,))
        assert loss_fn_2(logits, targets).item() == pytest.approx(
            3.0 * loss_fn_1(logits, targets).item(), rel=1e-5
        )

    def test_from_config_defaults(self):
        loss_fn = HyperfindLoss.from_config({})
        assert loss_fn.use_emd
        assert loss_fn.use_focal

    def test_from_config_override(self):
        cfg = {"loss": {"use_emd": False, "use_focal": True, "focal_gamma": 1.0}}
        loss_fn = HyperfindLoss.from_config(cfg)
        assert not loss_fn.use_emd
        assert loss_fn.focal_gamma == 1.0

    def test_backward_pass(self):
        """Loss should be differentiable."""
        loss_fn = HyperfindLoss(use_emd=True, use_focal=True,
                                class_weights=_weights())
        logits  = torch.randn(4, 3, requires_grad=True)
        targets = torch.randint(0, 3, (4,))
        loss    = loss_fn(logits, targets)
        loss.backward()
        assert logits.grad is not None
        assert not torch.isnan(logits.grad).any()
