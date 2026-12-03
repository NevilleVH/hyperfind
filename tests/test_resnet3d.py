"""
Tests for Model C: 3D ResNet-18 with anisotropic convolutions.
Run with: pytest tests/test_resnet3d.py -v
"""

import numpy as np
import pytest
import torch

from hyperfind.models.resnet3d import PLANE_EMBEDDINGS, BasicBlock3D, HyperfindResNet3D


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def model():
    return HyperfindResNet3D(num_classes=3, stem_kernel_z=3)


@pytest.fixture(scope="module")
def small_model():
    """Smaller model for shape tests (fewer channels → faster)."""
    return HyperfindResNet3D(num_classes=3, stem_kernel_z=3, base_channels=16)


def _make_batch(B=2, H=64, W=64, D=16):
    return torch.rand(B, 1, H, W, D)


def _planes(B):
    return torch.arange(B) % 3


# ── Architecture tests ────────────────────────────────────────────────────────

class TestResNet3DArchitecture:

    def test_stem_kernel_shape(self):
        m = HyperfindResNet3D(num_classes=3, stem_kernel_z=3)
        w = m.conv1.weight
        # (out_ch, in_ch, kH, kW, kZ)
        assert w.shape == (64, 1, 7, 7, 3), f"Unexpected stem shape: {w.shape}"

    def test_stem_kernel_shape_7(self):
        """stem_kernel_z=7 should give the standard 7×7×7 kernel."""
        m = HyperfindResNet3D(num_classes=3, stem_kernel_z=7)
        w = m.conv1.weight
        assert w.shape == (64, 1, 7, 7, 7)

    def test_output_shape_3class(self, small_model):
        x = _make_batch(B=2, H=64, W=64, D=16)
        logits = small_model(x, _planes(2))
        assert logits.shape == (2, 3), f"Expected (2,3), got {logits.shape}"

    def test_output_no_nan(self, small_model):
        x = _make_batch(B=2, H=64, W=64, D=16)
        logits = small_model(x, _planes(2))
        assert not torch.isnan(logits).any()
        assert not torch.isinf(logits).any()

    def test_predict_valid_class(self, small_model):
        x = _make_batch(B=4, H=64, W=64, D=16)
        preds = small_model.predict(x, _planes(4))
        assert preds.shape == (4,)
        assert preds.min() >= 0 and preds.max() <= 2

    def test_trainable_params_positive(self, model):
        assert model.n_trainable_params() > 0

    def test_total_vs_trainable_params_unfrozen(self, model):
        assert model.n_trainable_params() == model.n_total_params()


class TestFrozenBackbone:

    def test_frozen_backbone_fewer_trainable(self):
        m_full   = HyperfindResNet3D(num_classes=3, freeze_backbone=False)
        m_frozen = HyperfindResNet3D(num_classes=3, freeze_backbone=True)
        assert m_frozen.n_trainable_params() < m_full.n_trainable_params()

    def test_frozen_backbone_only_head_trains(self):
        m = HyperfindResNet3D(num_classes=3, freeze_backbone=True, base_channels=16)
        for name, p in m.named_parameters():
            if name.startswith("fc."):
                assert p.requires_grad, f"{name} should be trainable"
            else:
                assert not p.requires_grad, f"{name} should be frozen"


class TestBasicBlock3D:

    def test_basic_block_shape(self):
        block = BasicBlock3D(16, 16)
        x     = torch.rand(2, 16, 8, 8, 8)
        out   = block(x)
        assert out.shape == x.shape

    def test_basic_block_with_downsample(self):
        ds    = torch.nn.Sequential(
            torch.nn.Conv3d(16, 32, 1, stride=2, bias=False),
            torch.nn.BatchNorm3d(32),
        )
        block = BasicBlock3D(16, 32, stride=2, downsample=ds)
        x     = torch.rand(2, 16, 8, 8, 8)
        out   = block(x)
        assert out.shape == (2, 32, 4, 4, 4)


# ── Gradient flow ─────────────────────────────────────────────────────────────

class TestGradientFlow:

    def test_loss_backward(self):
        m      = HyperfindResNet3D(num_classes=3, base_channels=16)
        x      = _make_batch(B=2, H=64, W=64, D=16)
        labels = torch.tensor([0, 2])
        logits = m(x, _planes(2))
        loss   = torch.nn.functional.cross_entropy(logits, labels)
        loss.backward()

        # At least some gradients should be non-zero
        any_grad = any(
            p.grad is not None and p.grad.abs().max().item() > 0
            for p in m.parameters() if p.requires_grad
        )
        assert any_grad, "No gradients flowed through the model"


# ── MedicalNet weight loading (without a real checkpoint) ─────────────────────

class TestMedicalNetLoading:

    def _make_fake_checkpoint(self, tmp_path, stem_z=7):
        """Create a fake state dict mimicking MedicalNet structure."""
        import torch
        from pathlib import Path

        m_ref = HyperfindResNet3D(num_classes=8, stem_kernel_z=stem_z,
                                  base_channels=64)
        # Rename to match MedicalNet's DataParallel convention
        fake_state = {f"module.{k}": v for k, v in m_ref.state_dict().items()}
        p = tmp_path / "fake_medicalnet.pth"
        torch.save(fake_state, p)
        return p

    def test_load_matching_stem(self, tmp_path):
        """When stem_kernel_z=7 matches checkpoint, all backbone layers load."""
        ckpt = self._make_fake_checkpoint(tmp_path, stem_z=7)
        m    = HyperfindResNet3D(num_classes=3, stem_kernel_z=7)
        # Should not raise
        m.load_medicalnet_weights(ckpt)

    def test_load_mismatched_stem(self, tmp_path):
        """Stem weight is interpolated; model still loads without error."""
        ckpt = self._make_fake_checkpoint(tmp_path, stem_z=7)
        m    = HyperfindResNet3D(num_classes=3, stem_kernel_z=3)
        m.load_medicalnet_weights(ckpt)
        # Verify stem kernel is now (64,1,7,7,3)
        assert m.conv1.weight.shape == (64, 1, 7, 7, 3)

    def test_missing_checkpoint_raises(self, tmp_path):
        m = HyperfindResNet3D(num_classes=3)
        with pytest.raises(FileNotFoundError):
            m.load_medicalnet_weights(tmp_path / "nonexistent.pth")


# ── Per-plane heads and plane embedding ───────────────────────────────────────

class TestPlaneEmbedding:

    @pytest.mark.parametrize("mode", PLANE_EMBEDDINGS)
    def test_output_shape_and_finite(self, mode):
        m = HyperfindResNet3D(base_channels=8, plane_embedding=mode)
        out = m(_make_batch(B=4, H=32, W=32, D=8), torch.tensor([0, 1, 2, 1]))
        assert out.shape == (4, 3) and torch.isfinite(out).all()

    def test_unknown_embedding_rejected_and_film_is_flagged_as_todo(self):
        with pytest.raises(ValueError, match="plane_embedding"):
            HyperfindResNet3D(plane_embedding="bogus")
        with pytest.raises(ValueError, match="FiLM is not implemented"):
            HyperfindResNet3D(plane_embedding="film")

    def test_each_plane_uses_its_own_head(self):
        m = HyperfindResNet3D(base_channels=8).eval()
        x = _make_batch(B=1, H=32, W=32, D=8).repeat(3, 1, 1, 1, 1)         # same image, three planes
        with torch.no_grad():
            m.fc.weight[:] = m.fc.weight[0]                                 # identical heads ...
            m.fc.bias[:] = m.fc.bias[0]
            m.fc.bias[1] += 5.0                                             # ... except the coronal one
            out = m(x, torch.tensor([0, 1, 2]))
        assert torch.allclose(out[0], out[2])
        assert torch.allclose(out[1], out[0] + 5.0)

    def test_none_trunk_is_plane_blind_pooled_and_channel_are_not(self):
        x = _make_batch(B=1, H=32, W=32, D=8)
        for mode, blind in (("none", True), ("pooled", False), ("channel", False)):
            m = HyperfindResNet3D(base_channels=8, plane_embedding=mode).eval()
            # give every plane the same head so only the trunk can tell planes apart
            with torch.no_grad():
                m.fc.weight[:] = m.fc.weight[0]
                m.fc.bias[:] = m.fc.bias[0]
                if mode == "pooled":
                    m.plane_embed.weight.normal_()
                if mode == "channel":
                    m.conv1.weight[:, 1:] = torch.randn_like(m.conv1.weight[:, 1:])
                a, b = m(x, torch.tensor([0])), m(x, torch.tensor([1]))
            assert torch.allclose(a, b) == blind, mode

    def test_new_embedding_parameters_start_as_a_no_op(self):
        pooled = HyperfindResNet3D(base_channels=8, plane_embedding="pooled")
        assert pooled.plane_embed.weight.abs().sum() == 0
        ch = HyperfindResNet3D(base_channels=8, plane_embedding="channel")
        assert ch.conv1.weight[:, 1:].abs().sum() == 0
        assert ch.conv1.weight.shape == (8, 4, 7, 7, 3)

    def test_parameter_overheads(self):
        n = lambda mode: HyperfindResNet3D(plane_embedding=mode).n_total_params()
        assert n("pooled") - n("none") == 3 * 512
        assert n("channel") - n("none") == 3 * 64 * 7 * 7 * 3

    def test_embedding_trains_with_frozen_backbone(self):
        m = HyperfindResNet3D(base_channels=8, plane_embedding="pooled", freeze_backbone=True)
        trainable = {n for n, p in m.named_parameters() if p.requires_grad}
        assert trainable == {"fc.weight", "fc.bias", "plane_embed.weight"}

    def test_gradient_reaches_embedding_and_heads(self):
        m = HyperfindResNet3D(base_channels=8, plane_embedding="pooled")
        m(_make_batch(B=3, H=32, W=32, D=8), torch.tensor([0, 1, 2])).sum().backward()
        assert m.plane_embed.weight.grad.abs().sum() > 0 and m.fc.weight.grad.abs().sum() > 0

    def test_medicalnet_loading_pads_the_channel_stem_with_zeros(self, tmp_path):
        ref = HyperfindResNet3D(num_classes=8, stem_kernel_z=7, base_channels=64)
        ckpt = tmp_path / "fake.pth"
        torch.save({f"module.{k}": v for k, v in ref.state_dict().items() if not k.startswith("fc.")}, ckpt)
        m = HyperfindResNet3D(stem_kernel_z=7, plane_embedding="channel")
        m.load_medicalnet_weights(ckpt)
        assert torch.equal(m.conv1.weight[:, :1], ref.conv1.weight)
        assert m.conv1.weight[:, 1:].abs().sum() == 0
