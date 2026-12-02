"""
Tests for Model C: 3D ResNet-18 with anisotropic convolutions.
Run with: pytest tests/test_resnet3d.py -v
"""

import numpy as np
import pytest
import torch

from hyperfind.models.resnet3d import BasicBlock3D, HyperfindResNet3D
from hyperfind.data.volume_dataset import VolumeDataset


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
        logits = small_model(x)
        assert logits.shape == (2, 3), f"Expected (2,3), got {logits.shape}"

    def test_output_no_nan(self, small_model):
        x = _make_batch(B=2, H=64, W=64, D=16)
        logits = small_model(x)
        assert not torch.isnan(logits).any()
        assert not torch.isinf(logits).any()

    def test_predict_valid_class(self, small_model):
        x = _make_batch(B=4, H=64, W=64, D=16)
        preds = small_model.predict(x)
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
        logits = m(x)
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


# ── VolumeDataset ─────────────────────────────────────────────────────────────

class TestVolumeDataset:

    def _make_df(self, tmp_path, n=4):
        """Create fake NIfTI files and a matching dataframe."""
        import nibabel as nib
        import pandas as pd
        rows = []
        for i in range(n):
            arr  = np.random.rand(32, 32, 10).astype(np.float32)
            img  = nib.Nifti1Image(arr, np.eye(4))
            path = tmp_path / f"scan_{i:02d}.nii.gz"
            nib.save(img, path)
            rows.append({"scan_path": str(path), "label": i % 3})
        return pd.DataFrame(rows)

    def test_len(self, tmp_path):
        df = self._make_df(tmp_path, n=4)
        ds = VolumeDataset(df, target_shape=(16, 16, 8))
        assert len(ds) == 4

    def test_volume_shape(self, tmp_path):
        df = self._make_df(tmp_path, n=2)
        ds = VolumeDataset(df, target_shape=(16, 16, 8))
        item = ds[0]
        assert item["volume"].shape == (1, 16, 16, 8)

    def test_volume_range(self, tmp_path):
        df = self._make_df(tmp_path, n=2)
        ds = VolumeDataset(df, target_shape=(16, 16, 8))
        v  = ds[0]["volume"]
        assert v.min() >= -0.1   # allow tiny float tolerance
        assert v.max() <= 1.1

    def test_label_dtype(self, tmp_path):
        df = self._make_df(tmp_path, n=2)
        ds = VolumeDataset(df, target_shape=(16, 16, 8))
        assert ds[0]["label"].dtype == torch.int64

    def test_no_nan(self, tmp_path):
        df = self._make_df(tmp_path, n=2)
        ds = VolumeDataset(df, target_shape=(16, 16, 8))
        for i in range(len(ds)):
            assert not torch.isnan(ds[i]["volume"]).any()

    def test_cache_creates_files(self, tmp_path):
        nifti_dir = tmp_path / "nifti"
        nifti_dir.mkdir(parents=True, exist_ok=True)
        df        = self._make_df(nifti_dir, n=2)
        cache_dir = tmp_path / "cache"
        ds        = VolumeDataset(df, target_shape=(16, 16, 8), cache_dir=cache_dir)
        _ = ds[0]
        npy_files = list(cache_dir.glob("*.npy"))
        assert len(npy_files) == 1   # one scan loaded
