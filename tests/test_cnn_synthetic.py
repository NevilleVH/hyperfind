"""
Smoke tests for the Siamese MIL CNN using random tensors.
Run with: pytest tests/test_cnn_synthetic.py -v
"""

import torch
import pytest

from hyperfind.models.mil_attention import AttentionMIL
from hyperfind.models.siamese_cnn import SiameseMILCNN, N_CLASSES


def _random_bag(n_slices: int, img_size: int = 224) -> torch.Tensor:
    return torch.randn(n_slices, 3, img_size, img_size)


class TestAttentionMIL:

    def test_output_shapes(self):
        mil = AttentionMIL(embed_dim=64, hidden_dim=32)
        H = torch.randn(10, 64)
        emb, weights = mil(H)
        assert emb.shape == (64,)
        assert weights.shape == (10,)

    def test_attention_sums_to_one(self):
        mil = AttentionMIL(embed_dim=64, hidden_dim=32)
        H = torch.randn(8, 64)
        _, weights = mil(H)
        assert abs(weights.sum().item() - 1.0) < 1e-5

    def test_single_instance(self):
        """Bag of size 1 — weight should be 1.0."""
        mil = AttentionMIL(embed_dim=32, hidden_dim=16)
        H = torch.randn(1, 32)
        emb, weights = mil(H)
        assert abs(weights[0].item() - 1.0) < 1e-5


class TestSiameseMILCNN:

    @pytest.fixture
    def model(self):
        # pretrained=False for speed in tests
        return SiameseMILCNN(pretrained=False, embed_dim=64, attention_hidden=32)

    def test_forward_output_shapes(self, model):
        ax  = _random_bag(5)
        cor = _random_bag(7)
        sag = _random_bag(6)
        logits, attn = model(ax, cor, sag)
        assert logits.shape == (N_CLASSES,), f"Expected ({N_CLASSES},), got {logits.shape}"
        assert attn["axial"].shape    == (5,)
        assert attn["coronal"].shape  == (7,)
        assert attn["sagittal"].shape == (6,)

    def test_attention_weights_sum_to_one(self, model):
        ax  = _random_bag(4)
        cor = _random_bag(4)
        sag = _random_bag(4)
        _, attn = model(ax, cor, sag)
        for orient, weights in attn.items():
            total = weights.sum().item()
            assert abs(total - 1.0) < 1e-4, f"{orient} attention sums to {total}"

    def test_variable_bag_sizes(self, model):
        """Model must handle different numbers of slices per orientation."""
        for n_ax, n_cor, n_sag in [(3, 10, 7), (20, 5, 15), (1, 1, 1)]:
            logits, _ = model(_random_bag(n_ax), _random_bag(n_cor), _random_bag(n_sag))
            assert logits.shape == (N_CLASSES,)

    def test_predict_returns_valid_class(self, model):
        pred, attn = model.predict(_random_bag(5), _random_bag(5), _random_bag(5))
        assert pred in range(N_CLASSES)

    def test_trainable_params_positive(self, model):
        assert model.n_trainable_params() > 0

    def test_frozen_backbone_fewer_params(self):
        full  = SiameseMILCNN(pretrained=False, freeze_backbone=False)
        frozen = SiameseMILCNN(pretrained=False, freeze_backbone=True)
        assert frozen.n_trainable_params() < full.n_trainable_params()

    def test_no_nan_in_output(self, model):
        ax  = _random_bag(6)
        cor = _random_bag(6)
        sag = _random_bag(6)
        logits, attn = model(ax, cor, sag)
        assert not torch.isnan(logits).any()
        for w in attn.values():
            assert not torch.isnan(w).any()
