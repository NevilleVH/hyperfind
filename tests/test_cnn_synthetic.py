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


class TestMeanPooling:
    def test_mean_mil_is_the_plain_mean_with_uniform_weights(self):
        from hyperfind.models.mil_attention import MeanMIL
        H = torch.randn(7, 16)
        emb, w = MeanMIL()(H)
        assert torch.allclose(emb, H.mean(0)) and torch.allclose(w, torch.full((7,), 1 / 7))
        assert sum(p.numel() for p in MeanMIL().parameters()) == 0

    def test_model_pooling_switch(self):
        from hyperfind.models.siamese_cnn import SiameseMILCNN
        from hyperfind.models.mil_attention import AttentionMIL, MeanMIL
        a = SiameseMILCNN(pretrained=False, embed_dim=16, attention_hidden=8)
        m = SiameseMILCNN(pretrained=False, embed_dim=16, attention_hidden=8, pooling="mean")
        assert isinstance(a.mil_axial, AttentionMIL) and isinstance(m.mil_coronal, MeanMIL)
        x = torch.rand(3, 3, 32, 32)
        _, attn = m.eval()(x, x, x)
        assert torch.allclose(attn["sagittal"], torch.full((3,), 1 / 3))

    def test_unknown_pooling_is_rejected(self):
        from hyperfind.models.siamese_cnn import SiameseMILCNN
        with pytest.raises(ValueError, match="pooling"):
            SiameseMILCNN(pretrained=False, pooling="max")


class TestBackbone:
    @pytest.mark.parametrize("name, dim", [("mobilenet_v2", 1280), ("mobilenet_v3_large", 960),
                                           ("resnet18", 512), ("resnet34", 512)])
    def test_every_backbone_runs_end_to_end_with_its_own_feature_size(self, name, dim):
        m = SiameseMILCNN(pretrained=False, embed_dim=16, attention_hidden=8, aux_heads=True, backbone=name)
        assert m.feature_dim == dim
        x = torch.rand(3, 3, 64, 64)
        logits, attn, aux = m.eval()(x, x, x, return_aux=True)
        assert logits.shape == (N_CLASSES,) and aux.shape == (3, N_CLASSES)
        assert attn["axial"].shape == (3,)

    def test_default_backbone_is_mobilenet_v2_and_keeps_the_old_parameter_names(self):
        m = SiameseMILCNN(pretrained=False, embed_dim=16, attention_hidden=8)
        assert m.feature_dim == 1280
        assert any(k.startswith("backbone.0.") for k in m.state_dict())

    def test_unknown_backbone_is_rejected(self):
        with pytest.raises(ValueError, match="backbone"):
            SiameseMILCNN(pretrained=False, backbone="vgg16")

    def test_channels_last_gives_the_same_output(self):
        torch.manual_seed(0)
        a = SiameseMILCNN(pretrained=False, embed_dim=16, attention_hidden=8, backbone="resnet18").eval()
        b = SiameseMILCNN(pretrained=False, embed_dim=16, attention_hidden=8, backbone="resnet18").eval()
        b.load_state_dict(a.state_dict()); b.use_channels_last()
        x = torch.rand(3, 3, 64, 64)
        with torch.no_grad():
            la, _ = a(x, x, x); lb, _ = b(x, x, x)
        assert torch.allclose(la, lb, atol=1e-4)
