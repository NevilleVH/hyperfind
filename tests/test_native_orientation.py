"""Native-orientation slice bags, per-orientation labels and auxiliary heads (Model B)."""

import logging

import numpy as np
import pandas as pd
import pytest
import torch

nib = pytest.importorskip("nibabel")
pytest.importorskip("openpyxl")

from hyperfind.data.slice_dataset import ORIENTATIONS, SliceBagDataset, collate_fn
from hyperfind.data.swoop_dataset import IGNORE_LABEL, SwoopDataset
from hyperfind.models.siamese_cnn import SiameseMILCNN
from hyperfind.training.losses import HyperfindLoss
from hyperfind.training.train_cnn import (
    aux_orientation_loss,
    compute_class_weights,
    orientation_metrics,
)

# native acquisition shapes (axial: slice axis 2, coronal: 1, sagittal: 0)
SHAPES = {"AXI": (24, 20, 6), "SAG": (5, 20, 24), "COR": (24, 7, 20)}
ZOOMS = {"AXI": (1.0, 1.0, 5.0), "SAG": (5.0, 1.0, 1.0), "COR": (1.0, 5.0, 1.0)}


def _make(tmp_path, rows):
    """rows: list of (scan_name, overall, axi, cor, sag) label strings."""
    wave = tmp_path / "W1_LF"
    for i, (name, *_rest) in enumerate(rows):
        d = wave / name
        d.mkdir(parents=True)
        for ori, shape in SHAPES.items():
            arr = np.random.default_rng(i).normal(50, 10, shape).astype(np.float32)
            aff = np.diag([*ZOOMS[ori], 1.0])
            nib.save(nib.Nifti1Image(arr, aff), str(d / f"{name}_T2_{ori}.nii.gz"))
    df = pd.DataFrame(rows, columns=["scan_name", "QC_all_T2", "quality_AXI_T2",
                                     "quality_COR_T2", "quality_SAG_T2"])
    xl = tmp_path / "labels.xlsx"
    df.to_excel(xl, index=False)
    return tmp_path, xl


ROWS = [
    ("191_1_3M", "passed", "good", "good", "good"),
    ("191_2_3M", "failed", "good", "bad", "good"),
    ("191_3_3M", "unsure", "good", "unsure", "good"),
]


@pytest.fixture
def swoop(tmp_path):
    root, xl = _make(tmp_path, ROWS)
    return SwoopDataset(root, [xl], dataset_filter=["khula"])


# ── per-orientation labels ────────────────────────────────────────────────────

def test_per_orientation_labels_parsed(swoop):
    df = swoop.df.set_index("scan_name")
    assert df.loc["191_2_3M", ["label", "label_axi", "label_cor", "label_sag"]].tolist() == [2, 0, 2, 0]
    assert df.loc["191_3_3M", "label_cor"] == 1


def test_missing_orientation_column_gives_ignore_label(tmp_path, caplog):
    root, xl = _make(tmp_path, ROWS)
    pd.read_excel(xl).drop(columns=["quality_SAG_T2"]).to_excel(xl, index=False)
    with caplog.at_level(logging.WARNING):
        ds = SwoopDataset(root, [xl])
    assert (ds.df["label_sag"] == IGNORE_LABEL).all() and "quality_SAG_T2" in caplog.text
    assert (ds.df["label_axi"] != IGNORE_LABEL).all()


def test_overall_not_worst_of_warns(tmp_path, caplog):
    rows = [("191_1_3M", "passed", "good", "bad", "good")]      # overall should be failed
    root, xl = _make(tmp_path, rows)
    with caplog.at_level(logging.WARNING):
        SwoopDataset(root, [xl])
    assert "not the worst" in caplog.text


def test_consistent_labels_do_not_warn(swoop, caplog):
    assert "not the worst" not in caplog.text


# ── native bags ───────────────────────────────────────────────────────────────

def test_native_bags_use_each_orientations_own_volume(swoop, tmp_path):
    ds = SliceBagDataset(swoop, img_size=16, cache_dir=tmp_path / "c")
    item = ds[0]
    # slice counts are the native through-plane sizes, not Nx+Ny+Nz reformats
    assert item["axial"].shape == (6, 3, 16, 16)
    assert item["coronal"].shape == (7, 3, 16, 16)
    assert item["sagittal"].shape == (5, 3, 16, 16)
    assert item["ori_labels"].tolist() == [0, 0, 0]


def test_ori_labels_order_is_axial_coronal_sagittal(swoop, tmp_path):
    ds = SliceBagDataset(swoop, img_size=16)
    name = swoop.df.index[swoop.df.scan_name == "191_2_3M"][0]
    assert ds[int(name)]["ori_labels"].tolist() == [0, 2, 0]          # only coronal bad
    assert ORIENTATIONS == ("axial", "coronal", "sagittal")


def test_native_resize_preserves_physical_aspect():
    from hyperfind.data.slice_dataset import _fit_slices
    pad = (0 - 0.485) / 0.229                          # zero background after ImageNet norm
    vol = np.full((2, 10, 10), 0.5, dtype=np.float32)
    # 10 rows x 5 mm by 10 cols x 1 mm  ->  physical 50 x 10: tall and thin, not stretched square
    out = _fit_slices(vol, (5.0, 1.0), 30)             # (2, 3, 30, 30)
    is_pad = torch.isclose(out[0, 0], torch.tensor(pad, dtype=out.dtype))
    cols_with_content = int((~is_pad).any(dim=0).sum())
    rows_with_content = int((~is_pad).any(dim=1).sum())
    assert rows_with_content == 30 and cols_with_content == 6
    # isotropic voxels fill the square
    iso = _fit_slices(vol, (1.0, 1.0), 30)
    assert not torch.isclose(iso[0, 0], torch.tensor(pad, dtype=iso.dtype)).any()


def test_native_cache_roundtrip_and_float16(swoop, tmp_path):
    cache = tmp_path / "cache"
    ds = SliceBagDataset(swoop, img_size=16, cache_dir=cache)
    first = ds[1]
    files = sorted(cache.iterdir())
    assert len(files) == 3 and all(f.name.endswith("_native.npz") for f in files)
    names = " ".join(f.name.lower() for f in files)
    assert all(k in names for k in ("axi", "cor", "sag"))       # one entry per plane
    with np.load(files[0]) as z:
        assert z["vol"].dtype == np.float16
    again = ds[1]                                       # served from cache
    assert len(list(cache.iterdir())) == 3
    for o in ORIENTATIONS:
        torch.testing.assert_close(first[o], again[o])


def test_rejects_rows_missing_a_plane(swoop):
    swoop.df.loc[0, "cor_path"] = np.nan
    with pytest.raises(ValueError, match="regenerate"):
        SliceBagDataset(swoop, img_size=16)


def test_collate_stacks_ori_labels(swoop):
    ds = SliceBagDataset(swoop, img_size=16)
    batch = collate_fn([ds[0]])
    assert batch["ori_labels"].shape == (1, 3)


# ── model + loss ──────────────────────────────────────────────────────────────

def _bags(n=3, size=32):
    return [torch.randn(n, 3, size, size) for _ in range(3)]


def test_aux_heads_output_shape_and_default_signature_unchanged():
    m = SiameseMILCNN(pretrained=False, aux_heads=True, embed_dim=16, attention_hidden=8).eval()
    ax, cor, sag = _bags()
    logits, attn, aux = m(ax, cor, sag, return_aux=True)
    assert logits.shape == (3,) and aux.shape == (3, 3)
    out = m(ax, cor, sag)
    assert len(out) == 2                                # existing callers unaffected


def test_return_aux_without_heads_raises():
    m = SiameseMILCNN(pretrained=False, embed_dim=16, attention_hidden=8)
    with pytest.raises(ValueError, match="aux_heads"):
        m(*_bags(), return_aux=True)


def _criteria():
    return {o: HyperfindLoss(use_emd=True, use_focal=False) for o in ORIENTATIONS}


def test_aux_loss_masks_unlabelled_orientations():
    logits = torch.randn(3, 3, requires_grad=True)
    labels = torch.tensor([IGNORE_LABEL, 2, IGNORE_LABEL])
    loss = aux_orientation_loss(logits, labels, _criteria())
    loss.backward()
    assert torch.isfinite(loss)
    assert logits.grad[0].abs().sum() == 0 and logits.grad[2].abs().sum() == 0
    assert logits.grad[1].abs().sum() > 0


def test_aux_loss_none_when_nothing_labelled():
    assert aux_orientation_loss(torch.randn(3, 3), torch.full((3,), IGNORE_LABEL), _criteria()) is None


def test_orientation_metrics_worst_of():
    res = {
        "labels": np.array([0, 2, 1]),
        "preds": np.array([0, 2, 1]),
        "ori_labels": np.array([[0, 0, 0], [0, 2, 0], [0, 1, IGNORE_LABEL]]),
        "ori_preds":  np.array([[0, 0, 0], [0, 2, 0], [0, 1, 0]]),
    }
    m = orientation_metrics(res)
    assert m["bacc_worst_of"] == pytest.approx(1.0)
    assert m["bacc_coronal"] == pytest.approx(1.0) and "bacc_sagittal" in m
    assert orientation_metrics({**res, "ori_preds": None}) == {}


def test_class_weights_survive_absent_class():
    w = compute_class_weights(np.array([0, 0, 1]), 3, torch.device("cpu"))
    assert torch.isfinite(w).all() and w.argmax().item() == 1 and w[2] < 1.5 * w.max()


def test_one_training_step_with_aux_heads_updates_all_orientation_heads(swoop):
    from hyperfind.training.train_cnn import run_epoch
    from hyperfind.data.slice_dataset import make_loader
    ds = SliceBagDataset(swoop, img_size=32)
    loader = make_loader(ds, shuffle=False, num_workers=0, pin_memory=False)
    m = SiameseMILCNN(pretrained=False, aux_heads=True, embed_dim=16, attention_hidden=8)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    before = {k: v.clone() for k, v in m.aux_heads.state_dict().items()}
    res = run_epoch(m, loader, HyperfindLoss(use_emd=True, use_focal=False), opt,
                    torch.device("cpu"), aux_criteria=_criteria(), aux_weight=0.5)
    assert np.isfinite(res["loss"]) and res["aux_loss"] > 0 and res["ori_preds"].shape == (3, 3)
    assert any(not torch.equal(before[k], v) for k, v in m.aux_heads.state_dict().items())


# ── fusion head off (main_weight = 0) ─────────────────────────────────────────

def test_fusion_head_off_returns_no_fused_logits_and_has_no_head():
    m = SiameseMILCNN(pretrained=False, aux_heads=True, fusion_head=False,
                      embed_dim=16, attention_hidden=8).eval()
    assert not hasattr(m, "head")
    logits, attn, aux = m(*_bags(), return_aux=True)
    assert logits is None and aux.shape == (3, 3)
    with pytest.raises(ValueError, match="return_aux"):
        m(*_bags())
    cls, _ = m.predict(*_bags())
    assert cls == int(aux.argmax(dim=1).max())


def test_fusion_head_off_needs_aux_heads():
    with pytest.raises(ValueError, match="aux_heads"):
        SiameseMILCNN(pretrained=False, fusion_head=False)


def test_training_step_without_fusion_head(swoop):
    from hyperfind.data.slice_dataset import make_loader
    from hyperfind.training.train_cnn import run_epoch
    loader = make_loader(SliceBagDataset(swoop, img_size=32), num_workers=0, pin_memory=False)
    m = SiameseMILCNN(pretrained=False, aux_heads=True, fusion_head=False,
                      embed_dim=16, attention_hidden=8)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    res = run_epoch(m, loader, HyperfindLoss(use_emd=True, use_focal=False), opt,
                    torch.device("cpu"), aux_criteria=_criteria(), aux_weight=1.0, main_weight=0.0)
    assert np.isfinite(res["loss"]) and res["main_loss"] == 0.0
    # the overall prediction equals the worst-of of the per-orientation predictions
    np.testing.assert_array_equal(res["preds"], res["ori_preds"].max(axis=1))


def test_scans_without_orientation_labels_are_skipped_without_fusion_head(swoop):
    from hyperfind.data.slice_dataset import make_loader
    from hyperfind.training.train_cnn import run_epoch
    for o in ("axi", "cor", "sag"):
        swoop.df[f"label_{o}"] = IGNORE_LABEL
    loader = make_loader(SliceBagDataset(swoop, img_size=32), num_workers=0, pin_memory=False)
    m = SiameseMILCNN(pretrained=False, aux_heads=True, fusion_head=False,
                      embed_dim=16, attention_hidden=8)
    res = run_epoch(m, loader, HyperfindLoss(use_emd=True, use_focal=False),
                    torch.optim.AdamW(m.parameters()), torch.device("cpu"),
                    aux_criteria=_criteria(), aux_weight=1.0, main_weight=0.0)
    assert len(res["labels"]) == 0


# ── slice range ───────────────────────────────────────────────────────────────

def test_slice_range_keeps_central_slices(swoop, tmp_path):
    full = SliceBagDataset(swoop, img_size=16, cache_dir=tmp_path / "c")[0]
    cut = SliceBagDataset(swoop, img_size=16, cache_dir=tmp_path / "c", slice_range=(0.2, 0.8))[0]
    # slices floor(0.2 n) .. ceil(0.8 n): [1:5] of 6, [1:6] of 7, [1:4] of 5
    for ori, (a, b) in {"axial": (1, 5), "coronal": (1, 6), "sagittal": (1, 4)}.items():
        assert cut[ori].shape[0] == b - a
        assert torch.allclose(cut[ori], full[ori][a:b])


def test_slice_range_default_and_full_range_keep_everything(swoop):
    for sr in (None, (0.0, 1.0)):
        item = SliceBagDataset(swoop, img_size=16, slice_range=sr)[0]
        assert item["axial"].shape[0] == 6 and item["coronal"].shape[0] == 7 and item["sagittal"].shape[0] == 5


def test_slice_range_never_empties_a_bag(swoop):
    item = SliceBagDataset(swoop, img_size=16, slice_range=(0.99, 1.0))[0]
    assert min(item[o].shape[0] for o in ("axial", "coronal", "sagittal")) >= 1


@pytest.mark.parametrize("bad", [(0.5, 0.5), (0.8, 0.2), (-0.1, 0.5), (0.2, 1.2), "abc", [0.1]])
def test_slice_range_is_validated(swoop, bad):
    with pytest.raises(ValueError, match="slice_range"):
        SliceBagDataset(swoop, img_size=16, slice_range=bad)
