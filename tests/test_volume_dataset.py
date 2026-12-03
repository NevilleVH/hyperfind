"""VolumeDataset (Model C): three native planes per scan, aligned labels, per-plane caching."""

import numpy as np
import pandas as pd
import pytest
import torch

nib = pytest.importorskip("nibabel")

from hyperfind.data.slice_dataset import DEFAULT_SLICE_AXES
from hyperfind.data.swoop_dataset import IGNORE_LABEL
from hyperfind.data.volume_dataset import VolumeDataset, fit_volume

# native layouts: thin axis is 2 (axi), 1 (cor), 0 (sag)
LAYOUT = {"axi": (12, 14, 6), "cor": (12, 6, 14), "sag": (6, 14, 12)}
AXIS = {"axi": 2, "cor": 1, "sag": 0}


def _head(seed, shape=LAYOUT["axi"]):
    arr = np.random.default_rng(seed).normal(50, 10, shape).astype(np.float32)
    arr[3:9, 4:10, 2:4] += 100                                    # something to normalise against
    return arr


def _save(path, arr):
    nib.save(nib.Nifti1Image(arr.astype(np.float32), np.eye(4)), str(path))


def _row(tmp_path, name, label, seed=0, blank=(), **plane_labels):
    row = {"scan_name": name, "label": label}
    for plane, shape in LAYOUT.items():
        vol = np.moveaxis(_head(seed), 2, AXIS[plane])             # same head, native layout
        if plane in blank:
            vol = np.zeros_like(vol)
        p = tmp_path / f"{name}_{plane}.nii.gz"
        _save(p, vol)
        row[f"{plane}_path"] = str(p)
    row.update({f"label_{k}": v for k, v in plane_labels.items()})
    return row


def test_native_thin_axes_match_the_slice_dataset():
    from hyperfind.data.volume_dataset import _THIN_AXIS
    assert _THIN_AXIS == {"axi": DEFAULT_SLICE_AXES["axial"], "cor": DEFAULT_SLICE_AXES["coronal"],
                          "sag": DEFAULT_SLICE_AXES["sagittal"]}


def test_item_has_three_planes_in_a_common_layout(tmp_path):
    ds = VolumeDataset(pd.DataFrame([_row(tmp_path, "a", 2, axi=0, cor=2, sag=1)]), target_shape=(8, 8, 4))
    item = ds[0]
    assert item["volume"].shape == (3, 1, 8, 8, 4) and item["volume"].dtype == torch.float32
    assert item["valid"].tolist() == [True, True, True]
    assert item["plane_labels"].tolist() == [0, 2, 1] and int(item["label"]) == 2
    assert item["scan_id"] == "a"


def test_planes_are_aligned_before_resizing(tmp_path):
    """The same head, stored in three native layouts, must give the same volume in all three."""
    ds = VolumeDataset(pd.DataFrame([_row(tmp_path, "a", 0, seed=4)]), target_shape=(12, 14, 6))
    v = ds[0]["volume"][:, 0]
    np.testing.assert_allclose(v[1].numpy(), v[0].numpy(), atol=1e-5)
    np.testing.assert_allclose(v[2].numpy(), v[0].numpy(), atol=1e-5)


def test_values_are_normalised(tmp_path):
    v = VolumeDataset(pd.DataFrame([_row(tmp_path, "a", 0)]), target_shape=(8, 8, 4))[0]["volume"]
    assert v.min() >= -1e-5 and v.max() <= 1 + 1e-5 and torch.isfinite(v).all()


def test_blank_plane_is_marked_invalid_and_unlabelled(tmp_path):
    df = pd.DataFrame([_row(tmp_path, "a", 2, blank=("cor",), axi=0, cor=2, sag=2)])
    item = VolumeDataset(df, target_shape=(8, 8, 4))[0]
    assert item["valid"].tolist() == [True, False, True]
    assert item["plane_labels"].tolist() == [0, IGNORE_LABEL, 2]
    assert item["volume"][1].abs().sum() == 0


def test_missing_plane_labels_are_inferred_only_for_good_scans(tmp_path):
    df = pd.DataFrame([_row(tmp_path, "good", 0), _row(tmp_path, "bad", 2)])
    ds = VolumeDataset(df, target_shape=(8, 8, 4))
    assert ds[0]["plane_labels"].tolist() == [0, 0, 0]
    assert ds[1]["plane_labels"].tolist() == [IGNORE_LABEL] * 3


def test_cache_has_one_file_per_plane_and_axial_keeps_its_old_name(tmp_path):
    cache = tmp_path / "cache"
    ds = VolumeDataset(pd.DataFrame([_row(tmp_path, "191_1_3M", 0)]), target_shape=(8, 8, 4), cache_dir=cache)
    first = ds[0]["volume"].clone()
    assert sorted(f.name for f in cache.iterdir()) == [
        "191_1_3M_8x8x4_fit.npy", "191_1_3M_cor_8x8x4_fit.npy", "191_1_3M_sag_8x8x4_fit.npy"]
    assert torch.equal(ds[0]["volume"], first)                      # cache hit


def test_same_file_names_across_scans_do_not_collide_in_the_cache(tmp_path):
    (tmp_path / "x").mkdir()
    (tmp_path / "y").mkdir()
    df = pd.DataFrame([_row(tmp_path / "x", "s1", 0, seed=1), _row(tmp_path / "y", "s2", 2, seed=2)])
    ds = VolumeDataset(df, target_shape=(8, 8, 4), cache_dir=tmp_path / "c")
    assert not torch.allclose(ds[0]["volume"], ds[1]["volume"])


def test_augmentation_keeps_shape_and_range(tmp_path):
    ds = VolumeDataset(pd.DataFrame([_row(tmp_path, "a", 0)]), target_shape=(8, 8, 4), augment=True)
    v = ds[0]["volume"]
    assert v.shape == (3, 1, 8, 8, 4) and v.min() >= 0 and v.max() <= 1


def test_rows_without_all_three_plane_paths_are_rejected(tmp_path):
    df = pd.DataFrame([{"scan_name": "x", "label": 2, "axi_path": "a.nii.gz"}])    # old synthetic format
    with pytest.raises(KeyError, match="cor_path.*sag_path|Regenerate"):
        VolumeDataset(df, target_shape=(8, 8, 4))


def test_a_row_missing_one_path_gets_an_invalid_plane(tmp_path):
    row = _row(tmp_path, "a", 2, axi=0, cor=2, sag=2)
    row["sag_path"] = np.nan
    item = VolumeDataset(pd.DataFrame([row]), target_shape=(8, 8, 4))[0]
    assert item["valid"].tolist() == [True, True, False]
    assert item["plane_labels"].tolist() == [0, 2, IGNORE_LABEL]


# ── geometry: physical aspect ratio is kept, slices are not resampled ─────────

def _extent(img, thr=0.5):
    """(rows, cols) spanned by the foreground of a 2-D image."""
    r, c = np.where(img > thr)
    return r.max() - r.min() + 1, c.max() - c.min() + 1


def _ellipse(shape_hw, radii_mm, zooms, depth=6):
    """Binary elliptical 'head' with the given physical semi-axes, as an (H, W, D) array."""
    h, w = shape_hw
    y = (np.arange(h) - h / 2 + 0.5)[:, None] * zooms[0]
    x = (np.arange(w) - w / 2 + 0.5)[None, :] * zooms[1]
    sl = ((y / radii_mm[0]) ** 2 + (x / radii_mm[1]) ** 2 <= 1).astype(np.float32)
    return np.repeat(sl[:, :, None], depth, axis=2)


def test_a_squashed_head_stays_squashed():
    """Physical aspect 2:1 (rows:cols) must come out 2:1, whatever the matrix."""
    head = _ellipse((276, 340), radii_mm=(70, 35), zooms=(0.65, 0.65))
    h, w = _extent(fit_volume(head, (0.65, 0.65), (128, 128, 6))[:, :, 3])
    assert h / w == pytest.approx(2.0, rel=0.04)
    # a plain resize to a square grid distorts it by the ratio of the matrix sides
    naive = torch.nn.functional.interpolate(torch.from_numpy(head).permute(2, 0, 1)[None], size=(128, 128),
                                            mode="bilinear")[0, 3].numpy()
    nh, nw = _extent(naive)
    assert abs(nh / nw - 2.0) / 2.0 > 0.15


def test_the_same_head_looks_the_same_at_different_resolutions():
    a = fit_volume(_ellipse((276, 340), (70, 55), (0.65, 0.65)), (0.65, 0.65), (128, 128, 6))
    b = fit_volume(_ellipse((120, 147), (70, 55), (1.5, 1.5)), (1.5, 1.5), (128, 128, 6))
    (ah, aw), (bh, bw) = _extent(a[:, :, 3]), _extent(b[:, :, 3])
    assert abs(ah - bh) <= 2 and abs(aw - bw) <= 2


def test_anisotropic_in_plane_voxels_are_respected():
    full = np.ones((100, 100, 4), np.float32)                       # 100 mm x 200 mm
    h, w = _extent(fit_volume(full, (1.0, 2.0), (64, 64, 4))[:, :, 2])
    assert w == 64 and h == pytest.approx(32, abs=1)


def test_zero_padding_is_symmetric():
    out = fit_volume(np.ones((50, 100, 2), np.float32), (1.0, 1.0), (64, 64, 2))[:, :, 0]
    rows = np.where(out.max(axis=1) > 0.5)[0]
    assert abs(rows.min() - (64 - 1 - rows.max())) <= 1


def test_depth_is_padded_not_resampled():
    arr = np.random.default_rng(0).random((12, 14, 6)).astype(np.float32)
    out = fit_volume(arr, (1.0, 1.0), (12, 14, 10))
    np.testing.assert_array_equal(out[:, :, 2:8], arr)                # slices untouched
    assert out[:, :, :2].sum() == 0 and out[:, :, 8:].sum() == 0


def test_depth_is_cropped_centrally_with_a_warning(caplog):
    arr = np.random.default_rng(0).random((12, 14, 8)).astype(np.float32)
    with caplog.at_level("WARNING"):
        out = fit_volume(arr, (1.0, 1.0), (12, 14, 4), label="test volume")
    np.testing.assert_array_equal(out, arr[:, :, 2:6])
    assert "cropping" in caplog.text and "test volume" in caplog.text


def test_header_voxel_sizes_follow_the_thin_axis_move(tmp_path):
    """A coronal file stores (in-plane, thin, in-plane); its zooms must be reordered too."""
    head = _ellipse((276, 340), (70, 35), (0.65, 0.65), depth=8)        # axial layout, 2:1
    cor = np.moveaxis(head, 2, 1)                                       # (276, 8, 340)
    p = tmp_path / "cor.nii.gz"
    nib.save(nib.Nifti1Image(cor, np.diag([0.65, 5.0, 0.65, 1.0])), str(p))
    row = {"scan_name": "s", "label": 0, "axi_path": str(p), "cor_path": str(p), "sag_path": str(p)}
    ds = VolumeDataset(pd.DataFrame([row]), target_shape=(128, 128, 8))
    vol = ds._load_volume(str(p), "s", "cor")
    h, w = _extent(vol[:, :, 4])
    assert h / w == pytest.approx(2.0, rel=0.05)                        # wrong zooms would give ~0.3 or ~15
