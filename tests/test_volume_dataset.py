"""VolumeDataset (Model C): three native planes per scan, aligned labels, per-plane caching."""

import numpy as np
import pandas as pd
import pytest
import torch

nib = pytest.importorskip("nibabel")

from hyperfind.data.slice_dataset import DEFAULT_SLICE_AXES
from hyperfind.data.swoop_dataset import IGNORE_LABEL
from hyperfind.data.volume_dataset import VolumeDataset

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
        "191_1_3M_8x8x4.npy", "191_1_3M_cor_8x8x4.npy", "191_1_3M_sag_8x8x4.npy"]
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


# ── cache precision ───────────────────────────────────────────────────────────

def _cache_files(d):
    return sorted(p.name for p in d.glob("*.npy"))


def test_float16_cache_is_smaller_tagged_and_gives_identical_values_on_every_read(tmp_path):
    df = pd.DataFrame([_row(tmp_path, "a", 0, seed=1)])
    c32, c16 = tmp_path / "c32", tmp_path / "c16"
    first = VolumeDataset(df, target_shape=(8, 8, 4), cache_dir=c16, cache_dtype="float16")[0]["volume"]
    again = VolumeDataset(df, target_shape=(8, 8, 4), cache_dir=c16, cache_dtype="float16")[0]["volume"]
    exact = VolumeDataset(df, target_shape=(8, 8, 4), cache_dir=c32)[0]["volume"]
    assert first.dtype == torch.float32 and torch.equal(first, again)       # same on the first read and from the cache
    assert torch.allclose(first, exact, atol=3e-4)                          # [0, 1] values: float16 rounding only
    assert all(n.endswith("_f16.npy") for n in _cache_files(c16)) and len(_cache_files(c16)) == 3
    assert not any("_f16" in n for n in _cache_files(c32))
    f16, f32 = c16 / _cache_files(c16)[0], c32 / _cache_files(c32)[0]
    assert np.load(f16).dtype == np.float16 and f16.stat().st_size < f32.stat().st_size


def test_float16_and_float32_caches_do_not_mix_in_one_directory(tmp_path):
    df = pd.DataFrame([_row(tmp_path, "a", 0, seed=1)])
    VolumeDataset(df, target_shape=(8, 8, 4), cache_dir=tmp_path / "c")[0]
    VolumeDataset(df, target_shape=(8, 8, 4), cache_dir=tmp_path / "c", cache_dtype="float16")[0]
    assert len(_cache_files(tmp_path / "c")) == 6


def test_unknown_cache_dtype_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="cache_dtype"):
        VolumeDataset(pd.DataFrame([_row(tmp_path, "a", 0)]), target_shape=(8, 8, 4), cache_dtype="float64")
