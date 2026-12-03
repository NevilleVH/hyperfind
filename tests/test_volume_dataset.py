"""VolumeDataset (Model C) works on SwoopDataset rows and synthetic-style rows."""

import numpy as np
import pandas as pd
import pytest

nib = pytest.importorskip("nibabel")

from hyperfind.data.volume_dataset import VolumeDataset


def _save(path, shape=(10, 12, 6), seed=0):
    arr = np.random.default_rng(seed).normal(50, 10, shape).astype(np.float32)
    nib.save(nib.Nifti1Image(arr, np.eye(4)), str(path))


def test_loads_axi_path_and_caches_by_scan_name(tmp_path):
    p = tmp_path / "same_file_name.nii.gz"          # identical file names across scans must not collide
    q = tmp_path / "sub"
    q.mkdir()
    _save(p, seed=1)
    _save(q / "same_file_name.nii.gz", seed=2)
    df = pd.DataFrame([
        {"scan_name": "191_1_3M", "axi_path": str(p), "label": 0},
        {"scan_name": "191_2_3M", "axi_path": str(q / "same_file_name.nii.gz"), "label": 2},
    ])
    cache = tmp_path / "cache"
    ds = VolumeDataset(df, target_shape=(8, 8, 4), cache_dir=cache)

    a, b = ds[0], ds[1]
    assert a["volume"].shape == (1, 8, 8, 4)
    assert a["scan_id"] == "191_1_3M" and int(b["label"]) == 2
    assert not np.allclose(a["volume"].numpy(), b["volume"].numpy())
    assert sorted(f.name for f in cache.iterdir()) == ["191_1_3M_8x8x4.npy", "191_2_3M_8x8x4.npy"]
    np.testing.assert_allclose(ds[0]["volume"].numpy(), a["volume"].numpy())   # cache hit


def test_synthetic_style_row_with_only_scan_path(tmp_path):
    p = tmp_path / "synth_poor_0001.nii.gz"
    _save(p)
    df = pd.DataFrame([
        {"scan_name": np.nan, "axi_path": np.nan, "scan_path": str(p), "label": 2},
    ])
    ds = VolumeDataset(df, target_shape=(8, 8, 4), cache_dir=tmp_path / "c")
    item = ds[0]
    assert item["volume"].shape == (1, 8, 8, 4)
    assert item["scan_id"] == "synth_poor_0001"
    assert (tmp_path / "c" / "synth_poor_0001_8x8x4.npy").exists()


def test_row_without_any_path_raises():
    df = pd.DataFrame([{"scan_name": "x", "label": 0}])
    with pytest.raises(KeyError, match="axi_path"):
        VolumeDataset(df, target_shape=(8, 8, 4))[0]
