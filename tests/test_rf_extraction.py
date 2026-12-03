"""IQM extraction in train_rf: degenerate scans are skipped and labels stay aligned."""

import numpy as np
import pandas as pd
import pytest

nib = pytest.importorskip("nibabel")

from hyperfind.training.train_rf import _extract_one, extract_all


class _FakeDataset:
    """Minimal stand-in exposing the attributes train_rf uses."""

    def __init__(self, df):
        self.df = df

    def __len__(self):
        return len(self.df)

    @property
    def labels(self):
        return self.df["label"].to_numpy()


def _save(path, arr):
    nib.save(nib.Nifti1Image(arr.astype(np.float32), np.eye(4)), str(path))


def _good_volume(seed):
    rng = np.random.default_rng(seed)
    arr = rng.normal(5, 2, (24, 24, 12)).astype(np.float32).clip(0)
    arr[6:18, 6:18, 3:9] += 150.0  # bright "head" so foreground is non-empty
    return arr


@pytest.fixture
def dataset(tmp_path):
    rows = []
    for i, (name, vol, label) in enumerate([
        ("a", _good_volume(0), 0),
        ("blank", np.zeros((24, 24, 12)), 2),   # degenerate
        ("b", _good_volume(1), 1),
        ("c", _good_volume(2), 2),
    ]):
        p = tmp_path / f"{name}.nii.gz"
        _save(p, vol)
        rows.append({"scan_name": name, "axi_path": str(p), "label": label})
    return _FakeDataset(pd.DataFrame(rows))


def test_extract_one_skips_blank_scan(dataset, tmp_path):
    assert _extract_one(1, dataset, tmp_path / "cache") is None


def test_extract_one_returns_finite_features(dataset, tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    feats = _extract_one(0, dataset, cache)
    assert feats is not None and np.isfinite(feats).all()


def test_extract_all_drops_blank_and_keeps_labels_aligned(dataset, tmp_path):
    X, y = extract_all(dataset, tmp_path / "cache", n_jobs=1)
    assert X.shape[0] == 3
    assert y.tolist() == [0, 1, 2]          # blank scan (label 2) removed, order kept
    assert np.isfinite(X).all()


def test_stale_nan_cache_is_recomputed(dataset, tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    n_feat = _extract_one(0, dataset, cache).shape[0]
    np.save(cache / "a_iqm.npy", np.full(n_feat, np.nan, dtype=np.float32))
    feats = _extract_one(0, dataset, cache)
    assert np.isfinite(feats).all()


def test_all_degenerate_raises(tmp_path):
    p = tmp_path / "z.nii.gz"
    _save(p, np.zeros((8, 8, 8)))
    ds = _FakeDataset(pd.DataFrame([{"scan_name": "z", "axi_path": str(p), "label": 0}]))
    with pytest.raises(RuntimeError, match="No usable scans"):
        extract_all(ds, tmp_path / "cache", n_jobs=1)
