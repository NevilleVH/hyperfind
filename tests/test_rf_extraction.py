"""Per-plane IQM extraction in train_rf: degenerate planes are masked and labels stay aligned."""

import numpy as np
import pandas as pd
import pytest

nib = pytest.importorskip("nibabel")

from hyperfind.features.iqm import FEATURE_NAMES, extract_iqms
from hyperfind.models.rf_planes import IGNORE, PLANES
from hyperfind.data.plane_labels import plane_labels
from hyperfind.training.train_rf import _extract_plane, extract_planes

# native layouts: the through-plane (thin) axis is 2 (axi), 1 (cor), 0 (sag)
LAYOUT = {"axi": (24, 24, 12), "cor": (24, 12, 24), "sag": (12, 24, 24)}
AXIS = {"axi": 2, "cor": 1, "sag": 0}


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


def _head(seed):
    """Axial-layout volume with a bright 'head' so the foreground is non-empty."""
    rng = np.random.default_rng(seed)
    arr = rng.normal(5, 2, LAYOUT["axi"]).astype(np.float32).clip(0)
    arr[6:18, 6:18, 3:9] += 150.0
    return arr


def _row(tmp_path, name, label, seed=0, blank_planes=(), **plane_labels):
    row = {"scan_name": name, "label": label}
    for plane in PLANES:
        vol = np.moveaxis(_head(seed), 2, AXIS[plane])           # same head, native layout
        if plane in blank_planes:
            vol = np.zeros_like(vol)
        p = tmp_path / f"{name}_{plane}.nii.gz"
        _save(p, vol)
        row[f"{plane}_path"] = str(p)
    row.update({f"label_{k}": v for k, v in plane_labels.items()})
    return row


@pytest.fixture
def dataset(tmp_path):
    return _FakeDataset(pd.DataFrame([
        _row(tmp_path, "a", 0, seed=0, axi=0, cor=0, sag=0),
        _row(tmp_path, "blank", 2, blank_planes=PLANES),              # no usable plane
        _row(tmp_path, "b", 1, seed=1, axi=0, cor=1, sag=0),
        _row(tmp_path, "c", 2, seed=2, blank_planes=("cor",), axi=0, cor=2, sag=2),  # one bad plane
    ]))


# ── planes are put in the same layout before IQMs ─────────────────────────────

@pytest.mark.parametrize("plane", PLANES)
def test_iqms_of_a_native_plane_match_the_axial_layout(tmp_path, plane):
    ds = _FakeDataset(pd.DataFrame([_row(tmp_path, "a", 0, seed=3)]))
    cache = tmp_path / "cache"
    cache.mkdir()
    got = _extract_plane(0, ds, plane, cache)
    expected = extract_iqms(_head(3))                                # axial layout, thin axis last
    np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-5)


def test_wrong_layout_would_differ(tmp_path):
    """Sanity check of the test above: not moving the slice axis changes the IQMs."""
    vol = np.moveaxis(_head(3), 2, 0)
    assert not np.allclose(extract_iqms(vol), extract_iqms(_head(3)), rtol=1e-3)


# ── extraction, masking, alignment ────────────────────────────────────────────

def test_blank_plane_is_masked_and_blank_scan_dropped(dataset, tmp_path):
    f = extract_planes(dataset, tmp_path / "cache", n_jobs=1)
    assert f.names == ["a", "b", "c"]                                 # 'blank' (no usable plane) removed
    assert f.F.shape == (3, 3, len(FEATURE_NAMES)) and np.isfinite(f.F).all()
    assert f.valid.tolist() == [[True, True, True], [True, True, True], [True, False, True]]
    assert f.y.tolist() == [0, 1, 2]
    assert f.planes.tolist() == [[0, 0, 0], [0, 1, 0], [0, 2, 2]]      # labels follow their scans
    assert (f.F[2, 1] == 0).all()                                      # masked plane left as zeros


def test_complete_keeps_only_fully_usable_scans(dataset, tmp_path):
    f = extract_planes(dataset, tmp_path / "cache", n_jobs=1).complete()
    assert f.names == ["a", "b"] and f.valid.all()


def test_stale_nan_cache_is_recomputed(dataset, tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    np.save(cache / "a_iqm.npy", np.full(len(FEATURE_NAMES), np.nan, dtype=np.float32))
    assert np.isfinite(_extract_plane(0, dataset, "axi", cache)).all()


def test_axial_cache_name_is_unchanged_and_other_planes_are_separate(dataset, tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    for plane in PLANES:
        _extract_plane(0, dataset, plane, cache)
    assert sorted(p.name for p in cache.iterdir()) == ["a_cor_iqm.npy", "a_iqm.npy", "a_sag_iqm.npy"]


def test_all_degenerate_raises(tmp_path):
    ds = _FakeDataset(pd.DataFrame([_row(tmp_path, "z", 0, blank_planes=PLANES)]))
    with pytest.raises(RuntimeError, match="No usable scans"):
        extract_planes(ds, tmp_path / "cache", n_jobs=1)


# ── per-plane labels ──────────────────────────────────────────────────────────

def test_missing_plane_labels_are_inferred_only_for_good_scans():
    df = pd.DataFrame({"label": [0, 2, 1], "label_axi": [IGNORE, IGNORE, 0],
                       "label_cor": [IGNORE, IGNORE, 1], "label_sag": [IGNORE, IGNORE, 0]})
    out = plane_labels(df, df["label"].to_numpy())
    assert out.tolist() == [[0, 0, 0], [IGNORE, IGNORE, IGNORE], [0, 1, 0]]


def test_no_plane_label_columns_at_all():
    df = pd.DataFrame({"label": [0, 2]})
    out = plane_labels(df, df["label"].to_numpy())
    assert out.tolist() == [[0, 0, 0], [IGNORE, IGNORE, IGNORE]]
