"""Field-of-view truncation (hyperfind/data/fov_corruption.py)."""

import nibabel as nib
import numpy as np
import pytest

from hyperfind.data.fov_corruption import (
    FovConfig, array_axis, generate_fov_poor, head_extent, shift_with_zero_fill, truncate_fov)


def _head(shape=(40, 50, 30)):
    g = np.indices(shape)
    c = [s / 2 for s in shape]
    r = sum(((g[i] - c[i]) / (s * 0.25)) ** 2 for i, s in enumerate(shape))
    return (np.exp(-r) * 200).astype(np.float32)


def _head_voxels(a, thr=0.2):
    return int((a > thr * 200).sum())


# ── config ────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("kw", [
    {"cut_fraction": (0.0, 0.2)}, {"cut_fraction": (0.3, 0.1)}, {"cut_fraction": (0.1, 1.0)}, {"cut_fraction": (0.1,)},
    {"axes": ()}, {"axes": ("X",)}, {"head_threshold": 0.0}, {"head_threshold": 1.0}, {"n_synthetic": 0},
])
def test_invalid_config_raises(kw):
    with pytest.raises(ValueError):
        FovConfig(**kw)


def test_lists_from_yaml_are_accepted():
    cfg = FovConfig(cut_fraction=[0.1, 0.3], axes=["SI"])
    assert cfg.cut_fraction == (0.1, 0.3) and cfg.axes == ("SI",)


# ── anatomical axes from the affine ──────────────────────────────────────────

@pytest.mark.parametrize("codes, anat, expected", [
    (("R", "A", "S"), "SI", 2), (("L", "P", "I"), "SI", 2), (("R", "S", "A"), "SI", 1),
    (("A", "R", "I"), "LR", 1), (("S", "L", "P"), "AP", 2),
])
def test_array_axis_follows_the_orientation_codes(codes, anat, expected):
    assert array_axis(codes, anat) == expected


# ── shifting ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("shift", [0, 3, -3, 100, -100])
def test_shift_moves_content_and_zero_fills(shift):
    a = np.arange(1, 11, dtype=np.float32).reshape(10, 1, 1) * np.ones((10, 2, 2), np.float32)
    out = shift_with_zero_fill(a, 0, shift)
    assert out.shape == a.shape
    if abs(shift) >= 10:
        assert not out.any()
    elif shift > 0:
        assert (out[:shift] == 0).all() and np.array_equal(out[shift:], a[:10 - shift])
    elif shift < 0:
        assert (out[shift:] == 0).all() and np.array_equal(out[:10 + shift], a[-shift:])


def test_head_extent_finds_the_head():
    lo, hi = head_extent(_head(), 2, 0.2)
    assert 0 < lo < 15 < hi < 29


def test_blank_volume_is_an_error():
    with pytest.raises(ValueError, match="blank"):
        head_extent(np.zeros((8, 8, 8), np.float32), 0, 0.2)


# ── truncation ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("seed", range(12))
def test_part_of_the_head_leaves_the_volume_and_the_rest_touches_the_edge(seed):
    v = _head()
    cfg = FovConfig(cut_fraction=(0.1, 0.3))
    out, info = truncate_fov(v, ("R", "A", "S"), cfg, np.random.default_rng(seed))
    axis = {"LR": 0, "AP": 1, "SI": 2}[info["axis"]]
    assert out.shape == v.shape and out.dtype == np.float32
    assert 0.1 - 0.05 <= info["cut_fraction"] <= 0.3 + 0.05         # rounding to whole voxels
    lost = 1 - _head_voxels(out) / _head_voxels(v)
    assert 0.02 < lost < 0.6                                        # a section of the head is gone
    lo, hi = head_extent(out, axis, 0.2)
    assert (lo == 0) if info["sign"] < 0 else (hi == v.shape[axis] - 1)
    assert out.min() >= 0


def test_shift_axis_is_restricted_to_the_configured_directions():
    for seed in range(10):
        _, info = truncate_fov(_head(), ("R", "A", "S"), FovConfig(axes=("SI",)), np.random.default_rng(seed))
        assert info["axis"] == "SI"


def test_si_means_head_to_foot_in_any_orientation():
    v = _head()
    # same volume stored with S on array axis 0: cutting along SI must now shift axis 0
    out, info = truncate_fov(v, ("S", "R", "A"), FovConfig(axes=("SI",)), np.random.default_rng(1))
    lo, hi = head_extent(out, 0, 0.2)
    assert info["axis"] == "SI" and (lo == 0 or hi == v.shape[0] - 1)      # the head touches an edge of axis 0
    assert head_extent(out, 1, 0.2) == head_extent(v, 1, 0.2)             # the other axes are untouched


def test_same_seed_same_result_and_input_untouched():
    v = _head(); v0 = v.copy()
    a, ia = truncate_fov(v, ("R", "A", "S"), FovConfig(), np.random.default_rng(3))
    b, ib = truncate_fov(v, ("R", "A", "S"), FovConfig(), np.random.default_rng(3))
    assert np.array_equal(a, b) and ia == ib and np.array_equal(v, v0)


def test_non_3d_input_rejected():
    with pytest.raises(ValueError):
        truncate_fov(np.zeros((4, 4)), ("R", "A", "S"), FovConfig(), np.random.default_rng(0))


# ── files ─────────────────────────────────────────────────────────────────────

def test_generate_writes_named_files_with_the_source_geometry(tmp_path):
    img = nib.Nifti1Image(_head(), np.diag([2.0, 2.0, 5.0, 1.0]))
    out = generate_fov_poor(img, FovConfig(n_synthetic=2, seed=5), tmp_path, "191_1_3M", tag="-cor")
    assert [p.name for p, _ in out] == ["191_1_3M_synth-poor-fov-cor_001.nii.gz", "191_1_3M_synth-poor-fov-cor_002.nii.gz"]
    for p, info in out:
        back = nib.load(p)
        assert back.shape == img.shape and np.allclose(back.affine, img.affine)
        assert info["axis"] in ("LR", "AP", "SI")
    a, b = (np.asarray(nib.load(p).dataobj) for p, _ in out)
    assert not np.array_equal(a, b)                                   # each copy is different
