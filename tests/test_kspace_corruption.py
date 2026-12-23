"""3-D k-space motion corruption (hyperfind/data/kspace_corruption.py)."""

import numpy as np
import pytest

from hyperfind.data.kspace_corruption import (
    CorruptionConfig,
    _line_states,
    _moved_copy,
    corrupt_volume,
    resolve_pe_axis,
)


def _volume(shape=(32, 32, 10), seed=0) -> np.ndarray:
    """Bright ellipsoid in mild noise."""
    rng = np.random.default_rng(seed)
    g = np.indices(shape)
    c = [s / 2 for s in shape]
    r = sum(((g[i] - c[i]) / (shape[i] * 0.3)) ** 2 for i in range(3))
    return (np.exp(-r) * 200 + np.abs(rng.normal(0, 3, shape))).astype(np.float32)


def _cfg(**kw):
    return CorruptionConfig(**{"corruption_type": "inter_shot", "phase_encode_axis": 1, **kw})


# ── config ────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("kw", [
    {"corruption_type": "bogus"}, {"line_order": "zigzag"}, {"corruption_fraction": 0.0},
    {"corruption_fraction": 1.5}, {"n_motion_states": 0}, {"phase_encode_axis": 3},
])
def test_invalid_config_raises(kw):
    with pytest.raises(ValueError):
        CorruptionConfig(**kw)


# ── PE axis ───────────────────────────────────────────────────────────────────

def test_random_pe_axis_is_always_in_plane_and_varies():
    rng = np.random.default_rng(0)
    for slice_axis in (0, 1, 2):
        axes = {resolve_pe_axis("random", slice_axis, rng) for _ in range(60)}
        assert axes == {a for a in range(3) if a != slice_axis}


def test_explicit_pe_axis_is_respected_even_through_plane():
    assert resolve_pe_axis(2, 2, np.random.default_rng(0)) == 2


# ── line selection ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("order", ["random", "sequential"])
def test_centre_lines_are_never_corrupted(order):
    cfg = _cfg(line_order=order, corruption_fraction=0.9, centre_fraction=0.05)
    n = 100
    for seed in range(20):
        st = _line_states(n, cfg, np.random.default_rng(seed))
        n_centre = int(np.ceil(n * 0.05))
        assert (st[n // 2 - n_centre: n // 2 + n_centre] == 0).all()


def test_random_lines_hit_requested_fraction_and_states():
    cfg = _cfg(corruption_fraction=0.25, n_motion_states=3)
    st = _line_states(200, cfg, np.random.default_rng(1))
    assert (st > 0).sum() == 50
    assert set(np.unique(st)) <= {0, 1, 2, 3} and len(set(st[st > 0])) > 1


def test_sequential_lines_form_one_contiguous_block():
    cfg = _cfg(line_order="sequential", corruption_fraction=0.2, centre_fraction=0.0, n_motion_states=2)
    st = _line_states(100, cfg, np.random.default_rng(3))
    nz = np.flatnonzero(st)
    assert len(nz) == 20 and nz[-1] - nz[0] == 19
    assert (np.diff(st[nz]) >= 0).all()                 # the state only advances during the block


# ── motion ────────────────────────────────────────────────────────────────────

def test_moved_copy_moves_the_object_in_plane_only():
    arr = np.zeros((40, 40, 6), dtype=np.float32)
    arr[18:22, 18:22, :] = 1.0
    moved = _moved_copy(arr, 2, (2.0, 2.0, 5.0), max_shift_mm=8.0, max_rotation_deg=0.0,
                        rng=np.random.default_rng(0))
    assert not np.allclose(moved, arr)
    # a pure in-plane move: every slice is moved identically (no through-plane change)
    assert all(np.allclose(moved[:, :, 0], moved[:, :, z]) for z in range(6))
    com = lambda a: np.array([(a[:, :, 0].sum(axis=1) * np.arange(40)).sum(),
                              (a[:, :, 0].sum(axis=0) * np.arange(40)).sum()]) / a[:, :, 0].sum()
    shift_vox = np.abs(com(moved) - com(arr))
    assert 1.5 <= shift_vox.max() <= 4.5               # 4-8 mm at 2 mm voxels, per axis


def test_shift_is_converted_from_mm_using_voxel_size():
    arr = np.zeros((40, 40, 4), dtype=np.float32)
    arr[18:22, 18:22, :] = 1.0
    small = _moved_copy(arr, 2, (1.0, 1.0, 5.0), 6.0, 0.0, np.random.default_rng(5))
    large = _moved_copy(arr, 2, (3.0, 3.0, 5.0), 6.0, 0.0, np.random.default_rng(5))
    # same random draw: with 3x larger voxels the shift in voxels is 3x smaller
    d = lambda m: np.abs(m[:, :, 0] - arr[:, :, 0]).sum()
    assert d(large) < d(small)


# ── volume level ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("ctype", ["inter_shot", "intra_scan", "both"])
@pytest.mark.parametrize("slice_axis,shape", [(2, (32, 28, 10)), (1, (32, 10, 28)), (0, (10, 32, 28))])
def test_shape_changes_finite_nonnegative(ctype, slice_axis, shape):
    arr = _volume(shape)
    out = corrupt_volume(arr, _cfg(corruption_type=ctype, phase_encode_axis="random"),
                         np.random.default_rng(0), slice_axis=slice_axis)
    assert out.shape == arr.shape and out.dtype == np.float32
    assert np.isfinite(out).all() and out.min() >= 0
    assert not np.allclose(out, arr)


def test_input_is_not_modified():
    arr = _volume()
    before = arr.copy()
    corrupt_volume(arr, _cfg(corruption_type="both"), np.random.default_rng(0))
    np.testing.assert_array_equal(arr, before)


def test_same_seed_same_result_different_seed_different_result():
    arr = _volume()
    a = corrupt_volume(arr, _cfg(), np.random.default_rng(1))
    b = corrupt_volume(arr, _cfg(), np.random.default_rng(1))
    c = corrupt_volume(arr, _cfg(), np.random.default_rng(2))
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c)


@pytest.mark.parametrize("pe", [0, 1])
def test_ghosting_is_along_the_phase_encode_axis(pe):
    """Corrupted PE lines put energy away from the object along the PE axis only."""
    arr = np.zeros((64, 64, 8), dtype=np.float32)
    arr[26:38, 26:38, :] = 100.0
    cfg = CorruptionConfig(corruption_type="inter_shot", phase_encode_axis=pe,
                           corruption_fraction=0.4, max_shift_mm=4.0,
                           max_rotation_deg=0.0, n_motion_states=1)
    out = corrupt_volume(arr, cfg, np.random.default_rng(0), zooms=(1.0, 1.0, 5.0))
    diff = np.abs(out - arr)[:, :, 0]
    far = np.ones(64, dtype=bool)
    far[14:50] = False                                   # well outside the object and its shift
    along_pe = diff[far, :].sum() if pe == 0 else diff[:, far].sum()
    across_pe = diff[:, far].sum() if pe == 0 else diff[far, :].sum()
    assert along_pe > 100 * max(across_pe, 1e-6)


def test_more_corrupted_lines_change_more():
    arr = _volume()
    d = lambda f: np.abs(corrupt_volume(arr, _cfg(corruption_fraction=f), np.random.default_rng(0)) - arr).mean()
    assert d(0.4) > d(0.05)


def test_centre_of_kspace_is_preserved_keeps_overall_intensity():
    arr = _volume()
    out = corrupt_volume(arr, _cfg(corruption_fraction=0.5), np.random.default_rng(0))
    assert abs(out.mean() - arr.mean()) / arr.mean() < 0.1


def test_non_3d_input_rejected():
    with pytest.raises(ValueError, match="3-D"):
        corrupt_volume(np.zeros((8, 8)), _cfg(), np.random.default_rng(0))


# ── zero mask ─────────────────────────────────────────────────────────────────

def _padded_volume():
    vol = _volume()
    vol[:, :6, :] = 0.0                      # zero-padded block, as in real exports
    vol[:2, :, :] = 0.0
    return vol


def test_zero_regions_are_filled_by_default():
    vol = _padded_volume()
    out = corrupt_volume(vol, _cfg(seed=1), np.random.default_rng(1))
    assert (out[vol == 0] > 0).any()


def test_restore_zero_mask_keeps_exact_zeros_and_changes_the_rest():
    vol = _padded_volume()
    plain = corrupt_volume(vol, _cfg(seed=1), np.random.default_rng(1))
    kept = corrupt_volume(vol, _cfg(seed=1, restore_zero_mask=True), np.random.default_rng(1))
    assert (kept[vol == 0] == 0).all()
    assert np.array_equal(kept[vol != 0], plain[vol != 0])   # only the zero voxels differ
    assert not np.allclose(kept, vol)                        # still corrupted


# ── severity ranges ───────────────────────────────────────────────────────────

def test_range_is_stored_as_a_tuple_and_a_number_stays_a_number():
    c = _cfg(corruption_fraction=[0.2, 0.6], centre_fraction=[0.0, 0.04])
    assert c.corruption_fraction == (0.2, 0.6) and c.centre_fraction == (0.0, 0.04)
    d = _cfg(corruption_fraction=0.3, centre_fraction=0)
    assert d.corruption_fraction == 0.3 and d.centre_fraction == 0.0


@pytest.mark.parametrize("kw", [
    {"corruption_fraction": [0.6, 0.2]}, {"corruption_fraction": [0.0, 0.5]}, {"corruption_fraction": [0.2, 1.2]},
    {"corruption_fraction": [0.2]}, {"corruption_fraction": [0.1, 0.2, 0.3]},
    {"centre_fraction": [0.0, 0.7]}, {"centre_fraction": -0.1},
])
def test_invalid_severity_ranges_raise(kw):
    with pytest.raises(ValueError):
        _cfg(**kw)


def test_draw_severity_stays_in_range_and_varies_between_volumes():
    from hyperfind.data.kspace_corruption import draw_severity
    cfg = _cfg(corruption_fraction=[0.2, 0.6], centre_fraction=[0.0, 0.04])
    rng = np.random.default_rng(0)
    drawn = [draw_severity(cfg, rng) for _ in range(50)]
    assert all(0.2 <= d.corruption_fraction <= 0.6 and 0.0 <= d.centre_fraction <= 0.04 for d in drawn)
    assert len({d.corruption_fraction for d in drawn}) > 40
    assert all(isinstance(d.corruption_fraction, float) for d in drawn)


def test_fixed_severity_consumes_no_random_numbers_so_old_settings_reproduce():
    from hyperfind.data.kspace_corruption import draw_severity
    rng = np.random.default_rng(3)
    before = rng.bit_generator.state
    assert draw_severity(_cfg(), rng) is not None
    assert rng.bit_generator.state == before


def test_degenerate_range_draws_that_value():
    from hyperfind.data.kspace_corruption import draw_severity
    d = draw_severity(_cfg(corruption_fraction=[0.3, 0.3]), np.random.default_rng(1))
    assert d.corruption_fraction == pytest.approx(0.3)


def test_ranged_severity_changes_how_much_each_volume_is_corrupted():
    vol = _volume()
    cfg = _cfg(corruption_fraction=[0.05, 0.9], centre_fraction=0.0)
    rng = np.random.default_rng(0)
    errs = [float(np.abs(corrupt_volume(vol, cfg, rng) - vol).mean()) for _ in range(12)]
    assert max(errs) > 1.5 * min(errs)                       # a spread, not one severity


def test_a_ranged_run_is_reproducible_from_its_seed():
    vol = _volume()
    cfg = _cfg(corruption_fraction=[0.1, 0.6])
    a = corrupt_volume(vol, cfg, np.random.default_rng(5))
    b = corrupt_volume(vol, cfg, np.random.default_rng(5))
    assert np.array_equal(a, b)


# ── interpolation of the moved copies ─────────────────────────────────────────

def _noise_volume(seed=0):
    return np.random.default_rng(seed).normal(0, 1, (64, 64, 8))


def _inner_std(x):
    return float(x[8:-8, 8:-8].std())


def test_default_interpolation_is_the_original_two_pass_linear():
    from scipy import ndimage
    vol = _volume().astype(np.float64)
    got = _moved_copy(vol, 2, (1.0, 1.0, 5.0), 3.0, 4.0, np.random.default_rng(7))
    rng = np.random.default_rng(7)
    angle = rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 1.0) * 4.0
    shift = [0.0, 0.0, 0.0]
    for ax in (0, 1):
        shift[ax] = rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 1.0) * 3.0
    want = ndimage.shift(ndimage.rotate(vol, angle, axes=(0, 1), reshape=False, order=1, mode="constant"),
                         shift, order=1, mode="constant")
    assert np.array_equal(got, want)
    assert np.array_equal(got, _moved_copy(vol, 2, (1.0, 1.0, 5.0), 3.0, 4.0, np.random.default_rng(7), "linear"))


def test_fourier_shift_is_exact_for_whole_voxels_and_drops_what_leaves_the_volume():
    from hyperfind.data.kspace_corruption import _fourier_shift
    vol = _noise_volume()
    out = _fourier_shift(vol, [3.0, -2.0, 0.0])
    assert np.allclose(out[3:, :-2], vol[:-3, 2:], atol=1e-9)       # moved, nothing wrapped round
    assert np.allclose(out[:3], 0, atol=1e-9) and np.allclose(out[:, -2:], 0, atol=1e-9)
    assert np.array_equal(_fourier_shift(vol, [0, 0, 0]), vol)


def test_interpolation_modes_keep_more_of_the_noise_in_the_order_linear_cubic_fourier():
    vol = _noise_volume()
    ratios = {}
    for mode in ("linear", "cubic", "fourier"):
        # fixed small movement: same draw every time because the rng is re-seeded
        moved = _moved_copy(vol, 2, (1.0, 1.0, 5.0), 0.5, 0.3, np.random.default_rng(3), mode)
        ratios[mode] = _inner_std(moved) / _inner_std(vol)
    assert ratios["linear"] + 0.1 < ratios["cubic"] < ratios["fourier"]
    assert ratios["linear"] < 0.75 and ratios["fourier"] > 0.93      # the rotation still costs a little (one cubic pass)


def test_fourier_translation_only_keeps_the_noise():
    from hyperfind.data.kspace_corruption import _fourier_shift
    vol = _noise_volume()
    assert _inner_std(_fourier_shift(vol, [0.4, -0.3, 0.0])) / _inner_std(vol) > 0.98


@pytest.mark.parametrize("mode", ["linear", "cubic", "fourier"])
def test_every_interpolation_gives_a_finite_corrupted_volume_with_the_same_shape(mode):
    vol = _volume()
    out = corrupt_volume(vol, _cfg(seed=2, interpolation=mode), np.random.default_rng(2))
    assert out.shape == vol.shape and np.isfinite(out).all() and (out >= 0).all()
    assert np.abs(out - vol).mean() > 0


def test_cubic_rotation_matches_scipy_rotate():
    from scipy import ndimage
    from hyperfind.data.kspace_corruption import _rigid_resample
    vol = ndimage.gaussian_filter(np.pad(np.ones((16, 20, 4)), 12), 2)
    want = ndimage.rotate(vol, 7.0, axes=(0, 1), reshape=False, order=3, mode="constant")
    assert np.allclose(_rigid_resample(vol, 0, 1, 7.0, [0, 0, 0]), want, atol=1e-9)


def test_unknown_interpolation_is_rejected():
    with pytest.raises(ValueError, match="interpolation"):
        _cfg(interpolation="nearest")
