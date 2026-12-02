"""
Tests for k-space motion corruption.
Run with: pytest tests/test_kspace_corruption.py -v
"""

import numpy as np
import pytest

from hyperfind.data.kspace_corruption import (
    CorruptionConfig,
    _corrupt_intershot,
    _corrupt_intrascan,
    corrupt_volume,
)


def _make_volume(shape=(32, 32, 10), seed=0) -> np.ndarray:
    """Synthetic volume: sphere of signal in noise."""
    rng = np.random.default_rng(seed)
    arr = rng.normal(0, 10, shape).astype(np.float32)
    cx, cy, cz = [s // 2 for s in shape]
    r = min(shape[:2]) // 3
    for x in range(shape[0]):
        for y in range(shape[1]):
            if (x - cx)**2 + (y - cy)**2 < r**2:
                arr[x, y, :] += 200.0
    return np.clip(arr, 0, None)


class TestInterShotCorruption:

    def test_output_shape_preserved(self):
        sl = np.random.rand(32, 32).astype(np.float32) * 200
        rng = np.random.default_rng(0)
        out = _corrupt_intershot(sl, pe_axis=1, corruption_fraction=0.2,
                                 max_shift=4, max_rotation_deg=3.0, rng=rng)
        assert out.shape == sl.shape

    def test_output_is_different(self):
        """Corrupted slice should differ from input."""
        sl = np.ones((32, 32), dtype=np.float32) * 100
        sl[10:22, 10:22] = 200.0
        rng = np.random.default_rng(1)
        out = _corrupt_intershot(sl, pe_axis=1, corruption_fraction=0.3,
                                 max_shift=5, max_rotation_deg=5.0, rng=rng)
        assert not np.allclose(out, sl)

    def test_pe_axis_0(self):
        sl = np.random.rand(32, 48).astype(np.float32) * 150
        rng = np.random.default_rng(2)
        out = _corrupt_intershot(sl, pe_axis=0, corruption_fraction=0.2,
                                 max_shift=3, max_rotation_deg=2.0, rng=rng)
        assert out.shape == sl.shape

    def test_no_nans(self):
        sl = np.random.rand(32, 32).astype(np.float32) * 200
        rng = np.random.default_rng(3)
        out = _corrupt_intershot(sl, pe_axis=1, corruption_fraction=0.2,
                                 max_shift=4, max_rotation_deg=3.0, rng=rng)
        assert not np.any(np.isnan(out))

    def test_non_negative(self):
        """Magnitude reconstruction should be non-negative before clipping."""
        sl = np.abs(np.random.randn(32, 32)).astype(np.float32) * 100
        rng = np.random.default_rng(4)
        out = _corrupt_intershot(sl, pe_axis=1, corruption_fraction=0.2,
                                 max_shift=4, max_rotation_deg=3.0, rng=rng)
        # Magnitude of FFT should be >= 0
        assert np.all(out >= 0)


class TestIntraScanCorruption:

    def test_output_shape_preserved(self):
        sl = np.random.rand(32, 32).astype(np.float32) * 200
        rng = np.random.default_rng(0)
        out = _corrupt_intrascan(sl, pe_axis=1, corruption_fraction=0.3,
                                 drift_max_phase_rad=1.5, rng=rng)
        assert out.shape == sl.shape

    def test_output_is_different(self):
        sl = np.ones((32, 32), dtype=np.float32) * 100
        sl[8:24, 8:24] = 200.0
        rng = np.random.default_rng(1)
        out = _corrupt_intrascan(sl, pe_axis=1, corruption_fraction=0.4,
                                 drift_max_phase_rad=2.0, rng=rng)
        assert not np.allclose(out, sl)

    def test_no_nans(self):
        sl = np.random.rand(32, 32).astype(np.float32) * 150
        rng = np.random.default_rng(2)
        out = _corrupt_intrascan(sl, pe_axis=1, corruption_fraction=0.3,
                                 drift_max_phase_rad=1.5, rng=rng)
        assert not np.any(np.isnan(out))


class TestCorruptVolume:

    def test_shape_preserved_intershot(self):
        arr = _make_volume()
        cfg = CorruptionConfig(corruption_type="inter_shot", seed=0)
        rng = np.random.default_rng(0)
        out = corrupt_volume(arr, cfg, rng)
        assert out.shape == arr.shape

    def test_shape_preserved_intrascan(self):
        arr = _make_volume()
        cfg = CorruptionConfig(corruption_type="intra_scan", seed=0)
        rng = np.random.default_rng(0)
        out = corrupt_volume(arr, cfg, rng)
        assert out.shape == arr.shape

    def test_shape_preserved_both(self):
        arr = _make_volume()
        cfg = CorruptionConfig(corruption_type="both", seed=0)
        rng = np.random.default_rng(0)
        out = corrupt_volume(arr, cfg, rng)
        assert out.shape == arr.shape

    def test_no_nans_in_volume(self):
        arr = _make_volume()
        cfg = CorruptionConfig(corruption_type="both", seed=1)
        rng = np.random.default_rng(1)
        out = corrupt_volume(arr, cfg, rng)
        assert not np.any(np.isnan(out))

    def test_volume_changed(self):
        arr = _make_volume()
        cfg = CorruptionConfig(corruption_type="both",
                               corruption_fraction=0.3, seed=2)
        rng = np.random.default_rng(2)
        out = corrupt_volume(arr, cfg, rng)
        assert not np.allclose(out, arr)

    def test_different_seeds_give_different_results(self):
        arr = _make_volume()
        cfg0 = CorruptionConfig(corruption_type="both", seed=0)
        cfg1 = CorruptionConfig(corruption_type="both", seed=99)
        out0 = corrupt_volume(arr, cfg0, np.random.default_rng(0))
        out1 = corrupt_volume(arr, cfg1, np.random.default_rng(99))
        assert not np.allclose(out0, out1)

    def test_higher_corruption_fraction_changes_more(self):
        """More corrupted lines → larger mean absolute difference from original."""
        arr = _make_volume(seed=5)
        cfg_lo = CorruptionConfig(corruption_type="inter_shot",
                                  corruption_fraction=0.05, seed=0)
        cfg_hi = CorruptionConfig(corruption_type="inter_shot",
                                  corruption_fraction=0.50, seed=0)
        diff_lo = np.mean(np.abs(corrupt_volume(arr, cfg_lo, np.random.default_rng(0)) - arr))
        diff_hi = np.mean(np.abs(corrupt_volume(arr, cfg_hi, np.random.default_rng(0)) - arr))
        assert diff_hi > diff_lo
