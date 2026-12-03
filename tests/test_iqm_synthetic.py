"""
Smoke tests for IQM extraction using synthetic NIfTI volumes.
Run with: pytest tests/test_iqm_synthetic.py -v
"""

import numpy as np
import pytest

from hyperfind.features.iqm import FEATURE_NAMES, extract_iqms


def _make_volume(shape=(64, 64, 20), noise_std=10.0, signal=200.0, seed=0):
    rng = np.random.default_rng(seed)
    arr = np.zeros(shape, dtype=np.float32)
    # Sphere of signal in the centre
    cx, cy, cz = [s // 2 for s in shape]
    r = min(shape) // 3
    for x in range(shape[0]):
        for y in range(shape[1]):
            for z in range(shape[2]):
                if (x - cx)**2 + (y - cy)**2 + (z - cz)**2 < r**2:
                    arr[x, y, z] = signal
    arr += rng.normal(0, noise_std, shape).astype(np.float32)
    arr = np.clip(arr, 0, None)
    return arr


class TestIQMExtraction:

    def test_output_length(self):
        arr = _make_volume()
        feats = extract_iqms(arr)
        assert len(feats) == len(FEATURE_NAMES), (
            f"Expected {len(FEATURE_NAMES)} features, got {len(feats)}"
        )

    def test_output_dtype(self):
        arr = _make_volume()
        feats = extract_iqms(arr)
        assert feats.dtype == np.float32

    def test_no_nans(self):
        arr = _make_volume()
        feats = extract_iqms(arr)
        assert not np.any(np.isnan(feats)), "NaN in features"

    def test_no_infs(self):
        arr = _make_volume()
        feats = extract_iqms(arr)
        assert not np.any(np.isinf(feats)), "Inf in features"

    def test_snr_higher_for_less_noise(self):
        """Higher noise → lower SNR."""
        low_noise  = extract_iqms(_make_volume(noise_std=1.0))
        high_noise = extract_iqms(_make_volume(noise_std=50.0))
        snr_idx = FEATURE_NAMES.index("snr")
        assert low_noise[snr_idx] > high_noise[snr_idx]

    def test_sharpness_higher_for_less_blur(self):
        """
        Sharp volume (no smoothing) should have higher gradient-based sharpness
        than a smoothed volume.
        """
        from scipy.ndimage import gaussian_filter
        sharp = _make_volume()
        blurry = gaussian_filter(sharp, sigma=3).astype(np.float32)
        f_sharp  = extract_iqms(sharp)
        f_blurry = extract_iqms(blurry)
        idx = FEATURE_NAMES.index("sharpness_gradient")
        assert f_sharp[idx] > f_blurry[idx]

    def test_all_zeros_does_not_crash(self):
        arr = np.zeros((32, 32, 10), dtype=np.float32)
        feats = extract_iqms(arr)
        assert len(feats) == len(FEATURE_NAMES)

    def test_all_zeros_is_finite_and_warning_free(self):
        import warnings
        arr = np.zeros((32, 32, 10), dtype=np.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            feats = extract_iqms(arr)
        assert np.isfinite(feats).all(), "degenerate input must not yield NaN/inf"

    def test_constant_nonzero_volume_is_finite(self):
        arr = np.full((32, 32, 10), 50.0, dtype=np.float32)
        assert np.isfinite(extract_iqms(arr)).all()

    def test_is_degenerate(self):
        from hyperfind.features.iqm import is_degenerate
        assert is_degenerate(np.zeros((8, 8, 8), dtype=np.float32))
        assert is_degenerate(np.full((8, 8, 8), 3.0, dtype=np.float32))
        bad = _make_volume()
        bad[0, 0, 0] = np.nan
        assert is_degenerate(bad)
        assert not is_degenerate(_make_volume())

    def test_feature_names_unique(self):
        assert len(FEATURE_NAMES) == len(set(FEATURE_NAMES))
