"""
Image Quality Metrics (IQMs) for ultra-low field (64 mT) T2w MRI.

These are hand-crafted features that capture the signal, noise, contrast,
and artefact characteristics relevant to motion degradation.  They serve
as the input feature vector for the Random Forest model (Model A).

Feature groups
--------------
1. Signal / noise
   SNR, tSNR (temporal, if >1 volume), CNR (WM/GM proxy via Otsu)
2. Sharpness / blur
   Gradient magnitude mean, Laplacian variance, edge density
3. Motion proxy
   Ghost-to-signal ratio (GSR) in phase-encode direction
   Coefficient of variation across slices
4. Intensity distribution
   Entropy, kurtosis, skewness, percentile spread (p5–p95)
5. Spatial / structural
   Foreground fraction, mean foreground intensity, background std

All features are computed on a 3-D NIfTI array (float32, orientation-
agnostic).  No registration or brain mask is required (robust to
pathological brains and very young infants).

Reference feature naming follows MRIQC conventions where applicable
(Esteban et al., 2017, doi:10.1371/journal.pone.0184661).
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
from scipy import ndimage, stats

logger = logging.getLogger(__name__)

# ── helpers ───────────────────────────────────────────────────────────────────

def _foreground_mask(arr: np.ndarray, percentile: float = 15.0) -> np.ndarray:
    """
    Simple percentile-based foreground mask.
    Returns boolean array; True = foreground voxel.
    """
    threshold = np.percentile(arr, percentile)
    return arr > threshold


def _background_mask(arr: np.ndarray, percentile: float = 5.0) -> np.ndarray:
    """Background = very low intensity voxels."""
    threshold = np.percentile(arr, percentile)
    return arr <= threshold


# ── individual IQMs ───────────────────────────────────────────────────────────

def snr(arr: np.ndarray, fg_mask: np.ndarray) -> float:
    """
    Signal-to-noise ratio: mean(foreground) / std(background).
    Background std estimated from corner voxels (avoids anatomy).
    """
    # Use 8 corners (10% of each dim) as background estimate
    d = [max(1, s // 10) for s in arr.shape]
    corners = np.concatenate([
        arr[:d[0], :d[1], :d[2]].ravel(),
        arr[-d[0]:, :d[1], :d[2]].ravel(),
        arr[:d[0], -d[1]:, :d[2]].ravel(),
        arr[:d[0], :d[1], -d[2]:].ravel(),
        arr[-d[0]:, -d[1]:, :d[2]].ravel(),
        arr[-d[0]:, :d[1], -d[2]:].ravel(),
        arr[:d[0], -d[1]:, -d[2]:].ravel(),
        arr[-d[0]:, -d[1]:, -d[2]:].ravel(),
    ])
    if not fg_mask.any():
        return 0.0
    bg_std = np.std(corners) + 1e-9
    return float(np.mean(arr[fg_mask]) / bg_std)


def cnr(arr: np.ndarray) -> float:
    """
    Contrast-to-noise ratio via two-class Otsu split of foreground.
    Approximates WM-like (bright) vs GM-like (less bright) contrast.
    """
    from skimage.filters import threshold_otsu  # type: ignore
    fg = arr[arr > np.percentile(arr, 15)]
    if fg.size < 10:
        return 0.0
    try:
        t = threshold_otsu(fg)
    except Exception:
        return 0.0
    hi = fg[fg >= t]
    lo = fg[fg < t]
    if lo.size == 0 or hi.size == 0:
        return 0.0
    pooled_std = np.sqrt((np.var(hi) + np.var(lo)) / 2) + 1e-9
    return float((np.mean(hi) - np.mean(lo)) / pooled_std)


def sharpness_gradient(arr: np.ndarray) -> float:
    """Mean gradient magnitude — blurry images have lower values."""
    gx = ndimage.sobel(arr, axis=0)
    gy = ndimage.sobel(arr, axis=1)
    gz = ndimage.sobel(arr, axis=2)
    grad_mag = np.sqrt(gx**2 + gy**2 + gz**2)
    return float(np.mean(grad_mag))


def sharpness_laplacian(arr: np.ndarray) -> float:
    """Variance of Laplacian — higher = sharper."""
    lap = ndimage.laplace(arr)
    return float(np.var(lap))


def edge_density(arr: np.ndarray, threshold_frac: float = 0.1) -> float:
    """Fraction of voxels with gradient magnitude above threshold_frac * max."""
    gx = ndimage.sobel(arr, axis=0)
    gy = ndimage.sobel(arr, axis=1)
    gz = ndimage.sobel(arr, axis=2)
    grad_mag = np.sqrt(gx**2 + gy**2 + gz**2)
    threshold = threshold_frac * grad_mag.max() + 1e-9
    return float(np.mean(grad_mag > threshold))


def ghost_to_signal_ratio(arr: np.ndarray, phase_axis: int = 1) -> float:
    """
    Ghost-to-signal ratio (GSR) in the phase-encode direction.
    Ghosts appear as shifted copies of the object — a hallmark of motion
    during EPI/fast sequences.  For non-EPI sequences this still captures
    ringing and ghosting artefacts.
    """
    # Sum along the other two spatial axes to get a 1-D profile
    other_axes = tuple(i for i in range(arr.ndim) if i != phase_axis)
    profile = np.mean(arr, axis=other_axes)
    n = len(profile)
    half = n // 2
    # Ghost region = opposite half of k-space centre
    signal_region = profile[half // 2: half // 2 + half // 2]
    ghost_region  = profile[: half // 4]
    signal = np.mean(np.abs(signal_region)) + 1e-9
    ghost  = np.mean(np.abs(ghost_region))
    return float(ghost / signal)


def slice_variation(arr: np.ndarray) -> float:
    """
    Coefficient of variation of mean slice intensity across the z-axis.
    Motion between slices causes abrupt intensity shifts.
    """
    slice_means = np.array([arr[:, :, z].mean() for z in range(arr.shape[2])], dtype=np.float32)
    slice_means = np.nan_to_num(slice_means, nan=0.0)
    return float(np.std(slice_means) / (np.mean(slice_means) + 1e-9))


def intensity_entropy(arr: np.ndarray, n_bins: int = 256) -> float:
    """Shannon entropy of the intensity histogram (normalised)."""
    hist, _ = np.histogram(arr, bins=n_bins, density=True)
    hist = hist[hist > 0]
    return float(-np.sum(hist * np.log2(hist + 1e-12)) / np.log2(n_bins))


def foreground_fraction(fg_mask: np.ndarray) -> float:
    return float(fg_mask.mean())


def background_std(arr: np.ndarray, bg_mask: np.ndarray) -> float:
    if bg_mask.sum() == 0:
        return 0.0
    return float(np.std(arr[bg_mask]))


# ── main feature extraction function ─────────────────────────────────────────

FEATURE_NAMES = [
    "snr",
    "cnr",
    "sharpness_gradient",
    "sharpness_laplacian",
    "edge_density",
    "ghost_to_signal_ratio_ax0",
    "ghost_to_signal_ratio_ax1",
    "ghost_to_signal_ratio_ax2",
    "slice_variation",
    "intensity_entropy",
    "foreground_fraction",
    "background_std",
    "fg_mean",
    "fg_std",
    "fg_p5",
    "fg_p25",
    "fg_p75",
    "fg_p95",
    "intensity_kurtosis",
    "intensity_skewness",
]


def extract_iqms(arr: np.ndarray) -> np.ndarray:
    """
    Extract all IQMs from a 3-D float32 array.

    Parameters
    ----------
    arr : np.ndarray, shape (X, Y, Z), dtype float32
        Raw voxel intensities.  No preprocessing assumed.

    Returns
    -------
    features : np.ndarray, shape (len(FEATURE_NAMES),)
        Feature vector in the order defined by FEATURE_NAMES.
    """
    arr = arr.astype(np.float32)

    # Clip extreme outliers (top 0.1%) to reduce scanner spike influence
    p999 = np.percentile(arr, 99.9)
    arr = np.clip(arr, 0, p999)

    fg = _foreground_mask(arr)
    bg = _background_mask(arr)
    fg_vals = arr[fg] if fg.any() else np.array([0.0])

    feats = [
        snr(arr, fg),
        cnr(arr),
        sharpness_gradient(arr),
        sharpness_laplacian(arr),
        edge_density(arr),
        ghost_to_signal_ratio(arr, phase_axis=0),
        ghost_to_signal_ratio(arr, phase_axis=1),
        ghost_to_signal_ratio(arr, phase_axis=2),
        slice_variation(arr),
        intensity_entropy(arr),
        foreground_fraction(fg),
        background_std(arr, bg),
        float(np.mean(fg_vals)),
        float(np.std(fg_vals)),
        float(np.percentile(fg_vals, 5)),
        float(np.percentile(fg_vals, 25)),
        float(np.percentile(fg_vals, 75)),
        float(np.percentile(fg_vals, 95)),
        float(stats.kurtosis(fg_vals)),
        float(stats.skew(fg_vals)),
    ]

    # Constant / near-empty foregrounds make kurtosis and skew undefined (NaN).
    # Return a finite vector so downstream models never see NaN/inf.  Callers
    # that must not train on such scans should check is_degenerate() first.
    out = np.array(feats, dtype=np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def is_degenerate(arr: np.ndarray) -> bool:
    """
    True if a volume carries no usable image information: it contains
    non-finite voxels, or every voxel has the same value (e.g. a blank or
    failed reconstruction).

    extract_iqms() returns finite fallback values for such volumes so it never
    crashes, but those values are not meaningful quality measurements, so
    training code should exclude these scans rather than learn from them.
    """
    arr = np.asarray(arr)
    if arr.size == 0 or not np.isfinite(arr).all():
        return True
    return bool(arr.max() == arr.min())
