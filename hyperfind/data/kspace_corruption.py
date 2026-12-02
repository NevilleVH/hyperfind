"""
K-space motion corruption for synthetic Poor scan generation.

Two corruption types are implemented, both operating on 2D Cartesian
k-space slice by slice (consistent with typical Swoop acquisition):

Type A — Inter-shot (bulk rigid) motion
  A random subset of phase-encode lines are replaced with lines from a
  rigidly-shifted version of the slice.  Produces discrete ghosting and
  banding artefacts — the classic motion stripe pattern.

Type B — Intra-scan (continuous drift) motion
  A smoothly varying phase ramp is applied across phase-encode lines,
  simulating gradual patient movement during the acquisition.  Produces
  blurring and low-frequency ghosting rather than discrete stripes.

Both types can be applied together.

All three design decisions are configurable:
  1. phase_encode_axis  — which k-space axis is the PE direction
                          (0=x, 1=y; set to match Swoop acquisition)
  2. corruption_fraction — fraction of PE lines affected (controls severity)
  3. n_synthetic         — how many synthetic volumes to generate per call

Reference
---------
Shaw et al. (2019) "MRI k-Space Motion Artefact Augmentation: Model
Robustness and Task-Specific Uncertainty." MIDL 2019.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import nibabel as nib
import numpy as np

logger = logging.getLogger(__name__)

CorruptionType = Literal["inter_shot", "intra_scan", "both"]


@dataclass
class CorruptionConfig:
    """
    All configurable parameters for k-space corruption.

    Parameters
    ----------
    corruption_type : "inter_shot" | "intra_scan" | "both"
        Which motion model to simulate.
    phase_encode_axis : 0 | 1
        K-space axis corresponding to the phase-encode direction.
        0 = first spatial axis (left-right for standard axial),
        1 = second spatial axis (anterior-posterior).
        Set to match the Swoop's actual PE direction once confirmed.
    corruption_fraction : float
        Fraction of PE lines to corrupt (0–1).  Controls severity.
        Suggested range: 0.05–0.40.  Values >0.5 produce unrealistically
        severe artefacts.
    max_shift_voxels : int
        Inter-shot only.  Maximum rigid shift (in voxels) of the motion
        state used to replace corrupted lines.
    max_rotation_deg : float
        Inter-shot only.  Maximum in-plane rotation (degrees) of the
        motion state.
    drift_max_phase_rad : float
        Intra-scan only.  Maximum accumulated phase error (radians) at
        the last PE line.  Controls blur severity.
    n_synthetic : int
        Number of synthetic volumes to generate per input volume.
    seed : int | None
        Random seed for reproducibility.  None = non-deterministic.
    """
    corruption_type:      CorruptionType = "both"
    phase_encode_axis:    int            = 1       # update once PE dir confirmed
    corruption_fraction:  float          = 0.20
    max_shift_voxels:     int            = 4
    max_rotation_deg:     float          = 3.0
    drift_max_phase_rad:  float          = 1.5
    n_synthetic:          int            = 1
    seed:                 int | None     = None


# ── low-level k-space helpers ─────────────────────────────────────────────────

def _fft2_slice(sl: np.ndarray) -> np.ndarray:
    """2D FFT of a real slice → complex k-space (centred)."""
    return np.fft.fftshift(np.fft.fft2(sl))


def _ifft2_slice(ksl: np.ndarray) -> np.ndarray:
    """Inverse FFT → real magnitude image."""
    return np.abs(np.fft.ifft2(np.fft.ifftshift(ksl)))


def _rigid_shift_slice(sl: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """
    Apply a sub-voxel rigid shift to a 2D slice using phase ramps in k-space
    (equivalent to a linear phase shift — exact for Cartesian sampling).
    """
    k = _fft2_slice(sl)
    nx, ny = sl.shape
    kx = np.fft.fftshift(np.fft.fftfreq(nx))
    ky = np.fft.fftshift(np.fft.fftfreq(ny))
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    phase_ramp = np.exp(-2j * np.pi * (dx * KX + dy * KY))
    return np.abs(np.fft.ifft2(np.fft.ifftshift(k * phase_ramp)))


def _rotate_slice(sl: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate a 2D slice by angle_deg using scipy (nearest-neighbour in k-space
    is not ideal; this applies rotation in image space before FFT)."""
    from scipy.ndimage import rotate as scipy_rotate
    return scipy_rotate(sl, angle_deg, reshape=False, order=1, mode="nearest")


# ── inter-shot corruption ─────────────────────────────────────────────────────

def _corrupt_intershot(
    sl: np.ndarray,
    pe_axis: int,
    corruption_fraction: float,
    max_shift: int,
    max_rotation_deg: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Replace a random subset of PE lines with lines from a randomly
    shifted/rotated version of the slice.

    Parameters
    ----------
    sl : (H, W) float32
    pe_axis : 0 or 1  (which axis is phase-encode)

    Returns
    -------
    corrupted slice : (H, W) float32
    """
    n_lines = sl.shape[pe_axis]
    n_corrupt = max(1, int(round(n_lines * corruption_fraction)))

    # Random motion state
    dx = rng.uniform(-max_shift, max_shift)
    dy = rng.uniform(-max_shift, max_shift)
    angle = rng.uniform(-max_rotation_deg, max_rotation_deg)

    # Build the motion-corrupted version of this slice
    sl_moved = _rotate_slice(sl, angle)
    sl_moved = _rigid_shift_slice(sl_moved, dx, dy)

    # K-space of original and motion-corrupted slice
    k_orig  = _fft2_slice(sl.astype(np.float64))
    k_moved = _fft2_slice(sl_moved.astype(np.float64))

    # Randomly select PE lines to replace
    corrupt_lines = rng.choice(n_lines, size=n_corrupt, replace=False)

    k_hybrid = k_orig.copy()
    if pe_axis == 0:
        k_hybrid[corrupt_lines, :] = k_moved[corrupt_lines, :]
    else:
        k_hybrid[:, corrupt_lines] = k_moved[:, corrupt_lines]

    result = _ifft2_slice(k_hybrid).astype(np.float32)
    return result


# ── intra-scan corruption ─────────────────────────────────────────────────────

def _corrupt_intrascan(
    sl: np.ndarray,
    pe_axis: int,
    corruption_fraction: float,
    drift_max_phase_rad: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Apply a smooth phase ramp across a contiguous block of PE lines,
    simulating gradual patient drift during acquisition.

    The ramp starts at 0 and accumulates up to drift_max_phase_rad
    over the corrupted window.
    """
    n_lines = sl.shape[pe_axis]
    n_corrupt = max(1, int(round(n_lines * corruption_fraction)))

    # Random starting line for the drift window
    start = rng.integers(0, n_lines - n_corrupt + 1)
    end   = start + n_corrupt

    k = _fft2_slice(sl.astype(np.float64))

    # Smooth phase ramp over the corrupted window
    ramp = np.linspace(0, drift_max_phase_rad, n_corrupt)
    # Random sign of drift
    if rng.random() < 0.5:
        ramp = -ramp

    phase = np.exp(1j * ramp)   # (n_corrupt,)

    if pe_axis == 0:
        k[start:end, :] *= phase[:, np.newaxis]
    else:
        k[:, start:end] *= phase[np.newaxis, :]

    result = _ifft2_slice(k).astype(np.float32)
    return result


# ── volume-level corruption ───────────────────────────────────────────────────

def corrupt_volume(
    arr: np.ndarray,
    cfg: CorruptionConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Apply k-space corruption slice-by-slice to a 3D volume.

    Operates on axial slices (z-axis = last dimension).  Each slice
    gets independently sampled corruption parameters, simulating the
    fact that motion can vary between slice acquisitions.

    Parameters
    ----------
    arr : (X, Y, Z) float32
    cfg : CorruptionConfig

    Returns
    -------
    corrupted : (X, Y, Z) float32
    """
    corrupted = np.empty_like(arr)

    for z in range(arr.shape[2]):
        sl = arr[:, :, z]

        if cfg.corruption_type in ("inter_shot", "both"):
            sl = _corrupt_intershot(
                sl,
                pe_axis=cfg.phase_encode_axis,
                corruption_fraction=cfg.corruption_fraction,
                max_shift=cfg.max_shift_voxels,
                max_rotation_deg=cfg.max_rotation_deg,
                rng=rng,
            )

        if cfg.corruption_type in ("intra_scan", "both"):
            sl = _corrupt_intrascan(
                sl,
                pe_axis=cfg.phase_encode_axis,
                corruption_fraction=cfg.corruption_fraction,
                drift_max_phase_rad=cfg.drift_max_phase_rad,
                rng=rng,
            )

        corrupted[:, :, z] = sl

    return corrupted


# ── main generation function ──────────────────────────────────────────────────

def generate_synthetic_poor(
    source_img: nib.Nifti1Image,
    cfg: CorruptionConfig,
    output_dir: Path,
    source_id: str,
) -> list[Path]:
    """
    Generate cfg.n_synthetic synthetic Poor volumes from one Good source scan.

    Parameters
    ----------
    source_img : nib.Nifti1Image
        The original Good scan.
    cfg : CorruptionConfig
    output_dir : Path
        Where to save the synthetic NIfTIs.
    source_id : str
        Identifier string used in output filenames (e.g. "sub-001_ses-3mo").

    Returns
    -------
    List of paths to saved synthetic NIfTIs.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    arr = source_img.get_fdata(dtype=np.float32)
    rng = np.random.default_rng(cfg.seed)
    saved = []

    for i in range(cfg.n_synthetic):
        corrupted = corrupt_volume(arr, cfg, rng)
        # Clip negative values introduced by FFT magnitude reconstruction
        corrupted = np.clip(corrupted, 0, None)

        out_img = nib.Nifti1Image(corrupted, source_img.affine, source_img.header)
        fname = output_dir / f"{source_id}_synth-poor_{i+1:03d}.nii.gz"
        nib.save(out_img, fname)
        saved.append(fname)
        logger.debug("Saved synthetic volume: %s", fname)

    return saved
