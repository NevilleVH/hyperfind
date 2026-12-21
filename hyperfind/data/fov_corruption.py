"""
Field-of-view truncation for synthetic Poor scan generation.

Raters flag a scan as "fov" when the head sits too close to, or partly outside, the edge of the acquired
volume, so a section of the brain is cut off (and the head looks lopsided).  This is a geometric defect, not an
image-formation one, so it is simulated in image space: the volume content is shifted along one anatomical
direction until a chosen fraction of the head has left the volume, and the space left behind is filled with
zeros.  The array shape and affine are unchanged.

The shift direction is an anatomical axis (left-right, front-back or head-to-foot).  Anatomical axes are read from
the NIfTI affine, so "head-to-foot" means the same thing in an axial, a coronal and a sagittal volume.

Assumptions you may need to revisit
  * Real "fov" scans in the Swoop data also show other defects (missing patches, resampled black wedges); this
    models only the cut-off head.
  * Zero fill: the real volumes show black borders where content is missing.
  * Real scans that are "fov" in all three planes at once are not reproduced: each plane is corrupted on its own,
    like the motion model.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import nibabel as nib
import numpy as np

logger = logging.getLogger(__name__)

ANATOMICAL_AXES = ("LR", "AP", "SI")
_AXIS_OF_CODE = {"R": "LR", "L": "LR", "A": "AP", "P": "AP", "S": "SI", "I": "SI"}


@dataclass
class FovConfig:
    """
    Parameters
    ----------
    cut_fraction : (low, high)
        Each synthetic scan loses a fraction of the head's extent along the chosen axis, drawn uniformly
        from this range (0.05 = the last 5% of the head is outside the volume).
    axes : subset of "LR", "AP", "SI"
        Anatomical directions to shift along; one is drawn per synthetic scan.
    head_threshold : float
        A voxel belongs to the head if it exceeds this fraction of the 99.5th intensity percentile.
    n_synthetic : int
        Corrupted copies per source volume.
    seed : int
    """

    cut_fraction: tuple = (0.05, 0.25)
    axes: tuple = ANATOMICAL_AXES
    head_threshold: float = 0.2
    n_synthetic: int = 1
    seed: int = 42

    def __post_init__(self):
        self.cut_fraction = tuple(float(c) for c in self.cut_fraction)
        self.axes = tuple(self.axes)
        if len(self.cut_fraction) != 2 or not 0.0 < self.cut_fraction[0] <= self.cut_fraction[1] < 1.0:
            raise ValueError("cut_fraction must be [low, high] with 0 < low <= high < 1")
        bad = [a for a in self.axes if a not in ANATOMICAL_AXES]
        if not self.axes or bad:
            raise ValueError(f"axes must be a non-empty subset of {list(ANATOMICAL_AXES)}, got {list(self.axes)}")
        if not 0.0 < self.head_threshold < 1.0:
            raise ValueError("head_threshold must be in (0, 1)")
        if self.n_synthetic < 1:
            raise ValueError("n_synthetic must be >= 1")


def array_axis(axcodes: Sequence[str], anatomical: str) -> int:
    """Array axis of a volume that runs along an anatomical direction ("LR", "AP" or "SI")."""
    for i, code in enumerate(axcodes):
        if _AXIS_OF_CODE[code] == anatomical:
            return i
    raise ValueError(f"no array axis along {anatomical!r} in orientation {tuple(axcodes)}")


def head_extent(arr: np.ndarray, axis: int, threshold: float) -> tuple[int, int]:
    """First and last index along ``axis`` that hold head (voxels above ``threshold`` x the 99.5th percentile)."""
    ref = float(np.percentile(arr, 99.5))
    if not np.isfinite(ref) or ref <= 0:
        raise ValueError("volume is blank: cannot locate the head")
    others = tuple(a for a in range(arr.ndim) if a != axis)
    idx = np.flatnonzero((arr > threshold * ref).any(axis=others))
    if idx.size == 0:
        raise ValueError("no head found above the threshold")
    return int(idx[0]), int(idx[-1])


def shift_with_zero_fill(arr: np.ndarray, axis: int, shift: int) -> np.ndarray:
    """Move the content ``shift`` voxels along ``axis`` (positive = towards higher index); vacated voxels are 0."""
    out = np.zeros_like(arr)
    n = arr.shape[axis]
    if abs(shift) >= n:
        return out
    src = [slice(None)] * arr.ndim
    dst = [slice(None)] * arr.ndim
    if shift >= 0:
        src[axis], dst[axis] = slice(0, n - shift), slice(shift, n)
    else:
        src[axis], dst[axis] = slice(-shift, n), slice(0, n + shift)
    out[tuple(dst)] = arr[tuple(src)]
    return out


def truncate_fov(arr: np.ndarray, axcodes: Sequence[str], cfg: FovConfig, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    """
    Push part of the head out of the volume.

    Returns the corrupted volume and what was done: ``{"axis": "SI", "sign": -1, "cut_fraction": 0.12, "shift": -37}``.
    """
    if arr.ndim != 3:
        raise ValueError(f"expected a 3-D volume, got shape {arr.shape}")
    anatomical = str(rng.choice(cfg.axes))
    axis = array_axis(axcodes, anatomical)
    sign = int(rng.choice([-1, 1]))
    frac = float(rng.uniform(*cfg.cut_fraction))

    lo, hi = head_extent(arr, axis, cfg.head_threshold)
    length = hi - lo + 1
    k = min(max(1, round(frac * length)), length - 1)             # head voxels (along the axis) that leave
    n = arr.shape[axis]
    shift = (n - 1 - hi) + k if sign > 0 else -(lo + k)           # first to the edge, then k further
    out = shift_with_zero_fill(arr.astype(np.float32), axis, shift)
    return out, {"axis": anatomical, "sign": sign, "cut_fraction": k / length, "shift": int(shift)}


def generate_fov_poor(
    source_img: nib.Nifti1Image,
    cfg: FovConfig,
    output_dir: Path,
    source_id: str,
    tag: str = "",
) -> list[tuple[Path, dict]]:
    """
    Generate ``cfg.n_synthetic`` truncated copies of one native volume.

    Files are named ``{source_id}_synth-poor-fov{tag}_{i:03d}.nii.gz`` (``tag`` e.g. "-cor").  Returns each file with
    what was done to it.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    arr = source_img.get_fdata(dtype=np.float32)
    axcodes = nib.aff2axcodes(source_img.affine)
    rng = np.random.default_rng(cfg.seed)
    saved = []
    for i in range(cfg.n_synthetic):
        out, info = truncate_fov(arr, axcodes, cfg, rng)
        fname = output_dir / f"{source_id}_synth-poor-fov{tag}_{i + 1:03d}.nii.gz"
        nib.save(nib.Nifti1Image(out, source_img.affine, source_img.header), fname)
        saved.append((fname, info))
    return saved
