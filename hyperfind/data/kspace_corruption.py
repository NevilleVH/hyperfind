"""
3-D k-space motion corruption for synthetic Poor scan generation.

Each Swoop orientation (AXI, COR, SAG) is a separate acquisition, so motion in
one does not affect the others.  Corruption is therefore applied to ONE native
volume at a time, in that volume's own frame; the generator script decides which
orientation(s) to corrupt and leaves the others untouched.

Motion model (after Manso Jimeno et al., "ArtifactID", Magn Reson Imaging 2022,
which mixes k-space lines from rotated and translated copies of a volume; this is
a re-implementation of the idea, not their code)

  "inter_shot"  The 3-D k-space of the volume is built from several motion
                states.  State 0 is the original; states 1..M are rigidly
                moved copies (in-plane rotation about the slice axis plus
                in-plane translation, sampled in mm).  A fraction of the
                phase-encode (PE) lines is taken from the moved copies, the
                central lines of k-space are always kept from the original.
                Gives ghosting / banding along the PE axis.

  "intra_scan"  A smooth phase ramp over a contiguous block of PE lines
                (gradual drift).  Gives blurring and low-frequency ghosting.

  "both"        inter_shot followed by intra_scan.

Assumptions you may need to revisit
  * PE axis: unknown for Swoop, so by default it is drawn at random per volume
    from the two in-plane axes.  Set ``phase_encode_axis`` (one value, or one
    per orientation) once it is known.
  * Cartesian k-space, 3-D FFT.  If the Swoop T2 is a 2-D multi-slice
    acquisition, a per-slice model would be more faithful.
  * In-plane voxels are assumed isotropic when rotating.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal, Union

import nibabel as nib
import numpy as np
from scipy import ndimage

logger = logging.getLogger(__name__)

CorruptionType = Literal["inter_shot", "intra_scan", "both"]
LineOrder = Literal["random", "sequential"]
Interpolation = Literal["linear", "cubic", "fourier"]


@dataclass
class CorruptionConfig:
    """
    Parameters
    ----------
    corruption_type : "inter_shot" | "intra_scan" | "both"
    phase_encode_axis : 0 | 1 | 2 | "random"
        Array axis of the volume that is the PE direction.  "random" draws one
        of the two in-plane axes (not the slice axis) per volume.
    corruption_fraction : float | [low, high]
        Fraction of PE lines replaced (inter_shot) / ramped (intra_scan).  A
        [low, high] pair draws a fresh value uniformly for every volume, so a
        set spans mild to severe movement; a single number gives every volume
        the same severity.
    centre_fraction : float | [low, high]
        Fraction of lines either side of the k-space centre always kept from
        the original (keeps the overall contrast, as in ArtifactID).  A pair
        is drawn per volume, as above (the two draws are independent).
    n_motion_states : int
        Number of moved copies the corrupted lines are drawn from.
    max_shift_mm, max_rotation_deg : float
        Each state's translation (per in-plane axis, mm) and in-plane rotation
        are drawn with a random sign and a magnitude in [0.5, 1] x max, so every
        state is a visible movement.
    line_order : "random" | "sequential"
        "random": corrupted lines scattered across k-space (ArtifactID).
        "sequential": one contiguous block of lines, as when the subject moves
        part-way through the acquisition; the state changes within the block.
    drift_max_phase_rad : float
        intra_scan only: phase accumulated at the end of the drifting block.
    interpolation : "linear" | "cubic" | "fourier"
        How the moved copies are resampled.  "linear" (the original behaviour, and the default so
        existing synthetic sets reproduce) averages neighbouring voxels at fractional positions, which
        smooths the copy and cuts its noise to 50-65% for sub-voxel shifts; the corrupted lines then carry
        less noise than the rest of the image, which is easy to detect and not what real motion does (noise
        is added at acquisition and does not move).  "cubic" does rotation and shift in one cubic-spline
        pass.  "fourier" shifts by an exact phase ramp (noise preserved) and rotates with one cubic pass.
    restore_zero_mask : bool
        Set every voxel that is exactly 0 in the source volume back to exactly 0
        after corruption.  Real exports have a large share of exactly-zero
        background (zero-padded regions); the Fourier round trip fills these
        with small non-zero values, which separates synthetic from real scans
        regardless of the artefact.  Default False so existing synthetic sets
        stay reproducible.
    n_synthetic : int
        Corrupted volumes per source volume.
    seed : int | None
    """
    corruption_type:      CorruptionType = "both"
    phase_encode_axis:    Union[int, str] = "random"
    corruption_fraction:  Union[float, tuple] = 0.20
    centre_fraction:      Union[float, tuple] = 0.04
    n_motion_states:      int            = 2
    max_shift_mm:         float          = 6.0
    max_rotation_deg:     float          = 5.0
    line_order:           LineOrder      = "random"
    drift_max_phase_rad:  float          = 1.5
    interpolation:        Interpolation  = "linear"
    restore_zero_mask:    bool           = False
    n_synthetic:          int            = 1
    seed:                 int | None     = None

    def __post_init__(self):
        if self.corruption_type not in ("inter_shot", "intra_scan", "both"):
            raise ValueError(f"unknown corruption_type {self.corruption_type!r}")
        if self.line_order not in ("random", "sequential"):
            raise ValueError(f"unknown line_order {self.line_order!r}")
        if self.interpolation not in ("linear", "cubic", "fourier"):
            raise ValueError(f"unknown interpolation {self.interpolation!r}")
        self.corruption_fraction = _scalar_or_range(self.corruption_fraction, "corruption_fraction", 0.0, 1.0, True)
        self.centre_fraction = _scalar_or_range(self.centre_fraction, "centre_fraction", 0.0, 0.5, False)
        if self.n_motion_states < 1:
            raise ValueError("n_motion_states must be >= 1")
        if self.phase_encode_axis != "random" and int(self.phase_encode_axis) not in (0, 1, 2):
            raise ValueError("phase_encode_axis must be 0, 1, 2 or 'random'")


# ── helpers ───────────────────────────────────────────────────────────────────

def _scalar_or_range(value, name: str, low: float, high: float, low_open: bool):
    """A number, or a [low, high] pair (list from YAML or tuple) returned as a tuple; both inside the bounds."""
    if isinstance(value, (list, tuple)):
        if len(value) != 2 or not value[0] <= value[1]:
            raise ValueError(f"{name} range must be [low, high] with low <= high, got {list(value)}")
        value, ends = tuple(float(v) for v in value), tuple(float(v) for v in value)
    else:
        value = float(value)
        ends = (value,)
    for v in ends:
        if not ((low < v if low_open else low <= v) and v <= high):
            bound = f"({low}, {high}]" if low_open else f"[{low}, {high}]"
            raise ValueError(f"{name} must be in {bound}, got {v}")
    return value


def draw_severity(cfg: "CorruptionConfig", rng: np.random.Generator) -> "CorruptionConfig":
    """
    ``cfg`` with a single number for each severity setting that was given as a range.  Draws
    nothing from ``rng`` when neither is a range, so fixed-severity runs are unchanged.
    """
    out = {}
    for name in ("corruption_fraction", "centre_fraction"):
        v = getattr(cfg, name)
        if isinstance(v, tuple):
            out[name] = float(rng.uniform(v[0], v[1]))
    return replace(cfg, **out) if out else cfg


def resolve_pe_axis(pe: Union[int, str], slice_axis: int, rng: np.random.Generator) -> int:
    """PE array axis for one volume ("random" → one of the in-plane axes)."""
    if pe == "random":
        return int(rng.choice([a for a in range(3) if a != slice_axis]))
    return int(pe)


def _signed_magnitude(rng: np.random.Generator, maximum: float) -> float:
    if maximum <= 0:
        return 0.0
    return float(rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 1.0) * maximum)


def _moved_copy(
    arr: np.ndarray,
    slice_axis: int,
    zooms: tuple[float, float, float],
    max_shift_mm: float,
    max_rotation_deg: float,
    rng: np.random.Generator,
    interpolation: str = "linear",
) -> np.ndarray:
    """A rigidly moved copy of ``arr``: in-plane rotation + in-plane translation (zero fill)."""
    a, b = [ax for ax in range(3) if ax != slice_axis]
    angle = _signed_magnitude(rng, max_rotation_deg)
    shift = [0.0, 0.0, 0.0]
    for ax in (a, b):
        shift[ax] = _signed_magnitude(rng, max_shift_mm) / float(zooms[ax])

    if interpolation == "linear":                      # the original behaviour: two linear passes
        moved = ndimage.rotate(arr, angle, axes=(a, b), reshape=False, order=1, mode="constant", cval=0.0)
        return ndimage.shift(moved, shift, order=1, mode="constant", cval=0.0)
    if interpolation == "cubic":                       # rotation and shift in a single cubic pass
        return _rigid_resample(arr, a, b, angle, shift)
    # "fourier": one cubic pass for the rotation (skipped when there is none), then an exact shift
    rotated = _rigid_resample(arr, a, b, angle, [0.0, 0.0, 0.0]) if angle != 0.0 else arr
    return _fourier_shift(rotated, shift)


def _rigid_resample(arr: np.ndarray, a: int, b: int, angle_deg: float, shift) -> np.ndarray:
    """Rotate by ``angle_deg`` in the (a, b) plane about the array centre, then shift (voxels); cubic, zero fill."""
    t = -math.radians(angle_deg)                    # same sense as ndimage.rotate
    rot = np.eye(3)
    rot[a, a], rot[a, b], rot[b, a], rot[b, b] = math.cos(t), -math.sin(t), math.sin(t), math.cos(t)
    centre = (np.array(arr.shape) - 1) / 2.0
    # output(o) = input(rot @ (o - centre - shift) + centre)
    offset = centre - rot @ (centre + np.asarray(shift, float))
    return ndimage.affine_transform(arr, rot, offset=offset, order=3, mode="constant", cval=0.0)


def _fourier_shift(arr: np.ndarray, shift) -> np.ndarray:
    """Translate by ``shift`` voxels with a phase ramp (exact for band-limited data, so the noise is kept).

    The volume is zero-padded first so that content shifted past an edge is lost, as with zero fill,
    and does not wrap round to the other side.
    """
    shift = np.asarray(shift, float)
    if not shift.any():
        return arr
    pad = [(int(math.ceil(abs(s))) + 2,) * 2 if s else (0, 0) for s in shift]
    padded = np.pad(arr, pad)
    moved = np.real(np.fft.ifftn(ndimage.fourier_shift(np.fft.fftn(padded), shift)))
    crop = tuple(slice(p[0], p[0] + n) for p, n in zip(pad, arr.shape))
    return moved[crop]


def _line_states(n_lines: int, cfg: CorruptionConfig, rng: np.random.Generator) -> np.ndarray:
    """
    Motion state of every PE line (index along the centred k-space axis).
    0 = original; 1..M = moved copies.  The central lines are always 0.
    """
    states = np.zeros(n_lines, dtype=int)
    n_centre = int(math.ceil(n_lines * cfg.centre_fraction))
    idx = np.arange(n_lines)
    protected = (idx >= n_lines // 2 - n_centre) & (idx < n_lines // 2 + n_centre)
    n_corrupt = max(1, int(round(n_lines * cfg.corruption_fraction)))
    M = cfg.n_motion_states

    if cfg.line_order == "random":
        candidates = idx[~protected]
        chosen = rng.choice(candidates, size=min(n_corrupt, len(candidates)), replace=False)
        states[chosen] = rng.integers(1, M + 1, size=len(chosen))
    else:
        n_corrupt = min(n_corrupt, n_lines)
        start = int(rng.integers(0, n_lines - n_corrupt + 1))
        window = np.arange(start, start + n_corrupt)
        cuts = np.sort(rng.integers(0, n_corrupt, size=M - 1)) if M > 1 else np.array([], dtype=int)
        states[window] = np.searchsorted(cuts, np.arange(n_corrupt), side="right") + 1
        states[protected] = 0
    return states


def _corrupt_intershot(
    arr: np.ndarray,
    pe_axis: int,
    slice_axis: int,
    zooms: tuple[float, float, float],
    cfg: CorruptionConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """Build a hybrid 3-D k-space from the original and moved copies; return its magnitude."""
    line_states = _line_states(arr.shape[pe_axis], cfg, rng)
    k = np.fft.fftshift(np.fft.fftn(arr.astype(np.float64)))

    for s in range(1, cfg.n_motion_states + 1):
        lines = np.flatnonzero(line_states == s)
        if lines.size == 0:
            continue
        moved = _moved_copy(arr.astype(np.float64), slice_axis, zooms,
                            cfg.max_shift_mm, cfg.max_rotation_deg, rng, cfg.interpolation)
        k_moved = np.fft.fftshift(np.fft.fftn(moved))
        sel = [slice(None)] * 3
        sel[pe_axis] = lines
        k[tuple(sel)] = k_moved[tuple(sel)]
        del k_moved, moved

    return np.abs(np.fft.ifftn(np.fft.ifftshift(k))).astype(np.float32)


def _corrupt_intrascan(
    arr: np.ndarray,
    pe_axis: int,
    cfg: CorruptionConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """Smooth phase ramp over a contiguous block of PE lines (gradual drift)."""
    n = arr.shape[pe_axis]
    n_corrupt = max(1, int(round(n * cfg.corruption_fraction)))
    start = int(rng.integers(0, n - n_corrupt + 1))

    ramp = np.linspace(0.0, cfg.drift_max_phase_rad, n_corrupt)
    if rng.random() < 0.5:
        ramp = -ramp
    phase = np.ones(n, dtype=np.complex128)
    phase[start:start + n_corrupt] = np.exp(1j * ramp)
    shape = [1, 1, 1]
    shape[pe_axis] = n

    k = np.fft.fftshift(np.fft.fftn(arr.astype(np.float64)))
    k *= phase.reshape(shape)
    return np.abs(np.fft.ifftn(np.fft.ifftshift(k))).astype(np.float32)


# ── volume-level corruption ───────────────────────────────────────────────────

def corrupt_volume(
    arr: np.ndarray,
    cfg: CorruptionConfig,
    rng: np.random.Generator,
    slice_axis: int = 2,
    zooms: tuple[float, float, float] = (1.0, 1.0, 1.0),
    pe_axis: int | None = None,
) -> np.ndarray:
    """
    Corrupt one native 3-D volume.

    Parameters
    ----------
    arr : (X, Y, Z) volume of a single acquisition.
    slice_axis : through-plane axis of that acquisition (axial 2, coronal 1, sagittal 0).
    zooms : voxel sizes in mm, used to turn translations in mm into voxels.
    pe_axis : override of the PE axis; default resolves ``cfg.phase_encode_axis``.
    """
    if arr.ndim != 3:
        raise ValueError(f"expected a 3-D volume, got shape {arr.shape}")
    pe = resolve_pe_axis(cfg.phase_encode_axis, slice_axis, rng) if pe_axis is None else int(pe_axis)
    cfg = draw_severity(cfg, rng)

    out = arr.astype(np.float32)
    if cfg.corruption_type in ("inter_shot", "both"):
        out = _corrupt_intershot(out, pe, slice_axis, zooms, cfg, rng)
    if cfg.corruption_type in ("intra_scan", "both"):
        out = _corrupt_intrascan(out, pe, cfg, rng)
    out = np.clip(out, 0, None)
    if cfg.restore_zero_mask:
        out[arr == 0] = 0.0
    return out


# ── main generation function ──────────────────────────────────────────────────

def generate_synthetic_poor(
    source_img: nib.Nifti1Image,
    cfg: CorruptionConfig,
    output_dir: Path,
    source_id: str,
    slice_axis: int = 2,
    tag: str = "",
) -> list[Path]:
    """
    Generate ``cfg.n_synthetic`` corrupted copies of one native volume.

    Files are named ``{source_id}_synth-poor{tag}_{i:03d}.nii.gz`` (``tag`` e.g.
    "-cor" so that the three orientations of one scan do not collide).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    arr = source_img.get_fdata(dtype=np.float32)
    zooms = tuple(float(z) for z in source_img.header.get_zooms()[:3])
    if len(zooms) < 3 or not all(np.isfinite(zooms)) or min(zooms) <= 0:
        zooms = (1.0, 1.0, 1.0)
    rng = np.random.default_rng(cfg.seed)
    saved = []

    for i in range(cfg.n_synthetic):
        corrupted = corrupt_volume(arr, cfg, rng, slice_axis=slice_axis, zooms=zooms)
        out_img = nib.Nifti1Image(corrupted, source_img.affine, source_img.header)
        fname = output_dir / f"{source_id}_synth-poor{tag}_{i + 1:03d}.nii.gz"
        nib.save(out_img, fname)
        saved.append(fname)
        logger.debug("Saved synthetic volume: %s", fname)

    return saved
