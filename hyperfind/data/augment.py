"""
Online (training-time) augmentation shared by the 2D CNN (Model B) and the 3D ResNet (Model C).

``data.augmentation`` selects a level:

    none       nothing
    basic      Model C's original set: random flips, a random 90-degree in-plane rotation and a
               +-5% intensity shift (``basic_volume``).  Model B only flips left-right.
    intensity  ``basic`` plus gamma, contrast, a smooth bias field and a small rotation / shrink.

Nothing here may change a scan's grade, so it never adds noise, blur, ghosting or banding (those are
the artefacts the raters grade) and never translates or crops: the rotation is at most 5 degrees and the
scale only shrinks, so the head cannot be pushed out of the field of view (which would create a field-of-view
artefact on a Good scan).  Zero background stays zero.

All randomness comes from torch's global generator.  ``set_seed`` seeds it in the main process, and a
DataLoader seeds each worker from it, so a run with the same ``seed`` and ``num_workers`` augments the same way.

Images are float tensors in [0, 1] of shape (N, 1, H, W): a stack of slices that is transformed as one.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

LEVELS = ("none", "basic", "intensity")

MAX_ROTATION_DEG = 5.0
MIN_SCALE = 0.9               # scale only shrinks, so nothing is cropped
GAMMA_RANGE = (0.8, 1.25)
CONTRAST_RANGE = (0.9, 1.1)
BIAS_AMPLITUDE = 0.1          # the bias field multiplies the image by 1 +- 10%
BIAS_GRID = 4                 # coarse grid the bias field is upsampled from (low spatial frequency)


def resolve_level(value) -> str:
    """Normalise ``data.augmentation`` (also accepts True/False/None) to one of ``LEVELS``."""
    if value is True:
        return "basic"
    if value is False or value is None:
        return "none"
    level = str(value).lower()
    if level not in LEVELS:
        raise ValueError(f"data.augmentation must be one of {LEVELS}, got {value!r}")
    return level


def _uniform(lo: float, hi: float) -> float:
    return lo + (hi - lo) * float(torch.rand(()))


def _chance(p: float = 0.5) -> bool:
    return float(torch.rand(())) < p


def numpy_rng() -> np.random.Generator:
    """A numpy generator seeded from torch's, so it follows ``seed`` and differs per worker."""
    return np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,))))


def basic_volume(arr: np.ndarray) -> np.ndarray:
    """Model C's original augmentation on one (H, W, D) volume in [0, 1]: flips, 90-degree rotation, intensity shift."""
    rng = numpy_rng()
    if rng.random() < 0.5:
        arr = np.flip(arr, axis=1)
    if rng.random() < 0.5:
        arr = np.flip(arr, axis=0)
    k = int(rng.integers(0, 4))
    if k:
        arr = np.rot90(arr, k=k, axes=(0, 1))
    arr = arr + rng.uniform(-0.05, 0.05)
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


def _bias_field(h: int, w: int) -> torch.Tensor:
    coarse = (torch.rand(1, 1, BIAS_GRID, BIAS_GRID) * 2 - 1) * BIAS_AMPLITUDE
    field = F.interpolate(coarse, size=(h, w), mode="bicubic", align_corners=True)
    return 1.0 + field


def _small_affine(x: torch.Tensor) -> torch.Tensor:
    """Rotate by up to +-5 degrees and shrink by up to 10% about the centre, the whole stack alike."""
    angle = math.radians(_uniform(-MAX_ROTATION_DEG, MAX_ROTATION_DEG))
    scale = _uniform(MIN_SCALE, 1.0)
    c, s = math.cos(angle) / scale, math.sin(angle) / scale     # sampling grid: > 1 / scale = shrink the image
    theta = torch.tensor([[c, -s, 0.0], [s, c, 0.0]], dtype=x.dtype).unsqueeze(0).expand(x.shape[0], -1, -1)
    grid = F.affine_grid(theta, tuple(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def intensity_stack(x: torch.Tensor) -> torch.Tensor:
    """Gamma, contrast, bias field and a small rotation / shrink of a (N, 1, H, W) stack in [0, 1]."""
    x = x.clamp(0.0, 1.0) ** _uniform(*GAMMA_RANGE)
    x = x * _uniform(*CONTRAST_RANGE)
    x = x * _bias_field(x.shape[-2], x.shape[-1]).to(x)
    x = _small_affine(x)
    return x.clamp_(0.0, 1.0)


def augment_stack(x: torch.Tensor, level: str) -> torch.Tensor:
    """Model B: one orientation's slices (N, 1, H, W) in [0, 1], before ImageNet normalisation."""
    if level == "none":
        return x
    if _chance():
        x = x.flip(-1)                                           # left-right in axial and coronal slices
    if level == "intensity":
        x = intensity_stack(x)
    return x


def augment_volume(arr: np.ndarray, level: str) -> np.ndarray:
    """Model C: one (H, W, D) plane volume in [0, 1]."""
    if level == "none":
        return arr
    arr = basic_volume(arr)
    if level == "intensity":
        x = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).unsqueeze(1)     # (D, 1, H, W)
        arr = intensity_stack(x).squeeze(1).permute(1, 2, 0).numpy()
    return np.ascontiguousarray(arr, dtype=np.float32)
