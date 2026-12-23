"""
Slice-bag dataset for the Siamese MIL CNN (Model B).

For each scan, three bags of 2-D slices are extracted — one per anatomical
orientation (axial, coronal, sagittal).  All slices from a given orientation
form the bag; the label is at scan level (not slice level).

Each bag comes from that orientation's own acquisition (``axi_path``,
``cor_path``, ``sag_path``), sliced along its native through-plane axis
(axial → 2, coronal → 1, sagittal → 0).  Slices are resized preserving the
physical aspect ratio (voxel sizes from the NIfTI header) and zero-padded to a
square, so thick-slice sagittal/coronal views are not stretched.  Each
orientation's normalised volume is cached separately (float16), keyed by the
file's location, so rows that share a file (a synthetic scan's uncorrupted planes
are its source scan's files) share one cache entry.  Every row must have all three
volumes.

Each slice is:
  - intensity-normalised to [0, 1] using the volume's own p1/p99 range
  - resized to (img_size, img_size)
  - replicated across 3 channels (greyscale → pseudo-RGB for MobileNetV2)
  - normalised with ImageNet mean/std (matches pretrained backbone)

The DataLoader returns a dict:
  {
    "axial":    FloatTensor (N_ax,  3, H, W),
    "coronal":  FloatTensor (N_cor, 3, H, W),
    "sagittal": FloatTensor (N_sag, 3, H, W),
    "label":    LongTensor  scalar,            # overall QC
    "ori_labels": LongTensor (3,),         # [axial, coronal, sagittal]; -1 = no label
    "scan_id":  str,
  }

Because bag sizes differ between scans, use batch_size=1 and collate
with the provided collate_fn, or use the included DataLoader factory.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from hyperfind.data.augment import augment_stack, resolve_level
from hyperfind.data.swoop_dataset import IGNORE_LABEL, SwoopDataset

logger = logging.getLogger(__name__)

# Orientation order used everywhere (bags, ori_labels, model aux outputs)
ORIENTATIONS = ("axial", "coronal", "sagittal")
_ORI_KEY = {"axial": "axi", "coronal": "cor", "sagittal": "sag"}
# Native through-plane (slice) axis of each orientation's acquisition, observed
# on Swoop T2 scans: axi (276,340,40), cor (276,44,308), sag (36,340,308).
DEFAULT_SLICE_AXES = {"axial": 2, "coronal": 1, "sagittal": 0}

# ImageNet stats for pretrained MobileNetV2
_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD  = [0.229, 0.224, 0.225]


def _normalise(arr: np.ndarray) -> np.ndarray:
    """Per-scan robust intensity normalisation to [0, 1]."""
    p1  = np.percentile(arr, 1)
    p99 = np.percentile(arr, 99)
    arr = np.clip(arr, p1, p99)
    rng = p99 - p1
    if rng < 1e-6:
        return np.zeros_like(arr)
    return (arr - p1) / rng


def _cache_key(path) -> str:
    """Cache name from the file's folder and name, so it is unique per file but shared by rows using it."""
    p = Path(path)
    name = p.name
    for ext in (".nii.gz", ".nii"):
        if name.endswith(ext):
            name = name[: -len(ext)]
            break
    return f"{p.parent.name}__{name}"


def _fit_slices(vol: np.ndarray, zooms: tuple[float, float], size: int,
                augmentation: str = "none") -> torch.Tensor:
    """
    Resize a stack of slices (N, H, W) to (N, 3, size, size) preserving the
    physical aspect ratio (``zooms`` = voxel size along H and W), zero-padded
    (background) to a square, then ImageNet-normalised.  ``augmentation`` (see
    ``hyperfind.data.augment``) is applied to the whole stack in [0, 1] before that normalisation.
    """
    n, h, w = vol.shape
    phys_h, phys_w = h * float(zooms[0]), w * float(zooms[1])
    scale = size / max(phys_h, phys_w)
    new_h = max(1, min(size, round(phys_h * scale)))
    new_w = max(1, min(size, round(phys_w * scale)))
    x = torch.from_numpy(np.ascontiguousarray(vol, dtype=np.float32)).unsqueeze(1)
    x = F.interpolate(x, size=(new_h, new_w), mode="bilinear",
                      align_corners=False, antialias=True).clamp_(0.0, 1.0)
    top, left = (size - new_h) // 2, (size - new_w) // 2
    canvas = torch.zeros(n, 1, size, size)
    canvas[:, :, top:top + new_h, left:left + new_w] = x
    canvas = augment_stack(canvas, augmentation)
    canvas = canvas.repeat(1, 3, 1, 1)
    mean = torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1)
    return (canvas - mean) / std


def _check_slice_range(slice_range) -> Optional[tuple[float, float]]:
    if slice_range is None:
        return None
    try:
        lo, hi = (float(v) for v in slice_range)
    except (TypeError, ValueError):
        raise ValueError(f"data.slice_range must be [low, high], got {slice_range!r}") from None
    if not 0.0 <= lo < hi <= 1.0:
        raise ValueError(f"data.slice_range needs 0 <= low < high <= 1, got [{lo}, {hi}]")
    return (lo, hi)


def _crop_slices(vol: np.ndarray, slice_range: Optional[tuple[float, float]]) -> np.ndarray:
    """Keep slices ``floor(lo*N) .. ceil(hi*N)`` of an (N, H, W) stack (never fewer than one)."""
    if slice_range is None or slice_range == (0.0, 1.0):
        return vol
    n = vol.shape[0]
    start = min(int(np.floor(slice_range[0] * n)), n - 1)
    stop = max(int(np.ceil(slice_range[1] * n)), start + 1)
    return vol[start:stop]


class SliceBagDataset(Dataset):
    """
    Wraps a SwoopDataset and serves three-orientation slice bags.

    Parameters
    ----------
    swoop_dataset : SwoopDataset
    img_size : int
        Target spatial size after resize (default 224).
    cache_dir : Path | None
        If set, normalised volumes are cached as .npy/.npz to avoid reloading
        NIfTIs on every epoch.
    slice_axes : dict | None
        Override of the native through-plane axis per orientation
        (keys "axial", "coronal", "sagittal").
    augmentation : str | bool
        Online augmentation level of ``hyperfind.data.augment`` ("none", "basic", "intensity"), applied to
        each orientation's bag as a whole.  Use it for the training set only.
    slice_range : (float, float) | None
        Keep only the slices from this fraction of the through-plane axis, e.g. ``(0.2, 0.8)`` for the central 60 %
        of each orientation.  ``None`` (default) keeps every slice.  Applied after the cache, so the cache is shared
        with full-volume runs; at least one slice is always kept.
    """

    def __init__(
        self,
        swoop_dataset: SwoopDataset,
        img_size: int = 224,
        cache_dir: Optional[Path] = None,
        slice_axes: Optional[dict[str, int]] = None,
        augmentation: str | bool = "none",
        slice_range: Optional[tuple[float, float]] = None,
    ):
        self.ds = swoop_dataset
        self.slice_range = _check_slice_range(slice_range)
        self.augmentation = resolve_level(augmentation)
        self.img_size = img_size
        self.slice_axes = {**DEFAULT_SLICE_AXES, **(slice_axes or {})}
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._warned_axes: set[tuple[str, str]] = set()

        df = self.ds.df
        missing = [
            f"{k}_path" for k in ("axi", "cor", "sag")
            if f"{k}_path" not in df.columns or df[f"{k}_path"].isna().any()
        ]
        if missing:
            raise ValueError(
                f"SliceBagDataset needs an axial, coronal and sagittal volume for every "
                f"scan, but {missing} are missing for some rows.  If these are synthetic "
                f"scans, regenerate the TSV with scripts/generate_synthetic.py."
            )

    def __len__(self) -> int:
        return len(self.ds)

    # ── loading ───────────────────────────────────────────────────────────────

    def _load_native(self, idx: int, ori: str) -> tuple[np.ndarray, tuple[float, float]]:
        """
        Load one orientation's volume as (N_slices, H, W) in [0, 1] plus the
        in-plane voxel sizes (zoom along H, zoom along W).  Cached as float16.
        """
        row = self.ds.df.iloc[idx]
        key = _ORI_KEY[ori]
        cache_path = None
        if self.cache_dir is not None:
            cache_path = self.cache_dir / f"{_cache_key(row[f'{key}_path'])}_native.npz"
            if cache_path.exists():
                with np.load(cache_path) as z:
                    return z["vol"], (float(z["zooms"][0]), float(z["zooms"][1]))

        img = nib.load(row[f"{key}_path"])
        arr = _normalise(img.get_fdata(dtype=np.float32))
        axis = self.slice_axes[ori]
        if arr.ndim != 3:
            raise ValueError(f"{row['scan_name']} {ori}: expected a 3-D volume, got shape {arr.shape}")
        if arr.shape[axis] != min(arr.shape) and (row["scan_name"], ori) not in self._warned_axes:
            self._warned_axes.add((row["scan_name"], ori))
            logger.warning(
                "%s %s: slice axis %d has size %d but the thinnest axis is %d "
                "(shape %s). Check data.slice_axes.",
                row["scan_name"], ori, axis, arr.shape[axis], int(np.argmin(arr.shape)), arr.shape,
            )
        zooms = img.header.get_zooms()[:3]
        in_plane = [a for a in range(3) if a != axis]
        vol = np.moveaxis(arr, axis, 0)                    # (N, d_a, d_b), a<b
        zoom_hw = (float(zooms[in_plane[0]]), float(zooms[in_plane[1]]))
        if not all(np.isfinite(zoom_hw)) or min(zoom_hw) <= 0:
            zoom_hw = (1.0, 1.0)
        vol = vol.astype(np.float16)

        if cache_path is not None:
            np.savez(cache_path, vol=vol, zooms=np.asarray(zoom_hw, dtype=np.float32))
        return vol, zoom_hw

    def _native_bag(self, idx: int, ori: str) -> torch.Tensor:
        vol, zooms = self._load_native(idx, ori)
        vol = _crop_slices(vol, self.slice_range)
        return _fit_slices(vol.astype(np.float32), zooms, self.img_size, self.augmentation)

    # ── item ──────────────────────────────────────────────────────────────────

    def __getitem__(self, idx: int) -> dict:
        row = self.ds.df.iloc[idx]

        bags = {ori: self._native_bag(idx, ori) for ori in ORIENTATIONS}

        ori_labels = []
        for ori in ORIENTATIONS:
            v = row.get(f"label_{_ORI_KEY[ori]}", IGNORE_LABEL)
            ori_labels.append(IGNORE_LABEL if pd.isna(v) else int(v))

        return {
            **bags,
            "label":      torch.tensor(int(row["label"]), dtype=torch.long),
            "ori_labels": torch.tensor(ori_labels, dtype=torch.long),
            "scan_id":    row["scan_name"],
        }


# ── DataLoader factory ────────────────────────────────────────────────────────

def collate_fn(batch: list[dict]) -> dict:
    """
    Collate a list of single-scan dicts.
    Bags are kept as a list (variable length); label is stacked.
    """
    return {
        "axial":    [b["axial"]    for b in batch],
        "coronal":  [b["coronal"]  for b in batch],
        "sagittal": [b["sagittal"] for b in batch],
        "label":    torch.stack([b["label"] for b in batch]),
        "ori_labels": torch.stack([b["ori_labels"] for b in batch]),   # (B, 3)
        "scan_id":  [b["scan_id"]  for b in batch],
    }


def make_loader(
    dataset: SliceBagDataset,
    shuffle: bool = False,
    num_workers: int = 4,
    pin_memory: bool = True,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=1,          # one scan at a time (bags have variable size)
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
    )
