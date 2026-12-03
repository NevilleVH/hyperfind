"""
Slice-bag dataset for the Siamese MIL CNN (Model B).

For each scan, three bags of 2-D slices are extracted — one per anatomical
orientation (axial, coronal, sagittal).  All slices from a given orientation
form the bag; the label is at scan level (not slice level).

Two sources for the bags (``orientation_source``):

``"native"`` (default)
    Each bag comes from that orientation's own acquisition (``axi_path``,
    ``cor_path``, ``sag_path``), sliced along its native through-plane axis
    (axial → 2, coronal → 1, sagittal → 0).  Slices are resized preserving the
    physical aspect ratio (voxel sizes from the NIfTI header) and zero-padded to
    a square, so thick-slice sagittal/coronal views are not stretched.  Each
    orientation's normalised volume is cached separately (float16).

``"axial_reformat"`` (legacy)
    Only the axial volume is loaded; coronal and sagittal bags are reformatted
    from it.  Needed for synthetic scans (which are axial-only).  Slices are
    stretched to a square and the bags are large (~Nx+Ny+Nz slices per scan).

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

from pathlib import Path
from typing import Optional

import logging

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from hyperfind.data.swoop_dataset import IGNORE_LABEL, SwoopDataset as BIDSDataset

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


def _slices(arr: np.ndarray, axis: int) -> np.ndarray:
    """
    Return all slices along `axis` as (N, H, W) float32 array,
    with the volume already normalised.
    """
    return np.moveaxis(arr, axis, 0)   # (N, dim1, dim2)


def _fit_slices(vol: np.ndarray, zooms: tuple[float, float], size: int) -> torch.Tensor:
    """
    Resize a stack of slices (N, H, W) to (N, 3, size, size) preserving the
    physical aspect ratio (``zooms`` = voxel size along H and W), zero-padded
    (background) to a square, then ImageNet-normalised.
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
    canvas = canvas.repeat(1, 3, 1, 1)
    mean = torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1)
    return (canvas - mean) / std


class SliceBagDataset(Dataset):
    """
    Wraps a SwoopDataset and serves three-orientation slice bags.

    Parameters
    ----------
    bids_dataset : SwoopDataset
    img_size : int
        Target spatial size after resize (default 224).
    min_slices : int
        Unused; kept for backwards compatibility.
    cache_dir : Path | None
        If set, normalised volumes are cached as .npy/.npz to avoid reloading
        NIfTIs on every epoch.
    orientation_source : {"native", "axial_reformat"}
        See module docstring.
    slice_axes : dict | None
        Override of the native through-plane axis per orientation
        (keys "axial", "coronal", "sagittal").
    """

    def __init__(
        self,
        bids_dataset: BIDSDataset,
        img_size: int = 224,
        min_slices: int = 5,
        cache_dir: Optional[Path] = None,
        orientation_source: str = "native",
        slice_axes: Optional[dict[str, int]] = None,
    ):
        if orientation_source not in ("native", "axial_reformat"):
            raise ValueError(
                f"orientation_source must be 'native' or 'axial_reformat', "
                f"got {orientation_source!r}"
            )
        self.ds = bids_dataset
        self.img_size = img_size
        self.min_slices = min_slices
        self.orientation_source = orientation_source
        self.slice_axes = {**DEFAULT_SLICE_AXES, **(slice_axes or {})}
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._warned_axes: set[tuple[str, str]] = set()

        if orientation_source == "native":
            df = self.ds.df
            missing = [
                f"{k}_path" for k in ("cor", "sag")
                if f"{k}_path" not in df.columns or df[f"{k}_path"].isna().any()
            ]
            if missing:
                raise ValueError(
                    f"orientation_source='native' needs every scan to have a "
                    f"coronal and sagittal volume, but {missing} are missing for "
                    f"some rows (synthetic scans are axial-only).  Use "
                    f"data.orientation_source: axial_reformat for those."
                )

        self.transform = transforms.Compose([
            transforms.ToTensor(),                          # (H,W) → (1,H,W), scales to [0,1]
            transforms.Resize((img_size, img_size),
                               interpolation=transforms.InterpolationMode.BILINEAR,
                               antialias=True),
            transforms.Lambda(lambda x: x.repeat(3, 1, 1)),  # grey → 3-channel
            transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
        ])

    def __len__(self) -> int:
        return len(self.ds)

    # ── legacy: axial volume reformatted to the other planes ─────────────────

    def _load_volume(self, idx: int) -> np.ndarray:
        """Load and normalise the axial volume, using cache if available."""
        row = self.ds.df.iloc[idx]
        cache_path = None
        if self.cache_dir is not None:
            cache_path = self.cache_dir / f"{row['scan_name']}_norm.npy"
            if cache_path.exists():
                return np.load(cache_path)

        img = nib.load(row["axi_path"])
        arr = _normalise(img.get_fdata(dtype=np.float32))

        if cache_path is not None:
            np.save(cache_path, arr)
        return arr

    def _bag(self, arr: np.ndarray, axis: int) -> torch.Tensor:
        """Stack all slices along `axis` into (N_slices, 3, H, W) (stretched to square)."""
        return torch.stack([self.transform(s) for s in _slices(arr, axis)])

    # ── native: each orientation's own acquisition ───────────────────────────

    def _load_native(self, idx: int, ori: str) -> tuple[np.ndarray, tuple[float, float]]:
        """
        Load one orientation's volume as (N_slices, H, W) in [0, 1] plus the
        in-plane voxel sizes (zoom along H, zoom along W).  Cached as float16.
        """
        row = self.ds.df.iloc[idx]
        key = _ORI_KEY[ori]
        cache_path = None
        if self.cache_dir is not None:
            cache_path = self.cache_dir / f"{row['scan_name']}_{key}_native.npz"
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
        return _fit_slices(vol.astype(np.float32), zooms, self.img_size)

    # ── item ──────────────────────────────────────────────────────────────────

    def __getitem__(self, idx: int) -> dict:
        row = self.ds.df.iloc[idx]

        if self.orientation_source == "native":
            bags = {ori: self._native_bag(idx, ori) for ori in ORIENTATIONS}
        else:
            arr = self._load_volume(idx)      # (X, Y, Z), float32, [0,1]
            bags = {
                "axial":    self._bag(arr, axis=2),   # (Z, 3, H, W)
                "coronal":  self._bag(arr, axis=1),   # (Y, 3, H, W)
                "sagittal": self._bag(arr, axis=0),   # (X, 3, H, W)
            }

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
