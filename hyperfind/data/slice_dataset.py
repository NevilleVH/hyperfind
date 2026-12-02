"""
Slice-bag dataset for the Siamese MIL CNN (Model B).

For each scan, three bags of 2-D slices are extracted — one per anatomical
orientation (axial, coronal, sagittal).  All slices from a given orientation
form the bag; the label is at scan level (not slice level).

Each slice is:
  - intensity-normalised to [0, 1] using the scan's own p1/p99 range
  - resized to (img_size, img_size) with bilinear interpolation
  - replicated across 3 channels (greyscale → pseudo-RGB for MobileNetV2)
  - normalised with ImageNet mean/std (matches pretrained backbone)

The DataLoader returns a dict:
  {
    "axial":    FloatTensor (N_ax,  3, H, W),
    "coronal":  FloatTensor (N_cor, 3, H, W),
    "sagittal": FloatTensor (N_sag, 3, H, W),
    "label":    LongTensor  scalar,
    "scan_id":  str,
  }

Because bag sizes differ between scans, use batch_size=1 and collate
with the provided collate_fn, or use the included DataLoader factory.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from hyperfind.data.swoop_dataset import SwoopDataset as BIDSDataset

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


class SliceBagDataset(Dataset):
    """
    Wraps a BIDSDataset and serves three-orientation slice bags.

    Parameters
    ----------
    bids_dataset : BIDSDataset
    img_size : int
        Target spatial size after resize (default 224).
    min_slices : int
        Discard slices thinner than this in any orientation (avoids
        near-empty edge slices with no anatomy).
    cache_dir : Path | None
        If set, normalised volumes are cached as .npy to avoid
        reloading NIfTIs on every epoch.
    """

    def __init__(
        self,
        bids_dataset: BIDSDataset,
        img_size: int = 224,
        min_slices: int = 5,
        cache_dir: Optional[Path] = None,
    ):
        self.ds = bids_dataset
        self.img_size = img_size
        self.min_slices = min_slices
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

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

    def _load_volume(self, idx: int) -> np.ndarray:
        """Load and normalise volume, using cache if available."""
        row = self.ds.df.iloc[idx]
        if self.cache_dir is not None:
            stem = Path(row["scan_path"]).name.replace(".nii.gz", "").replace(".nii", "")
            cache_path = self.cache_dir / f"{stem}_norm.npy"
            if cache_path.exists():
                return np.load(cache_path)

        arr, _ = self.ds.load_nifti(idx)
        arr = _normalise(arr)

        if self.cache_dir is not None:
            np.save(cache_path, arr)

        return arr

    def _bag(self, arr: np.ndarray, axis: int) -> torch.Tensor:
        """
        Extract all slices along `axis`, transform each to a tensor,
        and stack into (N_slices, 3, H, W).
        """
        raw_slices = _slices(arr, axis)   # (N, H, W)
        tensors = []
        for s in raw_slices:
            # s is float32 in [0,1]; ToTensor expects uint8 or float HxW
            t = self.transform(s)         # (3, H, W)
            tensors.append(t)
        return torch.stack(tensors)       # (N, 3, H, W)

    def __getitem__(self, idx: int) -> dict:
        row = self.ds.df.iloc[idx]
        arr = self._load_volume(idx)      # (X, Y, Z), float32, [0,1]

        scan_id = f"sub-{row['participant_id']}"
        if row.get("session_id"):
            scan_id += f"_ses-{row['session_id']}"

        return {
            "axial":    self._bag(arr, axis=2),   # (Z, 3, H, W)
            "coronal":  self._bag(arr, axis=1),   # (Y, 3, H, W)
            "sagittal": self._bag(arr, axis=0),   # (X, 3, H, W)
            "label":    torch.tensor(int(row["label"]), dtype=torch.long),
            "scan_id":  scan_id,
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
