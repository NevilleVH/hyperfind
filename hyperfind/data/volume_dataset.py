"""
3D volume dataset for Model C (3D ResNet-18).

Each sample is a full 3D NIfTI volume returned as a (1, H, W, D) float32
tensor, normalised per-scan to [0, 1] using the 1st–99th percentile range.

Volumes are optionally resized to a fixed spatial size to ensure uniform
input dimensions across all scans.  The Hyperfine Swoop produces
~256×256×(variable) volumes; we resize to target_shape in-plane but
keep all slices (or pad/crop depth to target_depth).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from hyperfind.data.swoop_dataset import SwoopDataset as BIDSDataset

logger = logging.getLogger(__name__)


class VolumeDataset(Dataset):
    """
    Returns one full 3D volume per sample.

    Parameters
    ----------
    df : pd.DataFrame
        Rows from ``SwoopDataset.df``: needs ``axi_path`` (or ``scan_path`` for
        synthetic scans, which have a single volume), ``label`` (int 0/1/2) and
        preferably ``scan_name`` (used as the cache key).
    target_shape : tuple[int, int, int]
        (H, W, D) to resize each volume to.  Resize is bilinear in-plane,
        nearest-neighbour through-plane (preserves label structure).
        Set to None to skip resizing (use only when all scans are the same size).
    cache_dir : str | Path | None
        If set, cache pre-processed volumes as .npy files for fast re-loading
        in subsequent epochs.
    augment : bool
        If True, apply training-time augmentations (flips, rotations).
    """

    def __init__(
        self,
        df,
        target_shape: tuple[int, int, int] = (128, 128, 32),
        cache_dir: Optional[Path] = None,
        augment: bool = False,
    ):
        self.df          = df.reset_index(drop=True)
        self.target_shape = target_shape
        self.augment     = augment
        self.cache_dir   = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def __len__(self) -> int:
        return len(self.df)

    @staticmethod
    def _row_path(row) -> str:
        """NIfTI path for a row: ``axi_path`` (real scans) or ``scan_path`` (synthetic)."""
        for col in ("axi_path", "scan_path"):
            val = row.get(col)
            if isinstance(val, (str, Path)) and str(val):
                return str(val)
        raise KeyError("row has neither a usable 'axi_path' nor 'scan_path'")

    @staticmethod
    def _row_key(row, scan_path: str) -> str:
        """Cache key: the unique scan_name when present, else the file's stem."""
        name = row.get("scan_name")
        if isinstance(name, str) and name:
            return name
        return Path(scan_path).name.replace(".nii.gz", "").replace(".nii", "")

    def _cache_path(self, key: str) -> Path:
        shape_tag = f"{'x'.join(str(s) for s in self.target_shape)}"
        return self.cache_dir / f"{key}_{shape_tag}.npy"

    def _load_volume(self, scan_path: str, key: str) -> np.ndarray:
        """Load, normalise, and resize a NIfTI volume to target_shape."""
        if self.cache_dir:
            cpath = self._cache_path(key)
            if cpath.exists():
                return np.load(cpath)

        img = nib.load(scan_path)
        arr = img.get_fdata(dtype=np.float32)  # (H, W, D)

        # Per-scan robust normalisation
        p1  = np.percentile(arr, 1)
        p99 = np.percentile(arr, 99)
        rng = p99 - p1
        if rng < 1e-6:
            arr = np.zeros_like(arr)
        else:
            arr = np.clip((arr - p1) / rng, 0.0, 1.0)

        # Resize to target_shape
        if self.target_shape is not None:
            arr = self._resize(arr, self.target_shape)

        if self.cache_dir:
            np.save(self._cache_path(key), arr)

        return arr  # (H, W, D) float32

    @staticmethod
    def _resize(arr: np.ndarray, target: tuple[int, int, int]) -> np.ndarray:
        """
        Resize (H, W, D) → target using torch interpolate.
        In-plane (H, W): bilinear.  Depth (D): nearest.
        """
        import torch
        import torch.nn.functional as F

        H, W, D = arr.shape
        tH, tW, tD = target

        t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)  # (1,1,H,W,D)

        # Trilinear resize in one step
        t = F.interpolate(
            t,
            size=(tH, tW, tD),
            mode="trilinear",
            align_corners=False,
        )
        return t.squeeze().numpy()

    def _augment(self, arr: np.ndarray) -> np.ndarray:
        """
        Apply random geometric augmentations (training only).
        All are applied in-place to the numpy array.
        """
        rng = np.random.default_rng()

        # Random left-right flip (axis 0 = H)
        if rng.random() < 0.5:
            arr = np.flip(arr, axis=1).copy()

        # Random anterior-posterior flip (axis 1 = W)
        if rng.random() < 0.5:
            arr = np.flip(arr, axis=0).copy()

        # Random 90-degree in-plane rotation
        k = rng.integers(0, 4)
        if k > 0:
            arr = np.rot90(arr, k=k, axes=(0, 1)).copy()

        # Random intensity jitter (±5% of range)
        jitter = rng.uniform(-0.05, 0.05)
        arr    = np.clip(arr + jitter, 0.0, 1.0).astype(np.float32)

        return arr

    def __getitem__(self, idx: int) -> dict:
        row   = self.df.iloc[idx]
        path  = self._row_path(row)
        key   = self._row_key(row, path)
        arr   = self._load_volume(path, key)  # (H, W, D)

        if self.augment:
            arr = self._augment(arr)

        # (1, H, W, D)
        volume = torch.from_numpy(arr).unsqueeze(0)
        label  = int(row["label"])

        return {
            "volume":   volume,
            "label":    torch.tensor(label, dtype=torch.long),
            "scan_id":  key,
        }


def make_volume_loader(
    df,
    target_shape: tuple[int, int, int] = (128, 128, 32),
    batch_size: int = 4,
    cache_dir: Optional[Path] = None,
    augment: bool = False,
    num_workers: int = 2,
    pin_memory: bool = True,
) -> DataLoader:
    """
    Factory for a 3D volume DataLoader.

    Parameters
    ----------
    df : pd.DataFrame (e.g. SwoopDataset.df) with axi_path/scan_path and label columns
    target_shape : (H, W, D) each volume is resized to
    batch_size : volumes per batch (keep low; full 3D volumes are large)
    cache_dir : optional .npy cache directory
    augment : enable training augmentations
    """
    ds = VolumeDataset(df, target_shape=target_shape,
                       cache_dir=cache_dir, augment=augment)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=augment,     # shuffle only during training
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
    )
