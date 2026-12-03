"""
3D volume dataset for Model C (3D ResNet-18).

Each sample is one scan: its three acquisitions (axial, coronal, sagittal) as a
(3, 1, H, W, D) float32 tensor, each normalised to [0, 1] using its own 1st–99th
percentile range.  The three planes are separate acquisitions, each stored with its
thin (5 mm) axis in a different position, so every plane is first moved into the
same layout (in-plane axes first, thin axis last).  In-plane, each slice is scaled
to fit ``target_shape`` while keeping its *physical* aspect ratio (voxel sizes from the
NIfTI header) and zero-padded to the target, so a squashed or truncated head stays
squashed or truncated.  Through-plane, slices are neither interpolated nor rescaled:
the stack is centre-padded or centre-cropped to the target depth.  The sample also carries the three per-plane labels, which of the
planes hold a usable image, and the overall label (the worst of the three planes).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from hyperfind.data.plane_labels import PLANES, plane_labels
from hyperfind.data.slice_dataset import DEFAULT_SLICE_AXES
from hyperfind.data.swoop_dataset import IGNORE_LABEL

logger = logging.getLogger(__name__)

# native thin (through-plane) axis of each plane's file
_THIN_AXIS = {"axi": DEFAULT_SLICE_AXES["axial"],
              "cor": DEFAULT_SLICE_AXES["coronal"],
              "sag": DEFAULT_SLICE_AXES["sagittal"]}


def _fit_depth(arr: np.ndarray, depth: int, label: str = "") -> np.ndarray:
    """Centre-pad with zeros or centre-crop the last axis to ``depth`` slices (no resampling)."""
    d = arr.shape[2]
    if d < depth:
        before = (depth - d) // 2
        return np.pad(arr, ((0, 0), (0, 0), (before, depth - d - before)))
    if d > depth:
        start = (d - depth) // 2
        logger.warning("%s has %d slices; cropping to the central %d (raise target_shape depth "
                       "to keep them all).", label or "volume", d, depth)
        return arr[:, :, start:start + depth]
    return arr


def fit_volume(
    arr: np.ndarray,
    zooms_hw: tuple[float, float],
    target: tuple[int, int, int],
    label: str = "",
) -> np.ndarray:
    """
    Put an (H, W, D) volume on the (tH, tW, tD) grid without distorting its geometry.

    In-plane the slices are scaled by one common factor (trilinear) so the larger
    *physical* extent (voxels × voxel size) fits the target, and zero-padded to
    (tH, tW), so the physical aspect ratio of the head is kept.  Slices are not resampled
    through-plane: the stack is centre-padded or centre-cropped to tD.
    """
    h, w, _ = arr.shape
    tH, tW, tD = target
    phys_h, phys_w = h * float(zooms_hw[0]), w * float(zooms_hw[1])
    scale = min(tH / phys_h, tW / phys_w)
    new_h = max(1, min(tH, round(phys_h * scale)))
    new_w = max(1, min(tW, round(phys_w * scale)))

    t = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).unsqueeze(1)   # (D, 1, H, W)
    t = F.interpolate(t, size=(new_h, new_w), mode="bilinear", align_corners=False)
    out = t.squeeze(1).permute(1, 2, 0).numpy()                                    # (new_h, new_w, D)

    top, left = (tH - new_h) // 2, (tW - new_w) // 2
    out = np.pad(out, ((top, tH - new_h - top), (left, tW - new_w - left), (0, 0)))
    return _fit_depth(out, tD, label).astype(np.float32)


class VolumeDataset(Dataset):
    """
    Returns the three plane volumes of one scan per sample.

    Parameters
    ----------
    df : pd.DataFrame
        Rows from ``SwoopDataset.df`` (synthetic rows included): needs ``axi_path``,
        ``cor_path`` and ``sag_path``, the overall ``label`` (int 0/1/2) and, where
        known, ``label_axi/cor/sag``.  ``scan_name`` is used as the cache key.
    target_shape : tuple[int, int, int]
        (H, W, D) of every plane volume.  H, W: the slice is scaled to fit while keeping
        its physical aspect ratio and zero-padded.  D: slices are padded or cropped
        (centred), not resampled; keep it at least as large as the largest slice count.
    cache_dir : str | Path | None
        If set, cache pre-processed volumes as .npy files (one per scan and plane).
        Names end in ``_fit`` so caches from the earlier resize-to-shape preprocessing are not reused.
    augment : bool
        If True, apply training-time augmentations (flips, rotations), drawn
        independently for each plane.

    Each item is a dict:
        volume        (3, 1, H, W, D) float32, planes in the order axi, cor, sag
        valid         (3,) bool, the plane has a usable (non-blank) image
        plane_labels  (3,) int64, per-plane label; ``IGNORE_LABEL`` if unknown or the
                      plane is not usable.  Planes of overall-Good scans are Good.
        label         overall label
        scan_id       cache key
    """

    def __init__(
        self,
        df,
        target_shape: tuple[int, int, int] = (128, 128, 32),
        cache_dir: Optional[Path] = None,
        augment: bool = False,
    ):
        self.df          = df.reset_index(drop=True)
        absent = [f"{p}_path" for p in PLANES if f"{p}_path" not in self.df.columns]
        if absent:
            raise KeyError(
                f"rows need {absent}: Model C reads all three planes. "
                "Regenerate older synthetic label files with scripts/generate_synthetic.py."
            )
        self.target_shape = target_shape
        self.augment     = augment
        self.cache_dir   = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.plane_labels = plane_labels(self.df, self.df["label"].to_numpy(dtype=int))

    def __len__(self) -> int:
        return len(self.df)

    @staticmethod
    def _row_path(row, plane: str) -> Optional[str]:
        """NIfTI path of one plane, or None if the row has none."""
        val = row.get(f"{plane}_path")
        return str(val) if isinstance(val, (str, Path)) and str(val) else None

    @staticmethod
    def _row_key(row, scan_path: Optional[str]) -> str:
        """Cache key: the unique scan_name when present, else the file's stem."""
        name = row.get("scan_name")
        if isinstance(name, str) and name:
            return name
        if scan_path is None:
            raise KeyError("row has neither a 'scan_name' nor an 'axi_path' to name its cache files")
        return Path(scan_path).name.replace(".nii.gz", "").replace(".nii", "")

    def _cache_path(self, key: str, plane: str) -> Path:
        shape_tag = f"{'x'.join(str(s) for s in self.target_shape)}"
        stem = key if plane == "axi" else f"{key}_{plane}"
        return self.cache_dir / f"{stem}_{shape_tag}_fit.npy"

    def _load_volume(self, scan_path: str, key: str, plane: str) -> np.ndarray:
        """Load one plane, move its thin axis last, normalise, and resize to target_shape."""
        if self.cache_dir:
            cpath = self._cache_path(key, plane)
            if cpath.exists():
                return np.load(cpath)

        img = nib.load(scan_path)
        arr = img.get_fdata(dtype=np.float32)
        thin = _THIN_AXIS[plane]
        arr = np.moveaxis(arr, thin, -1)                    # (H, W, D), thin axis last
        zooms = [float(z) for z in img.header.get_zooms()[:3]]
        zooms.append(zooms.pop(thin))                       # voxel sizes in the same order

        # Per-scan robust normalisation
        p1  = np.percentile(arr, 1)
        p99 = np.percentile(arr, 99)
        rng = p99 - p1
        if rng < 1e-6:
            logger.warning("%s plane of %s is blank or constant; it will be ignored.", plane, key)
            arr = np.zeros_like(arr)
        else:
            arr = np.clip((arr - p1) / rng, 0.0, 1.0)

        if self.target_shape is not None:
            arr = fit_volume(arr, zooms[:2], self.target_shape, label=f"{plane} plane of {key}")

        if self.cache_dir:
            np.save(self._cache_path(key, plane), arr)

        return arr  # (H, W, D) float32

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
        row  = self.df.iloc[idx]
        key  = self._row_key(row, self._row_path(row, "axi"))
        shape = tuple(self.target_shape)

        vols, valid = [], []
        for plane in PLANES:
            path = self._row_path(row, plane)
            arr = self._load_volume(path, key, plane) if path else np.zeros(shape, np.float32)
            ok = path is not None and float(arr.max()) > float(arr.min())   # blank planes carry nothing
            if self.augment and ok:
                arr = self._augment(arr)
            vols.append(torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).unsqueeze(0))
            valid.append(ok)

        valid_t = torch.tensor(valid, dtype=torch.bool)
        labels  = torch.from_numpy(self.plane_labels[idx]).long()
        labels[~valid_t] = IGNORE_LABEL
        return {
            "volume":       torch.stack(vols),                    # (3, 1, H, W, D)
            "valid":        valid_t,
            "plane_labels": labels,
            "label":        torch.tensor(int(row["label"]), dtype=torch.long),
            "scan_id":      key,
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
    df : pd.DataFrame (e.g. SwoopDataset.df) with axi/cor/sag paths and label columns
    target_shape : (H, W, D) each volume is resized to
    batch_size : scans per batch; each scan is three volumes, so keep this low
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
