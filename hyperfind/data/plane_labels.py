"""Per-plane (axial / coronal / sagittal) QC labels, shared by Models A and C."""

from __future__ import annotations

import logging

import numpy as np

from hyperfind.data.swoop_dataset import IGNORE_LABEL

logger = logging.getLogger(__name__)

PLANES = ("axi", "cor", "sag")


def plane_labels(df, overall: np.ndarray) -> np.ndarray:
    """
    (n, 3) per-plane labels from ``label_axi/cor/sag`` (``IGNORE_LABEL`` where absent).

    The overall label is the worst of the three planes, so where a plane label is
    missing but the scan is Good overall, every plane is Good and is filled in.  For
    any other overall label a missing plane label cannot be inferred and stays ignored.
    """
    cols = []
    for plane in PLANES:
        col = f"label_{plane}"
        cols.append(df[col].fillna(IGNORE_LABEL).to_numpy(dtype=int) if col in df.columns
                    else np.full(len(df), IGNORE_LABEL, dtype=int))
    planes = np.stack(cols, axis=1)
    fill = (planes == IGNORE_LABEL) & (np.asarray(overall)[:, None] == 0)
    if fill.any():
        logger.info("Inferred %d per-plane labels (Good) from overall-Good scans.", int(fill.sum()))
    planes[fill] = 0
    return planes
