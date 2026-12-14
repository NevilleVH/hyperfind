"""
Predictions files: one row per scan with its rated grade and the model's probability for each grade.

    scan_id, label, p_good, p_unsure, p_poor [, participant_id] [, <any strata column, e.g. age_group>]

``label`` is 0 (Good), 1 (Unsure/Borderline) or 2 (Poor).  ``participant_id`` is what the bootstrap resamples;
when absent it is taken from the scan name ``{study}_{participant}_{visit}`` as ``{study}_{participant}``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from hyperfind.evaluation.metrics import point_metrics

logger = logging.getLogger(__name__)

PROBA_COLUMNS = ("p_good", "p_unsure", "p_poor")


def participant_from_scan_name(scan_id: str) -> str:
    """'191_11173897_3M' -> '191_11173897'."""
    return "_".join(str(scan_id).split("_")[:2])


def save_predictions(
    path: str | Path,
    scan_ids: Sequence[str],
    y: np.ndarray,
    proba: np.ndarray,
    participant_ids: Optional[Sequence[str]] = None,
    **extra_columns: Sequence,
) -> Path:
    """Write a predictions file; ``extra_columns`` (e.g. age_group=[...]) are written as they are."""
    proba = np.asarray(proba, float)
    df = pd.DataFrame({"scan_id": list(scan_ids), "label": np.asarray(y, int)})
    for k, name in enumerate(PROBA_COLUMNS):
        df[name] = proba[:, k]
    if participant_ids is not None:
        df["participant_id"] = list(participant_ids)
    for name, values in extra_columns.items():
        df[name] = list(values)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax (float64)."""
    z = np.asarray(logits, float)
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def export_predictions(
    run_dir: str | Path,
    split: str,
    scan_ids: Sequence[str],
    y: np.ndarray,
    proba: np.ndarray,
) -> dict[str, float]:
    """
    Write ``<run_dir>/predictions_<split>.csv`` and return the protocol metrics of those predictions.

    Every training script ends with this call for its validation and test scans, so that all models
    produce the same files (input to ``hyperfind.evaluation.evaluate``) and the same ``protocol_metrics``
    block in ``results.json``.  ``proba`` is (n, 3): the probability of each overall grade.
    """
    path = save_predictions(Path(run_dir) / f"predictions_{split}.csv", scan_ids, y, proba)
    logger.info("%s predictions saved to %s", split, path)
    return point_metrics(np.asarray(y, int), np.asarray(proba, float))


def load_predictions(path: str | Path) -> pd.DataFrame:
    """Read a predictions file and check it; adds ``participant_id`` if missing."""
    df = pd.read_csv(path)
    missing = [c for c in ("scan_id", "label", *PROBA_COLUMNS) if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    if df["scan_id"].duplicated().any():
        raise ValueError(f"{path}: duplicate scan_id values")
    if "participant_id" not in df.columns:
        df["participant_id"] = df["scan_id"].map(participant_from_scan_name)
    return df
