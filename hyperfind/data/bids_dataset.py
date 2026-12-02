"""
BIDS dataset loader for HYPERFIND.

Expects a BIDS root with:
  - sub-*/ses-*/anat/*_T2w.nii.gz   (Hyperfine Swoop scans)
  - participants.tsv  or  a sidecar TSV  with QC labels

QC label convention (three-class):
  0 = Good
  1 = Unsure/Borderline
  2 = Poor

The label file is a TSV with at minimum:
  participant_id, session_id, qc_label
where qc_label is one of: Good, Unsure, Borderline, Poor
(Unsure and Borderline are treated identically → class 1)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import nibabel as nib
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── label mapping ─────────────────────────────────────────────────────────────
RAW_TO_INT = {
    "good":        0,
    "unsure":      1,
    "borderline":  1,
    "poor":        2,
}
INT_TO_STR = {0: "Good", 1: "Unsure/Borderline", 2: "Poor"}
N_CLASSES = 3


def _normalise_label(raw: str) -> int:
    key = raw.strip().lower()
    if key not in RAW_TO_INT:
        raise ValueError(
            f"Unknown QC label '{raw}'. Expected one of: "
            + ", ".join(RAW_TO_INT.keys())
        )
    return RAW_TO_INT[key]


# ── BIDS helpers ───────────────────────────────────────────────────────────────

def _find_t2w(bids_root: Path, sub: str, ses: Optional[str]) -> Optional[Path]:
    """Return path to T2w NIfTI for a given subject/session, or None."""
    if ses:
        pattern = f"sub-{sub}/ses-{ses}/anat/*_T2w.nii.gz"
    else:
        pattern = f"sub-{sub}/anat/*_T2w.nii.gz"
    hits = sorted(bids_root.glob(pattern))
    if not hits:
        return None
    if len(hits) > 1:
        logger.warning("Multiple T2w files for sub-%s ses-%s; using first.", sub, ses)
    return hits[0]


# ── main class ────────────────────────────────────────────────────────────────

class BIDSDataset:
    """
    Loads scan paths and QC labels from a BIDS dataset.

    Parameters
    ----------
    bids_root : str | Path
        Root of the BIDS dataset.
    label_file : str | Path
        TSV with columns: participant_id, session_id (optional), qc_label.
        participant_id must match BIDS sub-* convention (with or without "sub-" prefix).
    study_filter : list[str] | None
        If given, only include participants whose 'study' column matches
        one of the listed values (e.g. ["khula", "space"]).
    """

    def __init__(
        self,
        bids_root: str | Path,
        label_file: str | Path,
        study_filter: Optional[list[str]] = None,
    ):
        self.bids_root = Path(bids_root)
        self.label_file = Path(label_file)

        df = pd.read_csv(self.label_file, sep="\t", dtype=str)
        df.columns = df.columns.str.strip().str.lower()

        # Normalise participant_id → strip "sub-" prefix for matching
        df["participant_id"] = (
            df["participant_id"].str.strip().str.removeprefix("sub-")
        )

        if "session_id" not in df.columns:
            df["session_id"] = None
        else:
            df["session_id"] = df["session_id"].str.strip().str.removeprefix("ses-")

        if study_filter:
            if "study" not in df.columns:
                logger.warning("study_filter provided but no 'study' column in label file.")
            else:
                df = df[df["study"].str.lower().isin([s.lower() for s in study_filter])]

        # Parse integer labels
        df["label"] = df["qc_label"].apply(_normalise_label)

        # Resolve scan paths
        records = []
        missing = 0
        for _, row in df.iterrows():
            sub = row["participant_id"]
            ses = row["session_id"] if pd.notna(row["session_id"]) else None
            path = _find_t2w(self.bids_root, sub, ses)
            if path is None:
                logger.debug("No T2w found for sub-%s ses-%s — skipping.", sub, ses)
                missing += 1
                continue
            records.append(
                {
                    "participant_id": sub,
                    "session_id": ses,
                    "scan_path": path,
                    "label": int(row["label"]),
                    "study": row.get("study", ""),
                    "age_months": row.get("age_months", np.nan),
                }
            )

        self.df = pd.DataFrame(records)

        logger.info(
            "BIDSDataset: %d scans loaded, %d skipped (no NIfTI found).",
            len(self.df), missing,
        )
        if len(self.df) == 0:
            raise RuntimeError(
                "No scans found. Check bids_root and label_file paths."
            )

    # ── convenience accessors ─────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.df)

    def __repr__(self) -> str:
        counts = self.df["label"].value_counts().sort_index()
        lines = [f"BIDSDataset({len(self.df)} scans)"]
        for cls, count in counts.items():
            lines.append(f"  {INT_TO_STR[cls]}: {count}")
        return "\n".join(lines)

    def load_nifti(self, idx: int) -> tuple[np.ndarray, nib.Nifti1Image]:
        """Load scan at index as (array, nifti_img)."""
        row = self.df.iloc[idx]
        img = nib.load(row["scan_path"])
        return img.get_fdata(dtype=np.float32), img

    @property
    def labels(self) -> np.ndarray:
        return self.df["label"].to_numpy()

    @property
    def paths(self) -> list[Path]:
        return self.df["scan_path"].tolist()

    def split(
        self,
        val_frac: float = 0.15,
        test_frac: float = 0.15,
        seed: int = 42,
        stratify: bool = True,
    ) -> tuple["BIDSDataset", "BIDSDataset", "BIDSDataset"]:
        """
        Return (train, val, test) BIDSDataset views with stratified splitting.
        Splits are done at participant level to prevent data leakage.
        """
        from sklearn.model_selection import train_test_split

        participants = self.df["participant_id"].unique()
        # Map participant → majority label (for stratification)
        part_label = (
            self.df.groupby("participant_id")["label"]
            .agg(lambda x: x.mode()[0])
            .reindex(participants)
            .to_numpy()
        )

        strat = part_label if stratify else None
        p_trainval, p_test = train_test_split(
            participants,
            test_size=test_frac,
            random_state=seed,
            stratify=strat,
        )
        val_frac_adj = val_frac / (1 - test_frac)
        strat_tv = part_label[np.isin(participants, p_trainval)] if stratify else None
        p_train, p_val = train_test_split(
            p_trainval,
            test_size=val_frac_adj,
            random_state=seed,
            stratify=strat_tv,
        )

        def _view(parts):
            v = object.__new__(BIDSDataset)
            v.bids_root = self.bids_root
            v.label_file = self.label_file
            v.df = self.df[self.df["participant_id"].isin(parts)].reset_index(drop=True)
            return v

        return _view(p_train), _view(p_val), _view(p_test)
