"""
Dataset loader for the UCT Hyperfine Swoop data in its native flat layout.

Directory structure
-------------------
<data_root>/
    W1_LF/                      ← wave 1 (Khula)
        191_11173897_3M/
            5_T2_AXI.nii.gz
            6_T2_Weighted_FSE_SAG.nii.gz
            7_T2_Weighted_FSE_COR.nii.gz
        191_11173897_12M/
            ...
    W2_LF/                      ← wave 2 (SPACE)
        582_10001210_T1/
            ...

scan_name convention
--------------------
  {study_id}_{participant_id}_{timepoint}
  e.g.  191_11173897_3M   →  study=191, participant=11173897, tp=3M
        582_10001210_T1   →  study=582, participant=10001210, tp=T1

QC label Excel files
--------------------
Both files must have a 'scan_name' column that matches the directory name
exactly (this is the join key), plus a QC label column (see QC_COL below).

Three-class label mapping
-------------------------
  0 = Good
  1 = Unsure / Borderline
  2 = Poor   / Failed
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── label mapping ─────────────────────────────────────────────────────────────
RAW_TO_INT: dict[str, int] = {
    "good":        0,
    "passed":      0,
    "unsure":      1,
    "borderline":  1,
    "failed":      2,
    "poor":        2,
}
INT_TO_STR: dict[int, str] = {0: "Good", 1: "Unsure/Borderline", 2: "Poor"}
N_CLASSES = 3

# Default column name for the overall QC label in the Excel files
QC_COL = "QC_all_T2"

# Wave directory → dataset name
WAVE_TO_DATASET: dict[str, str] = {
    "W1_LF": "khula",
    "W2_LF": "space",
}

# Regex patterns to find each orientation's NIfTI inside a scan folder
_ORI_PATTERNS: dict[str, re.Pattern] = {
    "axi": re.compile(r"(?i)AXI"),
    "sag": re.compile(r"(?i)SAG"),
    "cor": re.compile(r"(?i)COR"),
}


def _normalise_label(raw: str) -> int:
    key = str(raw).strip().lower()
    if key not in RAW_TO_INT:
        raise ValueError(
            f"Unknown QC label '{raw}'. Expected one of: "
            + ", ".join(RAW_TO_INT.keys())
        )
    return RAW_TO_INT[key]


def _find_orientation(scan_dir: Path, ori: str) -> Optional[Path]:
    """Return the NIfTI path for a given orientation, or None."""
    pattern = _ORI_PATTERNS[ori]
    hits = [p for p in scan_dir.glob("*.nii.gz") if pattern.search(p.name)]
    if not hits:
        return None
    if len(hits) > 1:
        logger.warning(
            "Multiple %s files in %s — using first: %s", ori.upper(), scan_dir, hits[0].name
        )
    return hits[0]


def _parse_scan_name(scan_name: str) -> dict:
    """
    Parse scan_name into components.

    Returns dict with keys: study_id, participant_id, timepoint, dataset.
    dataset is inferred from the timepoint suffix convention:
      <digit>M  → Khula   (months)
      T<digit>  → SPACE   (visit number)
    Falls back gracefully if the pattern is unexpected.
    """
    parts = scan_name.split("_", 2)
    result = {
        "study_id":      parts[0] if len(parts) > 0 else "",
        "participant_id": parts[1] if len(parts) > 1 else scan_name,
        "timepoint":     parts[2] if len(parts) > 2 else "",
    }
    tp = result["timepoint"]
    if re.match(r"^\d+M$", tp, re.IGNORECASE):
        result["tp_type"] = "khula"      # e.g. 3M, 12M, 54M
    elif re.match(r"^T\d+$", tp, re.IGNORECASE):
        result["tp_type"] = "space"      # e.g. T1, T2, T3
    else:
        result["tp_type"] = "unknown"
    return result


# ── main class ────────────────────────────────────────────────────────────────

class SwoopDataset:
    """
    Loads Hyperfine Swoop scan paths and QC labels for the HYPERFIND project.

    Parameters
    ----------
    data_root : str | Path
        Directory that contains W1_LF/ and W2_LF/ subdirectories.
    label_files : list[str | Path]
        One or more Excel (.xlsx) QC label files.  Each must have a
        'scan_name' column that matches directory names exactly.
    qc_col : str
        Column in the label files holding the overall QC label
        (default: 'QC_all_T2').
    dataset_filter : list[str] | None
        If given, restrict to these datasets, e.g. ['khula'] or ['space'].
    require_all_orientations : bool
        If True (default), skip scans where any orientation NIfTI is missing.
        If False, include them with None for the missing path(s).
    """

    def __init__(
        self,
        data_root: str | Path,
        label_files: list[str | Path],
        qc_col: str = QC_COL,
        dataset_filter: Optional[list[str]] = None,
        require_all_orientations: bool = True,
    ):
        self.data_root = Path(data_root)
        self.qc_col = qc_col

        # ── load and merge all label files ────────────────────────────────────
        frames = []
        for lf in label_files:
            df = pd.read_excel(lf, dtype=str)
            df.columns = df.columns.str.strip()
            # Normalise scan_name column (strip whitespace)
            if "scan_name" not in df.columns:
                raise ValueError(
                    f"Label file {lf} has no 'scan_name' column. "
                    f"Found: {list(df.columns)}"
                )
            df["scan_name"] = df["scan_name"].str.strip()
            frames.append(df)

        labels_df = pd.concat(frames, ignore_index=True).drop_duplicates(
            subset=["scan_name"]
        )

        # Parse integer labels; drop rows with unrecognised labels
        def _safe_label(raw):
            try:
                return _normalise_label(raw)
            except ValueError:
                return np.nan

        labels_df["label"] = labels_df[qc_col].apply(_safe_label)
        n_bad = labels_df["label"].isna().sum()
        if n_bad:
            logger.warning(
                "%d rows have unrecognised QC labels and will be skipped.", n_bad
            )
        labels_df = labels_df.dropna(subset=["label"]).copy()
        labels_df["label"] = labels_df["label"].astype(int)

        # Build scan_name → label lookup
        label_lookup: dict[str, int] = dict(
            zip(labels_df["scan_name"], labels_df["label"])
        )

        # ── discover scan directories ─────────────────────────────────────────
        records = []
        missing_label = 0
        missing_files = 0

        for wave_dir, dataset_name in WAVE_TO_DATASET.items():
            wave_path = self.data_root / wave_dir
            if not wave_path.is_dir():
                logger.warning("Wave directory not found: %s", wave_path)
                continue

            if dataset_filter and dataset_name not in [
                d.lower() for d in dataset_filter
            ]:
                continue

            for scan_dir in sorted(wave_path.iterdir()):
                if not scan_dir.is_dir():
                    continue
                scan_name = scan_dir.name

                # Match to label
                if scan_name not in label_lookup:
                    logger.debug("No label for scan %s — skipping.", scan_name)
                    missing_label += 1
                    continue

                # Find orientation NIfTIs
                paths = {ori: _find_orientation(scan_dir, ori) for ori in _ORI_PATTERNS}
                missing_oris = [o for o, p in paths.items() if p is None]

                if missing_oris and require_all_orientations:
                    logger.warning(
                        "Scan %s missing orientation(s) %s — skipping.",
                        scan_name, missing_oris,
                    )
                    missing_files += 1
                    continue

                parsed = _parse_scan_name(scan_name)
                records.append(
                    {
                        "scan_name":      scan_name,
                        "participant_id": parsed["participant_id"],
                        "study_id":       parsed["study_id"],
                        "timepoint":      parsed["timepoint"],
                        "dataset":        dataset_name,
                        "scan_dir":       scan_dir,
                        "axi_path":       paths["axi"],
                        "sag_path":       paths["sag"],
                        "cor_path":       paths["cor"],
                        "label":          label_lookup[scan_name],
                    }
                )

        self.df = pd.DataFrame(records)

        logger.info(
            "SwoopDataset: %d scans loaded | %d skipped (no label) | "
            "%d skipped (missing NIfTI)",
            len(self.df), missing_label, missing_files,
        )
        if len(self.df) == 0:
            raise RuntimeError(
                "No scans loaded.  Check data_root and label_files paths, "
                "and that scan_name values match directory names."
            )

        # Log class distribution
        counts = self.df["label"].value_counts().sort_index()
        for cls, cnt in counts.items():
            logger.info("  %s: %d", INT_TO_STR[cls], cnt)

    # ── accessors ─────────────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.df)

    def __repr__(self) -> str:
        counts = self.df["label"].value_counts().sort_index()
        lines = [f"SwoopDataset({len(self.df)} scans)"]
        for ds in self.df["dataset"].unique():
            lines.append(f"  [{ds}]")
            sub = self.df[self.df["dataset"] == ds]
            for cls in sorted(sub["label"].unique()):
                lines.append(f"    {INT_TO_STR[cls]}: {(sub['label'] == cls).sum()}")
        return "\n".join(lines)

    @property
    def labels(self) -> np.ndarray:
        return self.df["label"].to_numpy()

    # ── participant-level stratified split ────────────────────────────────────

    def split(
        self,
        val_frac: float = 0.15,
        test_frac: float = 0.15,
        seed: int = 42,
        stratify: bool = True,
    ) -> tuple["SwoopDataset", "SwoopDataset", "SwoopDataset"]:
        """
        Return (train, val, test) views split at participant level to avoid
        data leakage (a participant's multiple timepoints stay together).
        """
        from sklearn.model_selection import train_test_split

        participants = self.df["participant_id"].unique()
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
        strat_tv = (
            part_label[np.isin(participants, p_trainval)] if stratify else None
        )
        p_train, p_val = train_test_split(
            p_trainval,
            test_size=val_frac_adj,
            random_state=seed,
            stratify=strat_tv,
        )

        def _view(parts):
            v = object.__new__(SwoopDataset)
            v.data_root  = self.data_root
            v.qc_col     = self.qc_col
            v.df = self.df[
                self.df["participant_id"].isin(parts)
            ].reset_index(drop=True)
            return v

        return _view(p_train), _view(p_val), _view(p_test)
