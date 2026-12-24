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
    "bad":         2,       # per-orientation columns use good / unsure / bad
}
INT_TO_STR: dict[int, str] = {0: "Good", 1: "Unsure/Borderline", 2: "Poor"}
N_CLASSES = 3

# Default column name for the overall QC label in the Excel files
QC_COL = "QC_all_T2"

# Per-orientation QC columns (good / unsure / bad); -1 marks "no label"
ORI_QC_COLS: dict[str, str] = {
    "axi": "quality_AXI_T2",
    "cor": "quality_COR_T2",
    "sag": "quality_SAG_T2",
}
IGNORE_LABEL = -1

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


def select_subset(
    df: pd.DataFrame,
    max_scans: int,
    seed: int = 42,
    min_participants_per_class: int = 3,
) -> pd.DataFrame:
    """
    Pick a small, class-balanced-ish subset of scans for quick local runs.

    Selection is at **participant level** (all of a participant's timepoints
    are kept together), so a subset never splits a child across train/val/test
    after it is later split.  Participants are labelled by their most common
    scan label.  To keep rare classes (e.g. Poor) present even in tiny subsets,
    the first ``min_participants_per_class`` participants of every class are
    taken round-robin (rarest class first); the rest of the budget is filled at
    random, which preserves the natural class proportions.

    The result never exceeds ``max_scans`` scans.  It is deterministic for a
    given ``seed``.
    """
    if max_scans < 1:
        raise ValueError(f"max_scans must be >= 1, got {max_scans}")

    rng = np.random.default_rng(seed)
    grp = df.groupby("participant_id")
    part = pd.DataFrame({
        "label": grp["label"].agg(lambda x: x.mode()[0]),
        "n": grp.size(),
    })

    pools: dict[int, list] = {}
    for cls, sub in part.groupby("label"):
        ids = sub.index.to_numpy(copy=True)
        rng.shuffle(ids)
        pools[int(cls)] = list(ids)
    class_order = sorted(pools, key=lambda c: len(pools[c]))   # rarest first

    chosen: list = []
    total = 0

    def _try_add(pid) -> None:
        nonlocal total
        n = int(part.at[pid, "n"])
        if total + n <= max_scans:       # total only grows, so a miss never fits later
            chosen.append(pid)
            total += n

    for _ in range(min_participants_per_class):
        for cls in class_order:
            if pools[cls]:
                _try_add(pools[cls].pop(0))

    remaining = [p for c in class_order for p in pools[c]]
    order = rng.permutation(len(remaining))
    for i in order:
        _try_add(remaining[i])

    if not chosen:
        raise ValueError(
            f"max_scans={max_scans} is smaller than the number of scans of every "
            "participant; increase it."
        )
    return df[df["participant_id"].isin(chosen)].reset_index(drop=True)


def _split_participants(participants, test_size, seed, strat):
    """train_test_split that falls back to an unstratified split when a class
    is too small to stratify (common for very small local subsets)."""
    from sklearn.model_selection import train_test_split

    try:
        return train_test_split(
            participants, test_size=test_size, random_state=seed, stratify=strat
        )
    except ValueError as e:
        if strat is None:
            raise
        logger.warning(
            "Stratified split not possible (%s); falling back to a random "
            "participant-level split.", e,
        )
        return train_test_split(participants, test_size=test_size, random_state=seed)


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
    max_scans : int | None
        If set, keep only about this many scans (never more) chosen at
        participant level, with rare classes kept represented.  Intended for
        quick local runs on a small subset; see ``select_subset``.
    subset_seed : int
        Seed for the subset selection (independent of the split seed).
    """

    def __init__(
        self,
        data_root: str | Path,
        label_files: list[str | Path],
        qc_col: str = QC_COL,
        dataset_filter: Optional[list[str]] = None,
        require_all_orientations: bool = True,
        max_scans: Optional[int] = None,
        subset_seed: int = 42,
        orientation_qc_cols: Optional[dict[str, str]] = None,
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

        # Per-orientation labels (axi / cor / sag), IGNORE_LABEL where absent
        ori_cols = {**ORI_QC_COLS, **(orientation_qc_cols or {})}
        ori_lookup: dict[str, dict[str, int]] = {}
        for ori, col in ori_cols.items():
            if col not in labels_df.columns:
                logger.warning(
                    "Per-orientation column '%s' not found; %s labels will be "
                    "missing (auxiliary per-orientation training disabled for it).",
                    col, ori,
                )
                ori_lookup[ori] = {}
                continue
            parsed_ori = {}
            for name, raw in zip(labels_df["scan_name"], labels_df[col]):
                try:
                    parsed_ori[name] = _normalise_label(raw)
                except ValueError:
                    parsed_ori[name] = IGNORE_LABEL
            ori_lookup[ori] = parsed_ori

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
                        **{
                            f"label_{ori}": ori_lookup[ori].get(scan_name, IGNORE_LABEL)
                            for ori in ORI_QC_COLS
                        },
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

        # Sanity check: the overall label is expected to be the worst of the
        # per-orientation labels (true for 100% of the Khula labels inspected).
        ori_df = self.df[[f"label_{o}" for o in ORI_QC_COLS]]
        complete = (ori_df != IGNORE_LABEL).all(axis=1)
        if complete.any():
            mismatch = int((ori_df[complete].max(axis=1) != self.df.loc[complete, "label"]).sum())
            if mismatch:
                logger.warning(
                    "%d of %d scans have an overall label that is not the worst of "
                    "their per-orientation labels.", mismatch, int(complete.sum()),
                )
        for o in ORI_QC_COLS:
            n_missing = int((self.df[f"label_{o}"] == IGNORE_LABEL).sum())
            if n_missing:
                logger.info("%d scans have no %s per-orientation label.", n_missing, o)

        # Log class distribution
        counts = self.df["label"].value_counts().sort_index()
        for cls, cnt in counts.items():
            logger.info("  %s: %d", INT_TO_STR[cls], cnt)

        # Optional small subset for quick local runs (applied before splitting)
        if max_scans is not None and max_scans < len(self.df):
            n_all = len(self.df)
            self.df = select_subset(self.df, max_scans, seed=subset_seed)
            logger.info(
                "Subset: using %d of %d scans (%d participants) — max_scans=%d",
                len(self.df), n_all, self.df["participant_id"].nunique(), max_scans,
            )
            for cls, cnt in self.df["label"].value_counts().sort_index().items():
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
        participants = self.df["participant_id"].unique()
        part_label = (
            self.df.groupby("participant_id")["label"]
            .agg(lambda x: x.mode()[0])
            .reindex(participants)
            .to_numpy()
        )

        strat = part_label if stratify else None
        p_trainval, p_test = _split_participants(
            participants, test_frac, seed, strat
        )
        val_frac_adj = val_frac / (1 - test_frac)
        strat_tv = (
            part_label[np.isin(participants, p_trainval)] if stratify else None
        )
        p_train, p_val = _split_participants(
            p_trainval, val_frac_adj, seed, strat_tv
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

    def fold_split(
        self,
        n_folds: int,
        fold: int,
        inner_val_frac: float = 0.10,
        test_frac: float = 0.15,
        seed: int = 42,
    ) -> tuple["SwoopDataset", "SwoopDataset", "SwoopDataset"]:
        """
        Return (train, val, held_out) views for fold ``fold`` of an ``n_folds``-fold cross-validation.

        The sealed test participants are carved off first, exactly as in ``split`` (same ``seed``, same
        participants), and never appear in any view.  The remaining participants are divided into
        ``n_folds`` folds, stratified on each participant's modal grade; ``held_out`` is fold ``fold``.
        ``val`` is ``inner_val_frac`` of the other folds' participants: it picks the checkpoint and stops
        the training, so that the held-out fold only ever produces predictions (a checkpoint chosen on
        the fold being scored would make the pooled out-of-fold results optimistic).  Participants stay
        together in one view, so a child's several visits never straddle a boundary.
        """
        from sklearn.model_selection import KFold, StratifiedKFold

        if not isinstance(n_folds, int) or n_folds < 2:
            raise ValueError(f"data.n_folds must be an integer >= 2, got {n_folds!r}")
        if not isinstance(fold, int) or not 0 <= fold < n_folds:
            raise ValueError(f"data.fold must be an integer in [0, {n_folds - 1}], got {fold!r}")
        if not 0.0 < inner_val_frac < 0.5:
            raise ValueError(f"data.inner_val_frac must be in (0, 0.5), got {inner_val_frac!r}")

        participants = self.df["participant_id"].unique()
        part_label = pd.Series(
            self.df.groupby("participant_id")["label"].agg(lambda x: x.mode()[0]).reindex(participants).to_numpy(),
            index=participants,
        )
        p_trainval, _ = _split_participants(participants, test_frac, seed, part_label.to_numpy())
        lab = part_label.reindex(p_trainval).to_numpy()      # labels in p_trainval's own order

        try:
            splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
            parts = list(splitter.split(p_trainval, lab))
        except ValueError as e:
            logger.warning("Stratified folds not possible (%s); using random participant folds.", e)
            parts = list(KFold(n_splits=n_folds, shuffle=True, random_state=seed).split(p_trainval))
        rest_idx, held_idx = parts[fold]
        p_rest, p_held = p_trainval[rest_idx], p_trainval[held_idx]
        p_train, p_val = _split_participants(p_rest, inner_val_frac, seed, part_label.reindex(p_rest).to_numpy())

        def _view(parts_):
            v = object.__new__(SwoopDataset)
            v.data_root = self.data_root
            v.qc_col = self.qc_col
            v.df = self.df[self.df["participant_id"].isin(parts_)].reset_index(drop=True)
            return v

        return _view(p_train), _view(p_val), _view(p_held)
