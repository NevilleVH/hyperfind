"""
Loading of synthetic Poor scans for use in training.

``scripts/generate_synthetic.py`` writes corrupted copies of Good scans plus a
label TSV.  This module turns that TSV into rows that can be appended to a
training DataFrame (``SwoopDataset.df``).

Each synthetic scan is a full scan: ``axi_path``, ``cor_path`` and ``sag_path``
(the corrupted plane is a new file, the other two are the source scan's real
volumes) plus per-orientation labels ``qc_axi`` / ``qc_cor`` / ``qc_sag`` (Poor
for the corrupted plane, Good for the others).  Models read them like any real
row.  A TSV from an older generator that only has ``axi_path`` still loads;
Model B will refuse it and ask for regeneration.

Leakage: a synthetic scan is a corrupted copy of a real scan, so it must never
be trained on if its *source participant* is in the validation or test split
(the model would see that child's anatomy labelled Poor in training and Good in
evaluation).  ``load_synthetic_rows`` therefore keeps only rows whose
participant is in the training split.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

from hyperfind.data.age_filter import check_age_range, in_age_range
from hyperfind.data.swoop_dataset import IGNORE_LABEL, RAW_TO_INT

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = ("scan_name", "participant_id", "qc_label", "axi_path")
KINDS = ("motion", "fov")      # values of the TSV's ``corruption_kind`` column


def load_synthetic_rows(
    tsv_path: str | Path,
    train_participants: Optional[Iterable] = None,
    max_scans: Optional[int] = None,
    seed: int = 0,
    kinds: Optional[Iterable[str]] = None,
    age_range=None,
) -> pd.DataFrame:
    """
    Read a synthetic-label TSV and return rows ready to append to the training set.

    Parameters
    ----------
    tsv_path : str | Path
        TSV written by ``scripts/generate_synthetic.py``.
    train_participants : iterable | None
        Participant IDs in the training split.  Rows from any other participant
        are dropped (see module docstring).  Pass None to keep everything.
    kinds : iterable of "motion" / "fov" | None
        Keep only rows made by these corruptions (the TSV's ``corruption_kind`` column), applied
        after the leakage filter and before ``max_scans``.  TSVs written before FOV truncation existed
        have no such column; all their rows are motion.  Asking for a kind that leaves no rows is an
        error, so a run cannot silently train without synthetic scans.  None keeps every kind.
    age_range : (low, high) | None
        Keep only copies of scans inside this age range in months (``data.age_range_months``), going by the TSV's
        ``source_scan`` column.  Without it, a copy of a scan that the age filter removed could still be trained on.
    max_scans : int | None
        Keep at most this many synthetic scans, drawn at random (``seed``) from those that
        remain after the leakage and kind filters.  Lets one generated set serve a dose-response
        comparison.  None keeps them all.
    seed : int
        Seed of that draw; use the split seed so every run of a comparison gets the same scans.

    Returns
    -------
    pd.DataFrame with an integer ``label`` column (0/1/2), unique ``scan_name``
    values and string ``participant_id`` values.  May be empty.

    Raises
    ------
    FileNotFoundError if the TSV does not exist: a configured-but-missing file is
    an error rather than a silent "train without augmentation".
    """
    tsv_path = Path(tsv_path)
    if not tsv_path.is_file():
        raise FileNotFoundError(f"synthetic_label_file not found: {tsv_path}")

    df = pd.read_csv(tsv_path, sep="\t", dtype=str, keep_default_na=False)
    if "axi_path" not in df.columns and "scan_path" in df.columns:
        df = df.rename(columns={"scan_path": "axi_path"})
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"{tsv_path} is missing column(s) {missing}; found {list(df.columns)}. "
            "Regenerate it with scripts/generate_synthetic.py."
        )

    df["label"] = df["qc_label"].str.strip().str.lower().map(RAW_TO_INT)
    bad = df["label"].isna()
    if bad.any():
        logger.warning("Dropping %d synthetic rows with unrecognised qc_label.", int(bad.sum()))
        df = df[~bad].copy()
    df["label"] = df["label"].astype(int)

    # per-orientation labels (absent in older TSVs -> IGNORE_LABEL)
    for o in ("axi", "cor", "sag"):
        col = f"qc_{o}"
        if col in df.columns:
            lab = df[col].str.strip().str.lower().map(RAW_TO_INT)
            df[f"label_{o}"] = lab.fillna(IGNORE_LABEL).astype(int)
        else:
            df[f"label_{o}"] = IGNORE_LABEL

    if df["scan_name"].duplicated().any():
        dups = df.loc[df["scan_name"].duplicated(), "scan_name"].head(3).tolist()
        raise ValueError(f"Duplicate scan_name values in {tsv_path}, e.g. {dups}")

    path_cols = [c for c in ("axi_path", "cor_path", "sag_path") if c in df.columns]
    absent = pd.Series(False, index=df.index)
    for c in path_cols:
        absent |= ~df[c].map(lambda p: Path(p).is_file())
    if absent.any():
        first = df[absent].iloc[0]
        logger.warning(
            "Dropping %d synthetic rows whose NIfTI file is missing (first: %s).",
            int(absent.sum()), first[[c for c in path_cols if not Path(first[c]).is_file()][0]],
        )
        df = df[~absent]

    if train_participants is not None:
        allowed = {str(p) for p in train_participants}
        keep = df["participant_id"].isin(allowed)
        if (~keep).any():
            logger.info(
                "Excluding %d synthetic scans derived from validation/test participants "
                "(avoids leakage); keeping %d.", int((~keep).sum()), int(keep.sum()),
            )
        df = df[keep]

    if check_age_range(age_range) is not None and not df.empty:
        if "source_scan" not in df.columns:
            raise ValueError(f"{tsv_path} has no source_scan column, so data.age_range_months cannot be applied to it. "
                             "Regenerate it with scripts/generate_synthetic.py.")
        keep = in_age_range(df["source_scan"], age_range)
        if (~keep).any():
            logger.info("Excluding %d synthetic scans made from scans outside %s months; keeping %d.",
                        int((~keep).sum()), list(age_range), int(keep.sum()))
        df = df[keep]

    if kinds is not None:
        kinds = [kinds] if isinstance(kinds, str) else list(kinds)
        unknown = sorted(set(kinds) - set(KINDS))
        if unknown or not kinds:
            raise ValueError(f"synthetic kinds must be a non-empty subset of {KINDS}, got {kinds}")
        if "corruption_kind" in df.columns:
            have = df["corruption_kind"].str.strip().str.lower()
        else:
            have = pd.Series("motion", index=df.index)         # TSVs from before FOV truncation
        logger.info("Synthetic scans by kind before filtering: %s", have.value_counts().to_dict())
        df = df[have.isin(kinds)]
        if df.empty:
            raise ValueError(
                f"synthetic_kinds={kinds} leaves no synthetic scans in {tsv_path} "
                f"(after the leakage filter); available kinds: {sorted(have.unique())}."
            )

    if max_scans is not None:
        if max_scans < 0:
            raise ValueError(f"synthetic max_scans must be >= 0, got {max_scans}")
        if len(df) > max_scans:
            logger.info("Using %d of %d synthetic scans (seed %d).", max_scans, len(df), seed)
            df = df.sample(n=max_scans, random_state=seed).sort_index()

    return df.reset_index(drop=True)
