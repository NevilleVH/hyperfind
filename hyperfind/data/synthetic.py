"""
Loading of synthetic Poor scans for use in training.

``scripts/generate_synthetic.py`` writes corrupted copies of Good scans plus a
label TSV.  This module turns that TSV into rows that can be appended to a
training DataFrame (``SwoopDataset.df``).

Synthetic scans carry a single (corrupted axial) volume.  Models A and C read
``axi_path`` directly.  Model B needs all three orientations, so
``attach_native_orientations`` completes each synthetic row with the *real*
coronal and sagittal volumes of its source scan (the generator records it in
``source_scan``) and sets per-orientation labels: axial = the synthetic label
(Poor), coronal/sagittal = Good (the source scan is Good overall, hence in every plane).  That is
consistent with the overall label being the worst of the three orientations.
A TSV that already has ``cor_path`` / ``sag_path`` columns (a future per-orientation
generator) is used as is.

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

import numpy as np
import pandas as pd

from hyperfind.data.swoop_dataset import IGNORE_LABEL, RAW_TO_INT

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = ("scan_name", "participant_id", "qc_label", "axi_path")


def load_synthetic_rows(
    tsv_path: str | Path,
    train_participants: Optional[Iterable] = None,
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

    if df["scan_name"].duplicated().any():
        dups = df.loc[df["scan_name"].duplicated(), "scan_name"].head(3).tolist()
        raise ValueError(f"Duplicate scan_name values in {tsv_path}, e.g. {dups}")

    absent = ~df["axi_path"].map(lambda p: Path(p).is_file())
    if absent.any():
        logger.warning(
            "Dropping %d synthetic rows whose NIfTI file is missing (first: %s).",
            int(absent.sum()), df.loc[absent, "axi_path"].iloc[0],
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

    return df.reset_index(drop=True)


def attach_native_orientations(synth: pd.DataFrame, real: pd.DataFrame) -> pd.DataFrame:
    """
    Give synthetic rows the coronal/sagittal volumes and per-orientation labels Model B needs.

    Parameters
    ----------
    synth : output of ``load_synthetic_rows``.
    real : the real *training* rows (``SwoopDataset.df``), used to look up
        each synthetic scan's ``source_scan``.

    Rows whose source scan cannot be found are dropped with a warning.
    """
    if synth.empty:
        return synth
    out = synth.copy()
    have_native = {"cor_path", "sag_path"} <= set(out.columns)
    if not have_native:
        if "source_scan" not in out.columns:
            raise ValueError(
                "Model B needs coronal/sagittal volumes for synthetic scans: the TSV has "
                "neither cor_path/sag_path nor a source_scan column. Regenerate it with "
                "scripts/generate_synthetic.py."
            )
        src = real.set_index("scan_name")
        found = out["source_scan"].isin(src.index)
        if (~found).any():
            logger.warning(
                "Dropping %d synthetic scans whose source scan is not in the training set "
                "(first: %s).", int((~found).sum()), out.loc[~found, "source_scan"].iloc[0],
            )
            out = out[found].copy()
        s = src.loc[out["source_scan"]]
        out["cor_path"] = s["cor_path"].to_numpy()
        out["sag_path"] = s["sag_path"].to_numpy()
        # An overall-Good source is Good in every plane (overall = worst of planes), even
        # if its per-orientation labels are absent; otherwise use the source's own labels.
        good = (s["label"].to_numpy() == 0)
        out["label_cor"] = np.where(good, 0, s["label_cor"].to_numpy())
        out["label_sag"] = np.where(good, 0, s["label_sag"].to_numpy())
    for o in ("cor", "sag"):
        if f"label_{o}" not in out.columns:
            out[f"label_{o}"] = IGNORE_LABEL
    out["label_axi"] = out["label"]            # the corrupted plane carries the synthetic label
    for o in ("axi", "cor", "sag"):
        out[f"label_{o}"] = out[f"label_{o}"].fillna(IGNORE_LABEL).astype(int)
    return out.reset_index(drop=True)
