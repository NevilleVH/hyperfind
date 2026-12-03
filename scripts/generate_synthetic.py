"""
Offline synthetic Poor scan generation script.

Usage
-----
python -m scripts.generate_synthetic --config configs/synthetic.yaml   # run from the repo root

What it does
------------
1. Load all Good scans from the Swoop dataset (W1_LF / W2_LF + QC label files)
2. For each Good scan's axial volume generate cfg.n_synthetic corrupted copies
   (each source scan gets its own seed, so corruptions differ between scans
   but are reproducible)
3. Save them as NIfTIs alongside a label TSV (qc_label = Poor)
4. Optionally validate: compare IQM distributions of synthetic Poor
   scans against real Poor scans and log the overlap to TensorBoard

To train on the result, set ``data.synthetic_label_file`` in the Model B / C
config to the TSV.  Only synthetic scans whose source participant is in the
training split are used (see hyperfind/data/synthetic.py).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import zlib
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from torch.utils.tensorboard import SummaryWriter

from hyperfind.data.swoop_dataset import SwoopDataset
from hyperfind.data.kspace_corruption import CorruptionConfig, generate_synthetic_poor
from hyperfind.features.iqm import FEATURE_NAMES, extract_iqms
from hyperfind.utils.config import add_config_args, load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── IQM overlap validation ────────────────────────────────────────────────────

def _iqm_overlap(real_poor_iqms: np.ndarray, synth_poor_iqms: np.ndarray) -> dict[str, float]:
    """
    For each IQM, compute the Bhattacharyya coefficient between the
    real Poor and synthetic Poor distributions.

    BC = 1  → distributions identical
    BC = 0  → no overlap at all

    Returns a dict {feature_name: bc_coefficient}.
    """
    results = {}
    for i, name in enumerate(FEATURE_NAMES):
        real  = real_poor_iqms[:, i]
        synth = synth_poor_iqms[:, i]

        # Shared histogram bins
        all_vals = np.concatenate([real, synth])
        lo, hi = np.percentile(all_vals, 1), np.percentile(all_vals, 99)
        if hi <= lo:
            results[name] = 1.0
            continue
        bins = np.linspace(lo, hi, 30)

        h_real,  _ = np.histogram(real,  bins=bins, density=True)
        h_synth, _ = np.histogram(synth, bins=bins, density=True)

        bin_width = bins[1] - bins[0]
        bc = float(np.sum(np.sqrt(h_real * h_synth + 1e-12)) * bin_width)
        results[name] = min(bc, 1.0)

    return results


def _scan_seed(base_seed: int, scan_name: str) -> int:
    """
    Deterministic per-scan seed.  generate_synthetic_poor() re-seeds its RNG on
    every call, so using the same seed for every scan would give every synthetic
    Poor scan the *same* shifts/rotations/drift.  Hashing the scan name keeps runs
    reproducible without depending on scan order or on which subset is loaded.
    """
    return (int(base_seed) * 1_000_003 + zlib.crc32(scan_name.encode())) % (2**32)


# ── main ─────────────────────────────────────────────────────────────────────

def main(cfg: dict):
    out_dir  = Path(cfg["output"]["synthetic_dir"])
    run_dir  = Path(cfg["output"].get("run_dir", out_dir / "tb_logs"))
    out_dir.mkdir(parents=True, exist_ok=True)

    writer = SummaryWriter(log_dir=str(run_dir))

    # ── dataset ───────────────────────────────────────────────────────────────
    seed = cfg.get("seed", 42)
    ds = SwoopDataset(
        data_root=cfg["data"]["data_root"],
        label_files=cfg["data"]["label_files"],
        qc_col=cfg["data"].get("qc_col", "QC_all_T2"),
        dataset_filter=cfg["data"].get("dataset_filter"),
        max_scans=cfg["data"].get("max_scans"),
        subset_seed=seed,
    )

    good_df = ds.df[ds.df["label"] == 0].reset_index(drop=True)
    poor_df = ds.df[ds.df["label"] == 2].reset_index(drop=True)
    logger.info("Good scans available for corruption: %d", len(good_df))
    logger.info("Real Poor scans (for validation):    %d", len(poor_df))

    # ── corruption config ─────────────────────────────────────────────────────
    cc = cfg["corruption"]
    corruption_cfg = CorruptionConfig(
        corruption_type=cc.get("corruption_type", "both"),
        phase_encode_axis=cc.get("phase_encode_axis", 1),
        corruption_fraction=cc.get("corruption_fraction", 0.20),
        max_shift_voxels=cc.get("max_shift_voxels", 4),
        max_rotation_deg=cc.get("max_rotation_deg", 3.0),
        drift_max_phase_rad=cc.get("drift_max_phase_rad", 1.5),
        n_synthetic=cc.get("n_synthetic", 1),
        seed=seed,
    )
    logger.info("Corruption config: %s", corruption_cfg)

    # ── generate ──────────────────────────────────────────────────────────────
    new_rows = []
    for idx, row in good_df.iterrows():
        img = nib.load(row["axi_path"])
        source_id = row["scan_name"]            # unique per scan, e.g. 191_11173897_3M

        saved_paths = generate_synthetic_poor(
            source_img=img,
            cfg=dataclasses.replace(corruption_cfg, seed=_scan_seed(seed, source_id)),
            output_dir=out_dir,
            source_id=source_id,
        )

        for path in saved_paths:
            new_rows.append({
                "scan_name":      path.name.removesuffix(".nii.gz"),   # unique
                "participant_id": row["participant_id"],
                "study_id":       row["study_id"],
                "timepoint":      row["timepoint"],
                "dataset":        row["dataset"],
                "qc_label":       "Poor",
                "axi_path":       str(path),
                "source_scan":    source_id,
            })

        if (idx + 1) % 10 == 0:
            logger.info("  Generated %d / %d source scans...", idx + 1, len(good_df))

    logger.info("Total synthetic Poor scans generated: %d", len(new_rows))

    # Save label TSV
    synth_df = pd.DataFrame(new_rows)
    label_tsv = out_dir / "synthetic_labels.tsv"
    synth_df.to_csv(label_tsv, sep="\t", index=False)
    logger.info("Synthetic label TSV saved to: %s", label_tsv)

    # ── IQM validation ────────────────────────────────────────────────────────
    if cfg.get("validate_iqms", True) and len(poor_df) > 0:
        logger.info("Extracting IQMs for validation...")

        def _iqms_for_rows(rows_df):
            feats = []
            for _, row in rows_df.iterrows():
                try:
                    arr = nib.load(row["axi_path"]).get_fdata(dtype=np.float32)
                    feats.append(extract_iqms(arr))
                except Exception as e:
                    logger.warning("IQM extraction failed for %s: %s", row["axi_path"], e)
            return np.vstack(feats) if feats else np.empty((0, len(FEATURE_NAMES)))

        real_poor_iqms  = _iqms_for_rows(poor_df)

        # Sample up to 100 synthetic scans for validation (speed)
        sample_df = synth_df.sample(min(100, len(synth_df)), random_state=42)
        synth_poor_iqms = _iqms_for_rows(sample_df)

        if real_poor_iqms.shape[0] > 0 and synth_poor_iqms.shape[0] > 0:
            overlap = _iqm_overlap(real_poor_iqms, synth_poor_iqms)

            mean_bc = float(np.mean(list(overlap.values())))
            logger.info("Mean Bhattacharyya coefficient: %.3f  (1=identical, 0=no overlap)", mean_bc)
            writer.add_scalar("validation/mean_bhattacharyya", mean_bc, 0)

            for name, bc in sorted(overlap.items(), key=lambda kv: kv[1]):
                writer.add_scalar(f"validation/bc_{name}", bc, 0)
                logger.info("  %-35s BC=%.3f", name, bc)

            # Save full overlap report
            report_path = out_dir / "iqm_overlap_report.json"
            with open(report_path, "w") as f:
                json.dump({"mean_bhattacharyya": mean_bc, "per_feature": overlap}, f, indent=2)
            logger.info("IQM overlap report saved to: %s", report_path)

            if mean_bc < 0.5:
                logger.warning(
                    "Mean BC=%.3f is low — synthetic Poor scans may not resemble "
                    "real Poor scans. Consider adjusting corruption_fraction or "
                    "drift_max_phase_rad in the config.", mean_bc
                )
        else:
            logger.warning("Not enough scans for IQM validation.")

    writer.close()
    logger.info("Done. Synthetic scans saved to: %s", out_dir)
    logger.info(
        "To use in training, set data.synthetic_label_file: %s in the Model B/C config.",
        label_tsv,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic Poor scans")
    add_config_args(parser)
    args = parser.parse_args()
    main(load_config(args.config, args.overrides))
