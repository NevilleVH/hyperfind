"""
Offline synthetic Poor scan generation script.

Usage
-----
python scripts/generate_synthetic.py --config configs/synthetic.yaml

What it does
------------
1. Load all Good scans from the BIDS dataset
2. For each Good scan generate cfg.n_synthetic corrupted copies
3. Save them as NIfTIs alongside a label TSV (qc_label = Poor)
4. Optionally validate: compare IQM distributions of synthetic Poor
   scans against real Poor scans and log the overlap to TensorBoard

The output label TSV can be concatenated with the original label file
before training.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import yaml
from torch.utils.tensorboard import SummaryWriter

from hyperfind.data.swoop_dataset import SwoopDataset as BIDSDataset
from hyperfind.data.kspace_corruption import CorruptionConfig, generate_synthetic_poor
from hyperfind.features.iqm import FEATURE_NAMES, extract_iqms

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


# ── main ─────────────────────────────────────────────────────────────────────

def main(cfg: dict):
    out_dir  = Path(cfg["output"]["synthetic_dir"])
    run_dir  = Path(cfg["output"].get("run_dir", out_dir / "tb_logs"))
    out_dir.mkdir(parents=True, exist_ok=True)

    writer = SummaryWriter(log_dir=str(run_dir))

    # ── dataset ───────────────────────────────────────────────────────────────
    ds = BIDSDataset(
        bids_root=cfg["data"]["bids_root"],
        label_file=cfg["data"]["label_file"],
        study_filter=cfg["data"].get("study_filter"),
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
        seed=cfg.get("seed", 42),
    )
    logger.info("Corruption config: %s", corruption_cfg)

    # ── generate ──────────────────────────────────────────────────────────────
    new_rows = []
    for idx, row in good_df.iterrows():
        img = nib.load(row["scan_path"])
        source_id = f"sub-{row['participant_id']}"
        if row.get("session_id"):
            source_id += f"_ses-{row['session_id']}"

        saved_paths = generate_synthetic_poor(
            source_img=img,
            cfg=corruption_cfg,
            output_dir=out_dir,
            source_id=source_id,
        )

        for path in saved_paths:
            new_rows.append({
                "participant_id": row["participant_id"],
                "session_id":     row.get("session_id", ""),
                "scan_path":      str(path),
                "qc_label":       "Poor",
                "study":          row.get("study", "synthetic"),
                "age_months":     row.get("age_months", ""),
                "source_scan":    str(row["scan_path"]),
            })

        if (idx + 1) % 10 == 0:
            logger.info("  Generated %d / %d source scans...", idx + 1, len(good_df))

    logger.info("Total synthetic Poor scans generated: %d", len(new_rows))

    # Save label TSV
    synth_df = pd.DataFrame(new_rows)
    label_tsv = out_dir / "synthetic_labels.tsv"
    synth_df[["participant_id", "session_id", "qc_label", "study",
              "age_months", "scan_path", "source_scan"]].to_csv(
        label_tsv, sep="\t", index=False
    )
    logger.info("Synthetic label TSV saved to: %s", label_tsv)

    # ── IQM validation ────────────────────────────────────────────────────────
    if cfg.get("validate_iqms", True) and len(poor_df) > 0:
        logger.info("Extracting IQMs for validation...")

        def _iqms_for_rows(rows_df):
            feats = []
            for _, row in rows_df.iterrows():
                try:
                    arr = nib.load(row["scan_path"]).get_fdata(dtype=np.float32)
                    feats.append(extract_iqms(arr))
                except Exception as e:
                    logger.warning("IQM extraction failed for %s: %s", row["scan_path"], e)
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
        "To use in training, concatenate %s with your original label file.",
        label_tsv,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic Poor scans")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    main(cfg)
