"""
Offline synthetic Poor scan generation script.

Usage
-----
python -m scripts.generate_synthetic --config configs/synthetic.yaml   # run from the repo root

What it does
------------
1. Load all Good scans from the Swoop dataset (W1_LF / W2_LF + QC label files)
2. For each Good scan and each orientation in ``corruption.orientations`` (default
   AXI, COR, SAG), corrupt that orientation's native volume in 3-D k-space
   (hyperfind/data/kspace_corruption.py).  The three orientations are separate
   acquisitions, so each synthetic scan has exactly ONE corrupted plane; its other
   two planes point to the source scan's real files.  Each (scan, orientation)
   gets its own seed, so runs are reproducible and corruptions differ.
3. Save the corrupted NIfTIs plus a label TSV: overall label Poor, per-orientation
   labels Poor for the corrupted plane and Good for the others
4. Optionally validate: per orientation, compare IQM distributions of the
   corrupted volumes against real scans that are Poor in that orientation and log
   the overlap to TensorBoard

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

from hyperfind.data.age_filter import in_age_range
from hyperfind.data.slice_dataset import DEFAULT_SLICE_AXES
from hyperfind.data.swoop_dataset import SwoopDataset
from hyperfind.data.fov_corruption import FovConfig, generate_fov_poor
from hyperfind.data.kspace_corruption import CorruptionConfig, generate_synthetic_poor
from hyperfind.features.iqm import FEATURE_NAMES, extract_iqms
from hyperfind.utils.config import add_config_args, load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# orientation key -> native through-plane axis
_ORI_AXES = {"axi": DEFAULT_SLICE_AXES["axial"], "cor": DEFAULT_SLICE_AXES["coronal"],
             "sag": DEFAULT_SLICE_AXES["sagittal"]}


def _plane_counts(value, default_n: int, what: str) -> dict[str, int]:
    """``orientations`` as {orientation: copies per source scan}: a list (``default_n`` each) or a mapping."""
    counts = {o: default_n for o in value} if not isinstance(value, dict) else {o: int(n) for o, n in value.items()}
    bad = [o for o in counts if o not in _ORI_AXES]
    if bad:
        raise ValueError(f"{what}.orientations must be from {list(_ORI_AXES)}, got {bad}")
    if any(n < 0 for n in counts.values()):
        raise ValueError(f"{what}.orientations: the number of copies cannot be negative")
    return {o: n for o, n in counts.items() if n > 0}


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
    # No split is made here, so the scans outside the age range can simply be dropped
    keep = in_age_range(ds.df["scan_name"], cfg["data"].get("age_range_months"))
    if not keep.all():
        logger.info("Age filter: dropped %d scans outside %s months.", int((~keep).sum()), cfg["data"]["age_range_months"])
        ds.df = ds.df[keep].reset_index(drop=True)

    good_df = ds.df[ds.df["label"] == 0].reset_index(drop=True)
    poor_df = ds.df[ds.df["label"] == 2].reset_index(drop=True)
    logger.info("Good scans available for corruption: %d", len(good_df))
    logger.info("Real Poor scans (for validation):    %d", len(poor_df))

    # ── corruption config ─────────────────────────────────────────────────────
    cc = dict(cfg["corruption"])
    motion_orientations = cc.pop("orientations", ["axi", "cor", "sag"])
    pe_cfg = cc.pop("phase_encode_axis", "random")
    pe_per_ori = (
        {o: pe_cfg.get(o, "random") for o in _ORI_AXES} if isinstance(pe_cfg, dict)
        else {o: pe_cfg for o in _ORI_AXES}
    )
    known = {f.name for f in dataclasses.fields(CorruptionConfig)} - {"seed", "phase_encode_axis"}
    unknown = sorted(set(cc) - known)
    if unknown:
        raise ValueError(f"Unknown corruption setting(s): {unknown}. Valid: {sorted(known)}")
    base_cfg = CorruptionConfig(phase_encode_axis="random", seed=seed, **cc)
    motion_counts = _plane_counts(motion_orientations, base_cfg.n_synthetic, "corruption")
    logger.info("Corruption config: %s | copies per plane=%s | phase_encode_axis=%s",
                base_cfg, motion_counts, pe_per_ori)

    # Optional second artefact: head partly outside the field of view.  `fov: null` (or absent) switches it off;
    # a mapping (even an empty one) switches it on, with the FovConfig defaults for what it leaves out.
    fov_cfg, fov_counts = None, {}
    if cfg.get("fov") is not None:
        fc = dict(cfg["fov"])
        fov_orientations = fc.pop("orientations", ["axi", "cor", "sag"])
        known_fov = {f.name for f in dataclasses.fields(FovConfig)} - {"seed"}
        unknown_fov = sorted(set(fc) - known_fov)
        if unknown_fov:
            raise ValueError(f"Unknown fov setting(s): {unknown_fov}. Valid: {sorted(known_fov | {'orientations'})}")
        fov_cfg = FovConfig(seed=seed, **fc)
        fov_counts = _plane_counts(fov_orientations, fov_cfg.n_synthetic, "fov")
        logger.info("FOV config: %s | copies per plane=%s", fov_cfg, fov_counts)
    orientations = list(dict.fromkeys([*motion_counts, *fov_counts]))

    # ── generate ──────────────────────────────────────────────────────────────
    new_rows = []

    def _add(row, ori, path, kind, extra=None):
        paths = {o: str(row[f"{o}_path"]) for o in _ORI_AXES}
        paths[ori] = str(path)           # the corrupted plane; the rest stay real
        new_rows.append({
            "scan_name":      path.name.removesuffix(".nii.gz"),   # unique
            "participant_id": row["participant_id"],
            "study_id":       row["study_id"],
            "timepoint":      row["timepoint"],
            "dataset":        row["dataset"],
            "qc_label":       "Poor",                        # worst of the planes
            "axi_path":       paths["axi"],
            "cor_path":       paths["cor"],
            "sag_path":       paths["sag"],
            **{f"qc_{o}": ("Poor" if o == ori else "Good") for o in _ORI_AXES},
            "corrupted_orientation": ori,
            "corruption_kind": kind,
            "source_scan":    row["scan_name"],
            **(extra or {}),
        })

    for idx, row in good_df.iterrows():
        source_id = row["scan_name"]            # unique per scan, e.g. 191_11173897_3M

        for ori, n_copies in motion_counts.items():
            ori_cfg = dataclasses.replace(
                base_cfg,
                seed=_scan_seed(seed, f"{source_id}|{ori}"),
                phase_encode_axis=pe_per_ori[ori],
                n_synthetic=n_copies,
            )
            for path in generate_synthetic_poor(
                source_img=nib.load(row[f"{ori}_path"]),
                cfg=ori_cfg,
                output_dir=out_dir,
                source_id=source_id,
                slice_axis=_ORI_AXES[ori],
                tag=f"-{ori}",
            ):
                _add(row, ori, path, "motion")

        for ori, n_copies in fov_counts.items():
            f_cfg = dataclasses.replace(
                fov_cfg, seed=_scan_seed(seed, f"{source_id}|{ori}|fov"), n_synthetic=n_copies)
            for path, info in generate_fov_poor(
                source_img=nib.load(row[f"{ori}_path"]),
                cfg=f_cfg,
                output_dir=out_dir,
                source_id=source_id,
                tag=f"-{ori}",
            ):
                _add(row, ori, path, "fov", {"fov_axis": info["axis"], "fov_cut_fraction": round(info["cut_fraction"], 3)})

        if (idx + 1) % 10 == 0:
            logger.info("  Generated %d / %d source scans...", idx + 1, len(good_df))

    logger.info("Total synthetic Poor scans generated: %d", len(new_rows))

    # Save label TSV
    synth_df = pd.DataFrame(new_rows)
    label_tsv = out_dir / "synthetic_labels.tsv"
    synth_df.to_csv(label_tsv, sep="\t", index=False)
    logger.info("Synthetic label TSV saved to: %s", label_tsv)

    # ── IQM validation (per orientation) ──────────────────────────────────────
    if cfg.get("validate_iqms", True) and len(synth_df) > 0:
        logger.info("Extracting IQMs for validation...")

        def _iqms(paths):
            feats = []
            for p in paths:
                try:
                    feats.append(extract_iqms(nib.load(p).get_fdata(dtype=np.float32)))
                except Exception as e:
                    logger.warning("IQM extraction failed for %s: %s", p, e)
            return np.vstack(feats) if feats else np.empty((0, len(FEATURE_NAMES)))

        per_ori, all_bc = {}, []
        for ori in orientations:
            # real scans that are Poor in this plane; without per-orientation labels,
            # fall back to overall-Poor scans for the axial plane only
            real = ds.df[ds.df[f"label_{ori}"] == 2]
            if real.empty and ori == "axi" and (ds.df["label_axi"] < 0).all():
                real = poor_df
            synth = synth_df[synth_df["corrupted_orientation"] == ori]
            if real.empty or synth.empty:
                logger.warning("No real Poor %s scans or no synthetic ones: skipping validation.", ori)
                continue
            real_iqms = _iqms(real[f"{ori}_path"])
            synth_iqms = _iqms(synth.sample(min(100, len(synth)), random_state=42)[f"{ori}_path"])
            if real_iqms.shape[0] == 0 or synth_iqms.shape[0] == 0:
                continue
            overlap = _iqm_overlap(real_iqms, synth_iqms)
            mean_bc = float(np.mean(list(overlap.values())))
            per_ori[ori] = {"mean_bhattacharyya": mean_bc, "per_feature": overlap,
                            "n_real": int(real_iqms.shape[0]), "n_synthetic": int(synth_iqms.shape[0])}
            all_bc.append(mean_bc)
            writer.add_scalar(f"validation/mean_bhattacharyya_{ori}", mean_bc, 0)
            logger.info("%s: mean Bhattacharyya coefficient %.3f (1=identical, 0=no overlap; "
                        "n_real=%d)", ori, mean_bc, real_iqms.shape[0])
            for name, bc in sorted(overlap.items(), key=lambda kv: kv[1])[:5]:
                logger.info("    lowest: %-30s BC=%.3f", name, bc)
            if mean_bc < 0.5:
                logger.warning(
                    "%s: mean BC=%.3f is low; synthetic Poor scans may not resemble real "
                    "Poor scans. Consider adjusting corruption_fraction, max_shift_mm or "
                    "max_rotation_deg.", ori, mean_bc)

        if per_ori:
            report = {"mean_bhattacharyya": float(np.mean(all_bc)),
                      "per_feature": per_ori[next(iter(per_ori))]["per_feature"],
                      "per_orientation": per_ori}
            writer.add_scalar("validation/mean_bhattacharyya", report["mean_bhattacharyya"], 0)
            report_path = out_dir / "iqm_overlap_report.json"
            with open(report_path, "w") as f:
                json.dump(report, f, indent=2)
            logger.info("IQM overlap report saved to: %s", report_path)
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
