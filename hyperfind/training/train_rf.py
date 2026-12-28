"""
Training script for Model A: Random Forest on IQMs.

Usage
-----
python -m hyperfind.training.train_rf --config configs/rf.yaml

What it does
------------
1. Load scan paths + QC labels (SwoopDataset)
2. Extract IQMs for every plane (axial, coronal, sagittal) of every scan
   (parallelised; cached to disk)
3. Stratified participant-level train/val/test split
4. Fit the per-plane RF (model.mode: per_plane | shared | concat, see
   hyperfind/models/rf_planes.py)
5. Evaluate on val and test sets
6. Log metrics and feature importances to TensorBoard
7. Save model checkpoint, evaluation report and per-scan probabilities
   (predictions_val.csv, predictions_test.csv; input to hyperfind.evaluation.evaluate)
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
)
from torch.utils.tensorboard import SummaryWriter

from hyperfind.data.slice_dataset import DEFAULT_SLICE_AXES
from hyperfind.data.swoop_dataset import SwoopDataset, INT_TO_STR, N_CLASSES
from hyperfind.data.plane_labels import plane_labels
from hyperfind.evaluation.predictions import export_predictions
from hyperfind.features.age_adjust import AgeReference
from hyperfind.features.iqm import FEATURE_NAMES, extract_iqms, is_degenerate
from hyperfind.models.rf_planes import IGNORE, MODES, PLANES, PlaneFeatures, PlaneRF
from hyperfind.utils.config import add_config_args, load_config, save_resolved_config
from hyperfind.data.splits import make_splits
from hyperfind.utils.seeding import get_seed, get_split_seed, set_seed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── feature extraction with caching ──────────────────────────────────────────

# Native through-plane axis of each orientation (axial 2, coronal 1, sagittal 0).
# IQMs are computed with the through-plane axis last, as for an axial volume.
_SLICE_AXIS = {"axi": DEFAULT_SLICE_AXES["axial"],
               "cor": DEFAULT_SLICE_AXES["coronal"],
               "sag": DEFAULT_SLICE_AXES["sagittal"]}


def _cache_name(scan_name: str, plane: str) -> str:
    # axial keeps the original name, so IQM caches from before the per-plane change stay valid
    return f"{scan_name}_iqm.npy" if plane == "axi" else f"{scan_name}_{plane}_iqm.npy"


def _extract_plane(idx: int, dataset: SwoopDataset, plane: str, cache_dir: Path) -> np.ndarray | None:
    """
    IQM feature vector for one plane of one scan, or None if the volume is degenerate
    (blank / non-finite) and should not be used.
    """
    import nibabel as nib
    row = dataset.df.iloc[idx]
    cache_file = cache_dir / _cache_name(row["scan_name"], plane)
    if cache_file.exists():
        cached = np.load(cache_file)
        # Caches written before the NaN guard may contain NaN/inf: recompute.
        if np.isfinite(cached).all():
            return cached
    arr = nib.load(row[f"{plane}_path"]).get_fdata(dtype=np.float32)
    if is_degenerate(arr):
        logger.warning("Skipping degenerate (blank/non-finite) %s volume: %s", plane, row["scan_name"])
        return None
    axis = _SLICE_AXIS[plane]
    if arr.ndim == 3 and arr.shape[axis] != min(arr.shape):
        logger.warning("%s %s: slice axis %d has size %d but the thinnest axis is %d (shape %s).",
                       row["scan_name"], plane, axis, arr.shape[axis], int(np.argmin(arr.shape)), arr.shape)
    feats = extract_iqms(np.moveaxis(arr, axis, -1))
    np.save(cache_file, feats)
    return feats


def extract_planes(dataset: SwoopDataset, cache_dir: Path, n_jobs: int = -1) -> PlaneFeatures:
    """
    Extract IQMs for every plane of every scan.

    Scans where all three planes are unusable are dropped; a single unusable plane is
    only masked (``valid`` is False), so features, masks and labels stay aligned.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    n = len(dataset)
    logger.info("Extracting IQMs for %d scans x %d planes (n_jobs=%s)...", n, len(PLANES), n_jobs)
    t0 = time.time()
    tasks = [(i, p) for i in range(n) for p in PLANES]
    results = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(_extract_plane)(i, dataset, p, cache_dir) for i, p in tasks
    )
    logger.info("IQM extraction done in %.1f s.", time.time() - t0)

    d = len(FEATURE_NAMES)
    F = np.zeros((n, len(PLANES), d), dtype=np.float32)
    valid = np.zeros((n, len(PLANES)), dtype=bool)
    for (i, p), feats in zip(tasks, results):
        if feats is not None:
            F[i, PLANES.index(p)] = feats
            valid[i, PLANES.index(p)] = True

    keep = valid.any(axis=1)
    if not keep.any():
        raise RuntimeError("No usable scans: every volume was degenerate.")
    if not keep.all():
        logger.warning("Excluded %d of %d scans: no usable plane.", int((~keep).sum()), n)
    if (~valid[keep]).any():
        logger.warning("%d plane volume(s) unusable; those planes are masked.", int((~valid[keep]).sum()))

    y = np.asarray(dataset.labels)
    planes = plane_labels(dataset.df, y)
    names = dataset.df["scan_name"].tolist()
    return PlaneFeatures(F, valid, planes, y, names).select(keep)


# ── evaluation helpers ────────────────────────────────────────────────────────

def _scores(y: np.ndarray, preds: np.ndarray) -> dict:
    labels = list(range(N_CLASSES))
    names = [INT_TO_STR[i] for i in labels]
    return {
        "n": int(len(y)),
        "balanced_accuracy": float(balanced_accuracy_score(y, preds)),
        "quadratic_kappa": float(cohen_kappa_score(y, preds, weights="quadratic", labels=labels)),
        "confusion_matrix": confusion_matrix(y, preds, labels=labels).tolist(),
        "classification_report": classification_report(
            y, preds, labels=labels, target_names=names, output_dict=True, zero_division=0),
    }


def evaluate(model: PlaneRF, f: PlaneFeatures, split: str, writer: SummaryWriter, step: int = 0) -> dict:
    """Overall metrics, plus per-plane metrics where the model has per-plane outputs."""
    if model.mode == "concat":
        f = f.complete()
    preds = model.predict(f)
    out = {"split": split, "overall": _scores(f.y, preds)}

    o = out["overall"]
    writer.add_scalar(f"{split}/balanced_accuracy", o["balanced_accuracy"], step)
    writer.add_scalar(f"{split}/quadratic_kappa", o["quadratic_kappa"], step)
    for cls_idx in range(N_CLASSES):
        name = INT_TO_STR[cls_idx]
        writer.add_scalar(f"{split}/f1_{name.replace('/', '_')}",
                          o["classification_report"][name]["f1-score"], step)
    logger.info("%s overall (%s) — n=%d  balanced_acc=%.4f  kappa=%.4f",
                split.upper(), model.mode, o["n"], o["balanced_accuracy"], o["quadratic_kappa"])

    if model.has_plane_outputs:
        pp = model.predict_planes(f)
        out["planes"] = {}
        for p, plane in enumerate(PLANES):
            m = (pp[:, p] != IGNORE) & (f.planes[:, p] != IGNORE)
            if m.sum() > 0:
                out["planes"][plane] = _scores(f.planes[m, p], pp[m, p])
                writer.add_scalar(f"{split}/bacc_{plane}", out["planes"][plane]["balanced_accuracy"], step)
                logger.info("  %s plane %s — n=%d  balanced_acc=%.4f", split, plane, int(m.sum()),
                            out["planes"][plane]["balanced_accuracy"])
    return out


# ── main ─────────────────────────────────────────────────────────────────────

def main(cfg: dict):
    seed = get_seed(cfg)
    set_seed(seed)
    split_seed = get_split_seed(cfg)
    run_dir = Path(cfg["output"]["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    save_resolved_config(cfg, run_dir)
    writer = SummaryWriter(log_dir=str(run_dir / "tb"))

    # 1. Dataset
    logger.info("Loading dataset from %s", cfg["data"]["data_root"])
    full_ds = SwoopDataset(
        data_root=cfg["data"]["data_root"],
        label_files=cfg["data"]["label_files"],
        qc_col=cfg["data"].get("qc_col", "QC_all_T2"),
        dataset_filter=cfg["data"].get("dataset_filter"),
        max_scans=cfg["data"].get("max_scans"),
        subset_seed=split_seed,
    )
    logger.info("%s", full_ds)

    train_ds, val_ds, test_ds, eval_name = make_splits(full_ds, cfg, split_seed)
    logger.info(
        "Split: train=%d  val=%d  %s=%d",
        len(train_ds), len(val_ds), eval_name, len(test_ds),
    )

    # 2. Feature extraction (every plane of every scan)
    model_cfg = cfg.get("model", {})
    mode = model_cfg.get("mode", "per_plane")
    if mode not in MODES:
        raise ValueError(f"model.mode must be one of {MODES}, got {mode!r}")
    logger.info("Model A mode: %s", mode)

    cache_dir = Path(cfg["output"].get("cache_dir", run_dir / "iqm_cache"))
    n_jobs = cfg.get("n_jobs", -1)
    f_train = extract_planes(train_ds, cache_dir, n_jobs=n_jobs)
    f_val   = extract_planes(val_ds,   cache_dir, n_jobs=n_jobs)
    f_test  = extract_planes(test_ds,  cache_dir, n_jobs=n_jobs)
    if model_cfg.get("age_adjust", False):
        # subtract the median IQMs of the training Good scans of the same age (training scans only; see the module)
        ref = AgeReference().fit(f_train)
        f_train, f_val, f_test = (ref.apply(f) for f in (f_train, f_val, f_test))
        logger.info("Age adjustment on: IQMs are relative to the median Good scan of the same timepoint.")

    # 3. Train
    logger.info("Training Random Forest...")
    model = PlaneRF(
        mode,
        n_estimators=model_cfg.get("n_estimators", 500),
        max_depth=model_cfg.get("max_depth", None),
        min_samples_leaf=model_cfg.get("min_samples_leaf", 2),
        class_weight=model_cfg.get("class_weight", "balanced"),
        random_state=seed,
        n_jobs=n_jobs,
    )
    t0 = time.time()
    model.fit(f_train.complete() if mode == "concat" else f_train)
    train_time = time.time() - t0
    oob = model.oob_scores()
    logger.info("Training done in %.1f s. OOB scores: %s", train_time,
                {k: round(v, 4) for k, v in oob.items()})
    for k, v in oob.items():
        writer.add_scalar(f"train/oob_score_{k}", v, 0)
    writer.add_scalar("train/train_time_s", train_time, 0)

    # 4. Log feature importances
    for group, imps in model.top_importances(10).items():
        logger.info("Top-10 features by importance (%s):", group)
        for name, imp in imps:
            logger.info("  %-35s %.4f", name, imp)
            writer.add_scalar(f"feature_importance/{group}/{name}", imp, 0)

    # 5. Evaluate
    results = {"mode": mode}
    for split, f in [("val", f_val), (eval_name, f_test)]:
        results[split] = evaluate(model, f, split, writer, 0)
        # per-scan probabilities for hyperfind.evaluation.evaluate, and the protocol (Section 3.6) metrics
        fs = f.complete() if mode == "concat" else f
        results[split]["protocol_metrics"] = export_predictions(
            run_dir, split, fs.names, fs.y, model.predict_proba(fs))

    # 6. Save
    model_path = run_dir / "rf_model.joblib"
    model.save(model_path)
    logger.info("Model saved to %s", model_path)

    report_path = run_dir / "results.json"
    with open(report_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info("Results saved to %s", report_path)

    writer.close()
    logger.info("TensorBoard logs at: %s", run_dir / "tb")
    logger.info("Run: tensorboard --logdir %s", run_dir / "tb")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train HYPERFIND Random Forest (Model A)")
    add_config_args(parser)
    args = parser.parse_args()
    main(load_config(args.config, args.overrides))
