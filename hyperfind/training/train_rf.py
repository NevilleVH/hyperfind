"""
Training script for Model A: Random Forest on IQMs.

Usage
-----
python -m hyperfind.training.train_rf --config configs/rf.yaml

What it does
------------
1. Load BIDS dataset + QC labels
2. Extract IQMs for every scan (parallelised; cached to disk)
3. Stratified participant-level train/val/test split
4. Fit RF on training set
5. Evaluate on val and test sets
6. Log metrics and feature importances to TensorBoard
7. Save model checkpoint and evaluation report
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

from hyperfind.data.swoop_dataset import SwoopDataset as BIDSDataset, INT_TO_STR, N_CLASSES
from hyperfind.features.iqm import FEATURE_NAMES, extract_iqms, is_degenerate
from hyperfind.models.random_forest import HyperfindRF
from hyperfind.utils.config import add_config_args, load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── feature extraction with caching ──────────────────────────────────────────

def _extract_one(idx: int, dataset: BIDSDataset, cache_dir: Path) -> np.ndarray | None:
    """
    IQM feature vector for one scan, or None if the scan is degenerate
    (blank / non-finite volume) and should be excluded from training.
    """
    import nibabel as nib
    row = dataset.df.iloc[idx]
    # Cache key is the scan_name (unique per scan)
    cache_file = cache_dir / (row["scan_name"] + "_iqm.npy")
    if cache_file.exists():
        cached = np.load(cache_file)
        # Caches written before the NaN guard may contain NaN/inf: recompute.
        if np.isfinite(cached).all():
            return cached
    # Load axial volume for IQM extraction (representative orientation)
    img = nib.load(row["axi_path"])
    arr = img.get_fdata(dtype=np.float32)
    if is_degenerate(arr):
        logger.warning("Skipping degenerate (blank/non-finite) scan: %s", row["scan_name"])
        return None
    feats = extract_iqms(arr)
    np.save(cache_file, feats)
    return feats


def extract_all(
    dataset: BIDSDataset,
    cache_dir: Path,
    n_jobs: int = -1,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract IQMs for every scan in the dataset.

    Returns (X, y) with degenerate scans removed from both, so features and
    labels always stay aligned.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Extracting IQMs for %d scans (n_jobs=%s)...", len(dataset), n_jobs)
    t0 = time.time()
    features = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(_extract_one)(i, dataset, cache_dir) for i in range(len(dataset))
    )
    logger.info("IQM extraction done in %.1f s.", time.time() - t0)

    keep = np.array([f is not None for f in features], dtype=bool)
    if not keep.all():
        logger.warning(
            "Excluded %d of %d scans as degenerate.", int((~keep).sum()), len(keep)
        )
    if not keep.any():
        raise RuntimeError("No usable scans: every volume was degenerate.")
    X = np.vstack([f for f in features if f is not None])
    y = np.asarray(dataset.labels)[keep]
    return X, y


# ── evaluation helpers ────────────────────────────────────────────────────────

def evaluate(model: HyperfindRF, X: np.ndarray, y: np.ndarray, split: str, writer: SummaryWriter, step: int) -> dict:
    preds = model.predict(X)
    proba = model.predict_proba(X)

    bacc  = balanced_accuracy_score(y, preds)
    kappa = cohen_kappa_score(y, preds, weights="quadratic")
    cm    = confusion_matrix(y, preds, labels=list(range(N_CLASSES)))
    report = classification_report(
        y, preds,
        target_names=[INT_TO_STR[i] for i in range(N_CLASSES)],
        output_dict=True,
    )

    # Log scalars
    writer.add_scalar(f"{split}/balanced_accuracy", bacc, step)
    writer.add_scalar(f"{split}/quadratic_kappa",   kappa, step)
    for cls_idx in range(N_CLASSES):
        cls_name = INT_TO_STR[cls_idx]
        f1 = report.get(cls_name, {}).get("f1-score", 0.0)
        writer.add_scalar(f"{split}/f1_{cls_name.replace('/', '_')}", f1, step)

    logger.info(
        "%s — balanced_acc=%.4f  kappa=%.4f", split.upper(), bacc, kappa
    )
    logger.info("\n%s", classification_report(
        y, preds, target_names=[INT_TO_STR[i] for i in range(N_CLASSES)]
    ))

    return {
        "split": split,
        "balanced_accuracy": bacc,
        "quadratic_kappa": kappa,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }


# ── main ─────────────────────────────────────────────────────────────────────

def main(cfg: dict):
    run_dir = Path(cfg["output"]["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(run_dir / "tb"))

    # 1. Dataset
    logger.info("Loading dataset from %s", cfg["data"]["data_root"])
    full_ds = BIDSDataset(
        data_root=cfg["data"]["data_root"],
        label_files=cfg["data"]["label_files"],
        qc_col=cfg["data"].get("qc_col", "QC_all_T2"),
        dataset_filter=cfg["data"].get("dataset_filter"),
        max_scans=cfg["data"].get("max_scans"),
        subset_seed=cfg.get("seed", 42),
    )
    logger.info("%s", full_ds)

    train_ds, val_ds, test_ds = full_ds.split(
        val_frac=cfg["data"].get("val_frac", 0.15),
        test_frac=cfg["data"].get("test_frac", 0.15),
        seed=cfg.get("seed", 42),
    )
    logger.info(
        "Split: train=%d  val=%d  test=%d",
        len(train_ds), len(val_ds), len(test_ds),
    )

    # 2. Feature extraction
    cache_dir = Path(cfg["output"].get("cache_dir", run_dir / "iqm_cache"))
    X_train, y_train = extract_all(train_ds, cache_dir, n_jobs=cfg.get("n_jobs", -1))
    X_val,   y_val   = extract_all(val_ds,   cache_dir, n_jobs=cfg.get("n_jobs", -1))
    X_test,  y_test  = extract_all(test_ds,  cache_dir, n_jobs=cfg.get("n_jobs", -1))

    # 3. Train
    logger.info("Training Random Forest...")
    model_cfg = cfg.get("model", {})
    model = HyperfindRF(
        n_estimators=model_cfg.get("n_estimators", 500),
        max_depth=model_cfg.get("max_depth", None),
        min_samples_leaf=model_cfg.get("min_samples_leaf", 2),
        class_weight=model_cfg.get("class_weight", "balanced"),
        random_state=cfg.get("seed", 42),
        n_jobs=cfg.get("n_jobs", -1),
    )
    t0 = time.time()
    model.fit(X_train, y_train, feature_names=FEATURE_NAMES)
    train_time = time.time() - t0
    logger.info("Training done in %.1f s. OOB score: %.4f", train_time, model.oob_score)
    writer.add_scalar("train/oob_score", model.oob_score, 0)
    writer.add_scalar("train/train_time_s", train_time, 0)

    # 4. Log feature importances
    importances = model.sorted_importances()
    logger.info("Top-10 features by importance:")
    for name, imp in importances[:10]:
        logger.info("  %-35s %.4f", name, imp)
        writer.add_scalar(f"feature_importance/{name}", imp, 0)

    # 5. Evaluate
    results = {}
    step = 0
    for split, X, y in [("val", X_val, y_val), ("test", X_test, y_test)]:
        results[split] = evaluate(model, X, y, split, writer, step)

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
