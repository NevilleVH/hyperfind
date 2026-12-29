"""
Training script for Model C: 3D ResNet-18.

Usage
-----
    python -m hyperfind.training.train_resnet3d --config configs/resnet3d.yaml

What it does
------------
1. Load the dataset and create participant-level stratified splits.
2. Optionally load MedicalNet pretrained weights.
3. Each scan is three volumes (axial, coronal, sagittal).  One shared 3D ResNet runs
   on each, with a linear head per plane trained on that plane's label
   (``quality_{AXI,COR,SAG}_T2``).  The overall prediction is the worst of the
   planes, which is how ``QC_all_T2`` is defined.  ``model.plane_embedding`` sets how
   the trunk is told which plane it sees.
4. Train with AdamW + cosine-annealing LR, HyperfindLoss (EMD + Focal +
   per-plane class weights), automatic mixed precision (AMP), early stopping on
   the validation balanced_accuracy of the overall (worst-of) prediction.
5. Log metrics to TensorBoard; save best checkpoint.

AMP notes
---------
Automatic mixed precision (torch.cuda.amp) is enabled by default on CUDA
and disabled automatically on CPU.  It uses float16 for most operations,
roughly halving memory use and giving ~1.5–2× throughput on A100/L40S with
no loss in model quality.  Disable via config: training.amp: false.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter

from hyperfind.data.augment import resolve_level
from hyperfind.data.plane_labels import PLANES, plane_labels
from hyperfind.evaluation.metrics import worst_of_proba
from hyperfind.evaluation.metrics import point_metrics
from hyperfind.evaluation.predictions import export_predictions, softmax
from hyperfind.data.swoop_dataset import IGNORE_LABEL, SwoopDataset
from hyperfind.data.splits import make_splits
from hyperfind.data.synthetic import load_synthetic_rows
from hyperfind.data.volume_dataset import make_volume_loader
from hyperfind.utils.checkpoints import finish_checkpoint
from hyperfind.models.resnet3d import HyperfindResNet3D
from hyperfind.training.losses import HyperfindLoss
from hyperfind.training.early_stopping import from_config as early_stopper_from_config
from hyperfind.utils.config import add_config_args, load_config, save_resolved_config
from hyperfind.utils.device import resolve_device
from hyperfind.utils.seeding import get_seed, get_split_seed, set_seed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── Helpers ───────────────────────────────────────────────────────────────────

def compute_class_weights(labels: np.ndarray, num_classes: int = 3) -> torch.Tensor:
    """Inverse-frequency class weights (labels equal to IGNORE_LABEL are not counted)."""
    labels = np.asarray(labels)
    counts = np.bincount(labels[labels != IGNORE_LABEL], minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1)
    weights = 1.0 / counts
    weights /= weights.sum()
    return torch.tensor(weights, dtype=torch.float32)


def plane_criteria(cfg: dict, train_df, device: torch.device) -> list[nn.Module]:
    """
    One loss per plane, each weighted by that plane's own class frequencies.  Planes
    differ in how often they are bad, so weighting per plane keeps the class balance
    the same in every plane and gives the model no incentive to guess the label from
    the plane alone.
    """
    labels = plane_labels(train_df, train_df["label"].to_numpy(dtype=int))
    return [
        HyperfindLoss.from_config(cfg, class_weights=compute_class_weights(labels[:, p]).to(device)).to(device)
        for p in range(len(PLANES))
    ]


def worst_of(preds: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Overall prediction: the worst class over each scan's usable planes (0 if none)."""
    return np.where(valid, preds, 0).max(axis=1)


# ── Training / evaluation loops ───────────────────────────────────────────────

def run_epoch(
    model: HyperfindResNet3D,
    loader,
    criteria: list[nn.Module],
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    grad_clip: float = 1.0,
    scaler: GradScaler | None = None,
    predictions: dict | None = None,
) -> dict[str, float]:
    """Run one epoch; returns dict of scalar metrics.

    The loss is the mean over all labelled planes of the per-plane loss.  Overall
    metrics (``bal_acc``, ``kappa``, ``f1_*``) compare the worst-of-planes prediction
    with the overall label; ``bal_acc_{axi,cor,sag}`` are per-plane.

    Parameters
    ----------
    scaler : GradScaler | None
        AMP gradient scaler.  Pass None to disable mixed precision (CPU or
        when training.amp is false in config).
    predictions : dict | None
        If given, filled with ``scan_ids`` (needs ``scan_id`` in each batch), ``y`` (overall
        labels) and ``proba`` (n, 3), the probability of each overall grade.  The model gives
        one softmax per plane, combined as the worst grade over the usable planes assuming the
        planes are independent (``worst_of_proba``).
    """
    is_train = optimizer is not None
    model.train(is_train)

    # autocast device type: 'cuda' or 'cpu' (no-op on CPU)
    amp_device = device.type if device.type in ("cuda", "cpu") else "cpu"

    total_loss, n_loss = 0.0, 0
    preds_l, valid_l, plane_lab_l, overall_l = [], [], [], []
    proba_l, ids_l = [], []

    with torch.set_grad_enabled(is_train):
        for batch in loader:
            volumes = batch["volume"].to(device)             # (B,3,1,H,W,D)
            valid   = batch["valid"].to(device)              # (B,3)
            p_lab   = batch["plane_labels"].to(device)       # (B,3)
            B, P = valid.shape

            x = volumes.flatten(0, 1)[valid.flatten()]       # usable planes only
            plane = torch.arange(P, device=device).repeat(B)[valid.flatten()]

            with autocast(device_type=amp_device, enabled=(scaler is not None)):
                out = model(x, plane)
                logits = out.new_zeros(B * P, out.shape[1])
                logits[valid.flatten()] = out
                logits = logits.view(B, P, -1)
                losses, counts = [], []
                for p in range(P):
                    m = p_lab[:, p] != IGNORE_LABEL
                    if m.any():
                        losses.append(criteria[p](logits[m, p], p_lab[m, p]))
                        counts.append(int(m.sum()))
                n = sum(counts)
                loss = (sum(l * c for l, c in zip(losses, counts)) / n) if n else logits.sum() * 0.0

            if is_train and n:
                optimizer.zero_grad()
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    optimizer.step()

            total_loss += loss.item() * n
            n_loss += n
            preds_l.append(logits.argmax(dim=2).cpu().numpy())
            valid_l.append(valid.cpu().numpy())
            plane_lab_l.append(p_lab.cpu().numpy())
            overall_l.append(batch["label"].numpy())
            if predictions is not None:
                proba_l.append(softmax(logits.detach().float().cpu().numpy()))
                ids_l.extend(batch["scan_id"])

    preds, valid = np.concatenate(preds_l), np.concatenate(valid_l)
    plane_lab, labels = np.concatenate(plane_lab_l), np.concatenate(overall_l)
    overall = worst_of(preds, valid)
    if predictions is not None:
        predictions["scan_ids"] = ids_l
        predictions["y"] = labels
        predictions["proba"] = worst_of_proba(np.concatenate(proba_l), valid)

    f1_per_class = f1_score(labels, overall, average=None, labels=[0, 1, 2], zero_division=0)
    out = {
        "loss":      total_loss / max(n_loss, 1),
        "bal_acc":   balanced_accuracy_score(labels, overall),
        "kappa":     cohen_kappa_score(labels, overall, weights="quadratic"),
        "f1_good":   float(f1_per_class[0]),
        "f1_unsure": float(f1_per_class[1]),
        "f1_poor":   float(f1_per_class[2]),
    }
    for p, name in enumerate(PLANES):
        m = plane_lab[:, p] != IGNORE_LABEL
        if m.any():
            out[f"bal_acc_{name}"] = float(balanced_accuracy_score(plane_lab[m, p], preds[m, p]))
    return out


# ── Main ──────────────────────────────────────────────────────────────────────

def main(cfg: dict):
    set_seed(get_seed(cfg))
    augmentation = resolve_level(cfg["data"].get("augmentation", "basic"))   # fail on a typo before loading data
    split_seed = get_split_seed(cfg)

    out_dir = Path(cfg["output"]["run_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    save_resolved_config(cfg, out_dir)
    writer  = SummaryWriter(log_dir=str(out_dir / "tb"))

    device = resolve_device(cfg.get("device", "auto"))
    logger.info("Device: %s", device)

    # ── Dataset ───────────────────────────────────────────────────────────────
    ds = SwoopDataset(
        data_root=cfg["data"]["data_root"],
        label_files=cfg["data"]["label_files"],
        qc_col=cfg["data"].get("qc_col", "QC_all_T2"),
        dataset_filter=cfg["data"].get("dataset_filter"),
        max_scans=cfg["data"].get("max_scans"),
        subset_seed=split_seed,
    )
    train_ds, val_ds, test_ds, eval_name = make_splits(ds, cfg, split_seed)
    # VolumeDataset works on DataFrames, not SwoopDataset views
    train_df, val_df, test_df = train_ds.df, val_ds.df, test_ds.df
    logger.info("Split: train=%d  val=%d  %s=%d",
                len(train_df), len(val_df), eval_name, len(test_df))

    # Include synthetic Poor scans in the training set only (and only those derived
    # from training participants, to avoid leakage into val/test)
    synth_tsv = cfg["data"].get("synthetic_label_file")
    if synth_tsv:
        import pandas as pd
        synth_df = load_synthetic_rows(
            synth_tsv, train_participants=train_df["participant_id"].unique(),
            max_scans=cfg["data"].get("synthetic_max_scans"), seed=split_seed,
            kinds=cfg["data"].get("synthetic_kinds"), age_range=cfg["data"].get("age_range_months"),
        )
        train_df = pd.concat([train_df, synth_df], ignore_index=True)
        logger.info("Added %d synthetic Poor scans; total train=%d",
                    len(synth_df), len(train_df))

    target_shape = tuple(cfg["model"].get("target_shape", [128, 128, 32]))
    cache_dir    = cfg["data"].get("cache_dir")
    cache_dtype  = cfg["data"].get("cache_dtype", "float32")
    num_workers  = cfg["data"].get("num_workers", 2)
    batch_size   = cfg["model"].get("batch_size", 4)

    logger.info("Training augmentation: %s", augmentation)
    train_loader = make_volume_loader(
        train_df, target_shape=target_shape, batch_size=batch_size,
        cache_dir=cache_dir, cache_dtype=cache_dtype, augment=augmentation, shuffle=True, num_workers=num_workers,
    )
    val_loader = make_volume_loader(
        val_df, target_shape=target_shape, batch_size=batch_size,
        cache_dir=cache_dir, cache_dtype=cache_dtype, augment=False, num_workers=num_workers,
    )
    test_loader = make_volume_loader(
        test_df, target_shape=target_shape, batch_size=batch_size,
        cache_dir=cache_dir, cache_dtype=cache_dtype, augment=False, num_workers=num_workers,
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    model_cfg = cfg.get("model", {})
    model_kwargs = dict(
        num_classes=3,
        stem_kernel_z=model_cfg.get("stem_kernel_z", 3),
        base_channels=model_cfg.get("base_channels", 64),
        dropout=model_cfg.get("dropout", 0.4),
        plane_embedding=model_cfg.get("plane_embedding", "none"),
    )
    model = HyperfindResNet3D(
        **model_kwargs, freeze_backbone=model_cfg.get("freeze_backbone", False),
    ).to(device)
    logger.info("Plane embedding: %s", model_kwargs["plane_embedding"])

    # Optional MedicalNet pretraining
    medicalnet_ckpt = cfg.get("pretrain", {}).get("medicalnet_checkpoint")
    if medicalnet_ckpt and Path(medicalnet_ckpt).exists():
        model.load_medicalnet_weights(medicalnet_ckpt)
    elif medicalnet_ckpt:
        logger.warning(
            "MedicalNet checkpoint not found at %s — training from scratch.",
            medicalnet_ckpt,
        )

    logger.info("Trainable params: %s / %s total",
                f"{model.n_trainable_params():,}", f"{model.n_total_params():,}")

    # ── Loss & optimiser ──────────────────────────────────────────────────────
    criteria = plane_criteria(cfg, train_df, device)

    n_epochs     = cfg["training"].get("n_epochs", 60)
    lr           = cfg["training"].get("lr", 3e-4)
    weight_decay = cfg["training"].get("weight_decay", 1e-4)
    grad_clip    = cfg["training"].get("grad_clip", 1.0)

    # AMP: enabled by default on CUDA; always off on CPU
    use_amp = cfg["training"].get("amp", True) and device.type == "cuda"
    scaler  = GradScaler(device="cuda") if use_amp else None
    logger.info("Automatic mixed precision: %s", "enabled" if use_amp else "disabled")

    optimizer   = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, weight_decay=weight_decay,
    )
    scheduler   = CosineAnnealingLR(optimizer, T_max=n_epochs, eta_min=1e-6)

    # ── Training loop ─────────────────────────────────────────────────────────
    stopper          = early_stopper_from_config(cfg["training"])
    best_val_bal_acc = float("nan")     # val balanced accuracy at the selected checkpoint
    best_ckpt_path   = out_dir / "best_model.pt"

    for epoch in range(1, n_epochs + 1):
        train_m = run_epoch(model, train_loader, criteria, optimizer, device, grad_clip, scaler)
        val_pred_epoch = {}
        val_m   = run_epoch(model, val_loader,   criteria, None,      device, scaler=None,
                            predictions=val_pred_epoch)

        scheduler.step()
        lr_now = scheduler.get_last_lr()[0]

        # TensorBoard
        for split, metrics in [("train", train_m), ("val", val_m)]:
            for name, val in metrics.items():
                writer.add_scalar(f"{split}/{name}", val, epoch)
        writer.add_scalar("train/lr", lr_now, epoch)

        logger.info(
            "Epoch %3d/%d  "
            "train loss=%.4f bal_acc=%.3f  |  "
            "val loss=%.4f bal_acc=%.3f kappa=%.3f  [%s]  |  lr=%.2e",
            epoch, n_epochs,
            train_m["loss"], train_m["bal_acc"],
            val_m["loss"],   val_m["bal_acc"],   val_m["kappa"],
            " ".join(f"{n}={val_m[f'bal_acc_{n}']:.3f}" for n in PLANES if f"bal_acc_{n}" in val_m),
            lr_now,
        )

        # Early stopping on the validation score training.early_stop_metric (default balanced accuracy)
        scores = {**point_metrics(val_pred_epoch["y"], val_pred_epoch["proba"]),
                  "balanced_accuracy": val_m["bal_acc"], "loss": val_m["loss"]}
        if stopper.update(stopper.score(scores), epoch):
            best_val_bal_acc = val_m["bal_acc"]
            model.save(best_ckpt_path)
            logger.info("  ✓ New best val %s=%.4f — checkpoint saved.", stopper.metric, stopper.best)
        elif stopper.should_stop:
            logger.info("Early stopping at epoch %d (no improvement in val %s for %d epochs).",
                        epoch, stopper.metric, stopper.patience)
            break

    # ── Test evaluation ────────────────────────────────────────────────────────
    logger.info("Loading best checkpoint for test evaluation...")
    best_model = HyperfindResNet3D.load(best_ckpt_path, **model_kwargs).to(device)

    val_pred, test_pred = {}, {}
    val_m  = run_epoch(best_model, val_loader,  criteria, None, device, predictions=val_pred)
    test_m = run_epoch(best_model, test_loader, criteria, None, device, predictions=test_pred)
    logger.info(
        "TEST  loss=%.4f  bal_acc=%.4f  kappa=%.4f  "
        "F1[good=%.3f  unsure=%.3f  poor=%.3f]",
        test_m["loss"], test_m["bal_acc"], test_m["kappa"],
        test_m["f1_good"], test_m["f1_unsure"], test_m["f1_poor"],
    )
    logger.info("TEST per-plane bal_acc: %s", "  ".join(
        f"{n}={test_m[f'bal_acc_{n}']:.3f}" for n in PLANES if f"bal_acc_{n}" in test_m))
    for name, val in test_m.items():
        writer.add_scalar(f"test/{name}", val, 0)

    # per-scan probabilities (input to hyperfind.evaluation.evaluate) and the protocol metrics from them
    results = {"best_val_balanced_accuracy": best_val_bal_acc, "early_stopping": stopper.summary()}
    for split, metrics, pred in [("val", val_m, val_pred), (eval_name, test_m, test_pred)]:
        results[split] = {**metrics, "protocol_metrics": export_predictions(
            out_dir, split, pred["scan_ids"], pred["y"], pred["proba"])}
    with open(out_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    writer.close()
    finish_checkpoint(best_ckpt_path, cfg.get("output", {}).get("keep_checkpoint", True))
    logger.info("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train 3D ResNet-18 QC classifier")
    add_config_args(parser)
    args = parser.parse_args()
    main(load_config(args.config, args.overrides))
