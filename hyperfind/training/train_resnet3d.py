"""
Training script for Model C: 3D ResNet-18.

Usage
-----
    python -m hyperfind.training.train_resnet3d --config configs/resnet3d.yaml

What it does
------------
1. Load BIDS dataset and create participant-level stratified splits.
2. Optionally load MedicalNet pretrained weights.
3. Train with AdamW + cosine-annealing LR, HyperfindLoss (EMD + Focal +
   class weights), automatic mixed precision (AMP), early stopping on val
   balanced_accuracy.
4. Log metrics to TensorBoard; save best checkpoint.

AMP notes
---------
Automatic mixed precision (torch.cuda.amp) is enabled by default on CUDA
and disabled automatically on CPU.  It uses float16 for most operations,
roughly halving memory use and giving ~1.5–2× throughput on A100/L40S with
no loss in model quality.  Disable via config: training.amp: false.
"""

from __future__ import annotations

import argparse
import logging
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter

from hyperfind.data.swoop_dataset import SwoopDataset as BIDSDataset
from hyperfind.data.synthetic import axial_visible_rows, load_synthetic_rows
from hyperfind.data.volume_dataset import make_volume_loader
from hyperfind.models.resnet3d import HyperfindResNet3D
from hyperfind.training.losses import HyperfindLoss
from hyperfind.utils.config import add_config_args, load_config
from hyperfind.utils.device import resolve_device

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── Helpers ───────────────────────────────────────────────────────────────────

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_class_weights(labels: np.ndarray, num_classes: int = 3) -> torch.Tensor:
    """Inverse-frequency class weights."""
    counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1)
    weights = 1.0 / counts
    weights /= weights.sum()
    return torch.tensor(weights, dtype=torch.float32)


# ── Training / evaluation loops ───────────────────────────────────────────────

def run_epoch(
    model: HyperfindResNet3D,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    grad_clip: float = 1.0,
    scaler: GradScaler | None = None,
) -> dict[str, float]:
    """Run one epoch; returns dict of scalar metrics.

    Parameters
    ----------
    scaler : GradScaler | None
        AMP gradient scaler.  Pass None to disable mixed precision (CPU or
        when training.amp is false in config).
    """
    is_train = optimizer is not None
    model.train(is_train)

    # autocast device type: 'cuda' or 'cpu' (no-op on CPU)
    amp_device = device.type if device.type in ("cuda", "cpu") else "cpu"

    total_loss   = 0.0
    all_preds    = []
    all_labels   = []

    with torch.set_grad_enabled(is_train):
        for batch in loader:
            volumes = batch["volume"].to(device)   # (B,1,H,W,D)
            labels  = batch["label"].to(device)    # (B,)

            with autocast(device_type=amp_device, enabled=(scaler is not None)):
                logits = model(volumes)
                loss   = criterion(logits, labels)

            if is_train:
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

            total_loss += loss.item() * labels.size(0)
            preds       = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.cpu().numpy().tolist())

    n            = len(all_labels)
    all_preds    = np.array(all_preds)
    all_labels   = np.array(all_labels)
    bal_acc      = balanced_accuracy_score(all_labels, all_preds)
    kappa        = cohen_kappa_score(all_labels, all_preds, weights="quadratic")
    f1_per_class = f1_score(all_labels, all_preds, average=None, labels=[0, 1, 2],
                            zero_division=0)

    return {
        "loss":          total_loss / n,
        "bal_acc":       bal_acc,
        "kappa":         kappa,
        "f1_good":       float(f1_per_class[0]),
        "f1_unsure":     float(f1_per_class[1]),
        "f1_poor":       float(f1_per_class[2]),
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main(cfg: dict):
    seed = cfg.get("seed", 42)
    set_seed(seed)

    out_dir = Path(cfg["output"]["run_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    writer  = SummaryWriter(log_dir=str(out_dir / "tb"))

    device = resolve_device(cfg.get("device", "auto"))
    logger.info("Device: %s", device)

    # ── Dataset ───────────────────────────────────────────────────────────────
    ds = BIDSDataset(
        data_root=cfg["data"]["data_root"],
        label_files=cfg["data"]["label_files"],
        qc_col=cfg["data"].get("qc_col", "QC_all_T2"),
        dataset_filter=cfg["data"].get("dataset_filter"),
        max_scans=cfg["data"].get("max_scans"),
        subset_seed=cfg.get("seed", 42),
    )
    train_ds, val_ds, test_ds = ds.split(
        val_frac=cfg["data"].get("val_frac", 0.15),
        test_frac=cfg["data"].get("test_frac", 0.15),
        seed=seed,
    )
    # VolumeDataset works on DataFrames, not SwoopDataset views
    train_df, val_df, test_df = train_ds.df, val_ds.df, test_ds.df
    logger.info("Split: train=%d  val=%d  test=%d",
                len(train_df), len(val_df), len(test_df))

    # Include synthetic Poor scans in the training set only (and only those derived
    # from training participants, to avoid leakage into val/test)
    synth_tsv = cfg["data"].get("synthetic_label_file")
    if synth_tsv:
        import pandas as pd
        synth_df = load_synthetic_rows(
            synth_tsv, train_participants=train_df["participant_id"].unique()
        )
        # Model C sees only the axial volume: skip scans corrupted in another plane
        n_all = len(synth_df)
        synth_df = axial_visible_rows(synth_df)
        if len(synth_df) < n_all:
            logger.info("Skipped %d synthetic scans corrupted in a plane other than axial "
                        "(Model C only sees the axial volume).", n_all - len(synth_df))
        train_df = pd.concat([train_df, synth_df], ignore_index=True)
        logger.info("Added %d synthetic Poor scans; total train=%d",
                    len(synth_df), len(train_df))

    target_shape = tuple(cfg["model"].get("target_shape", [128, 128, 32]))
    cache_dir    = cfg["data"].get("cache_dir")
    num_workers  = cfg["data"].get("num_workers", 2)
    batch_size   = cfg["model"].get("batch_size", 4)

    train_loader = make_volume_loader(
        train_df, target_shape=target_shape, batch_size=batch_size,
        cache_dir=cache_dir, augment=True, num_workers=num_workers,
    )
    val_loader = make_volume_loader(
        val_df, target_shape=target_shape, batch_size=batch_size,
        cache_dir=cache_dir, augment=False, num_workers=num_workers,
    )
    test_loader = make_volume_loader(
        test_df, target_shape=target_shape, batch_size=batch_size,
        cache_dir=cache_dir, augment=False, num_workers=num_workers,
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    model_cfg = cfg.get("model", {})
    model = HyperfindResNet3D(
        num_classes=3,
        stem_kernel_z=model_cfg.get("stem_kernel_z", 3),
        base_channels=model_cfg.get("base_channels", 64),
        dropout=model_cfg.get("dropout", 0.4),
        freeze_backbone=model_cfg.get("freeze_backbone", False),
    ).to(device)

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
    class_weights = compute_class_weights(
        train_df["label"].values, num_classes=3
    ).to(device)
    criterion = HyperfindLoss.from_config(cfg, class_weights=class_weights).to(device)

    n_epochs     = cfg["training"].get("n_epochs", 60)
    lr           = cfg["training"].get("lr", 3e-4)
    weight_decay = cfg["training"].get("weight_decay", 1e-4)
    grad_clip    = cfg["training"].get("grad_clip", 1.0)
    patience     = cfg["training"].get("patience", 10)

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
    best_val_bal_acc = 0.0
    no_improve       = 0
    best_ckpt_path   = out_dir / "best_model.pt"

    for epoch in range(1, n_epochs + 1):
        train_m = run_epoch(model, train_loader, criterion, optimizer, device, grad_clip, scaler)
        val_m   = run_epoch(model, val_loader,   criterion, None,      device, scaler=None)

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
            "val loss=%.4f bal_acc=%.3f kappa=%.3f  |  lr=%.2e",
            epoch, n_epochs,
            train_m["loss"], train_m["bal_acc"],
            val_m["loss"],   val_m["bal_acc"],   val_m["kappa"],
            lr_now,
        )

        # Early stopping
        if val_m["bal_acc"] > best_val_bal_acc:
            best_val_bal_acc = val_m["bal_acc"]
            no_improve       = 0
            model.save(best_ckpt_path)
            logger.info("  ✓ New best val balanced_accuracy=%.4f — checkpoint saved.",
                        best_val_bal_acc)
        else:
            no_improve += 1
            if no_improve >= patience:
                logger.info("Early stopping at epoch %d (no improvement for %d epochs).",
                            epoch, patience)
                break

    # ── Test evaluation ────────────────────────────────────────────────────────
    logger.info("Loading best checkpoint for test evaluation...")
    best_model = HyperfindResNet3D.load(
        best_ckpt_path,
        num_classes=3,
        stem_kernel_z=model_cfg.get("stem_kernel_z", 3),
        base_channels=model_cfg.get("base_channels", 64),
        dropout=model_cfg.get("dropout", 0.4),
    ).to(device)

    test_m = run_epoch(best_model, test_loader, criterion, None, device)
    logger.info(
        "TEST  loss=%.4f  bal_acc=%.4f  kappa=%.4f  "
        "F1[good=%.3f  unsure=%.3f  poor=%.3f]",
        test_m["loss"], test_m["bal_acc"], test_m["kappa"],
        test_m["f1_good"], test_m["f1_unsure"], test_m["f1_poor"],
    )
    for name, val in test_m.items():
        writer.add_scalar(f"test/{name}", val, 0)

    writer.close()
    logger.info("Done. Best checkpoint: %s", best_ckpt_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train 3D ResNet-18 QC classifier")
    add_config_args(parser)
    args = parser.parse_args()
    main(load_config(args.config, args.overrides))
