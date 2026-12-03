"""
Training script for Model B: Siamese MobileNetV2 + Attention MIL.

Usage
-----
python -m hyperfind.training.train_cnn --config configs/cnn.yaml

Training strategy
-----------------
- One scan per forward pass (batch_size=1 at the DataLoader level;
  the bag of slices acts as the effective batch inside the model)
- Composable loss (EMD + Focal + class weights), all togglable via config
- AdamW optimiser with cosine annealing LR schedule
- Early stopping on validation balanced accuracy
- Gradient clipping for stability
- TensorBoard: loss, balanced accuracy, kappa, per-class F1,
  sample attention maps logged every N epochs
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
)
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter

from hyperfind.data.swoop_dataset import SwoopDataset as BIDSDataset, INT_TO_STR, N_CLASSES, RAW_TO_INT
from hyperfind.data.slice_dataset import SliceBagDataset, make_loader
from hyperfind.models.siamese_cnn import SiameseMILCNN
from hyperfind.training.losses import HyperfindLoss
from hyperfind.utils.config import add_config_args, load_config
from hyperfind.utils.device import resolve_device

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── class weights ─────────────────────────────────────────────────────────────

def compute_class_weights(labels: np.ndarray, n_classes: int, device: torch.device) -> torch.Tensor:
    counts = np.bincount(labels, minlength=n_classes).astype(float)
    weights = 1.0 / (counts + 1e-6)
    weights /= weights.sum()
    return torch.tensor(weights * n_classes, dtype=torch.float32, device=device)


# ── one epoch ─────────────────────────────────────────────────────────────────

def run_epoch(
    model: SiameseMILCNN,
    loader,
    criterion: HyperfindLoss,
    optimiser: torch.optim.Optimizer | None,
    device: torch.device,
    grad_clip: float = 1.0,
    scaler: GradScaler | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Run one full epoch.  If optimiser is None, runs in eval mode.

    Parameters
    ----------
    scaler : GradScaler | None
        AMP gradient scaler.  Pass None to disable mixed precision.

    Returns
    -------
    mean_loss : float
    all_labels : np.ndarray
    all_preds  : np.ndarray
    """
    training   = optimiser is not None
    amp_device = device.type if device.type in ("cuda", "cpu") else "cpu"
    model.train(training)

    total_loss = 0.0
    all_labels, all_preds = [], []

    for batch in loader:
        # batch_size=1 from DataLoader; unpack the list
        axial    = batch["axial"][0].to(device)     # (N_ax,  3, H, W)
        coronal  = batch["coronal"][0].to(device)   # (N_cor, 3, H, W)
        sagittal = batch["sagittal"][0].to(device)  # (N_sag, 3, H, W)
        label    = batch["label"].to(device)         # (1,)

        with torch.set_grad_enabled(training):
            with autocast(device_type=amp_device, enabled=(scaler is not None)):
                logits, _ = model(axial, coronal, sagittal)   # (3,)
                loss = criterion(logits.unsqueeze(0), label)

        if training:
            optimiser.zero_grad()
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimiser)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimiser)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimiser.step()

        total_loss += loss.item()
        all_labels.append(label.item())
        all_preds.append(logits.argmax().item())

    return (
        total_loss / max(len(loader), 1),
        np.array(all_labels),
        np.array(all_preds),
    )


# ── evaluation ────────────────────────────────────────────────────────────────

def evaluate(
    model: SiameseMILCNN,
    loader,
    criterion: HyperfindLoss,
    device: torch.device,
    split: str,
    writer: SummaryWriter,
    epoch: int,
) -> dict:
    loss, labels, preds = run_epoch(model, loader, criterion, None, device)

    bacc  = balanced_accuracy_score(labels, preds)
    kappa = cohen_kappa_score(labels, preds, weights="quadratic")
    report = classification_report(
        labels, preds,
        target_names=[INT_TO_STR[i] for i in range(N_CLASSES)],
        output_dict=True,
        zero_division=0,
    )

    writer.add_scalar(f"{split}/loss",              loss,  epoch)
    writer.add_scalar(f"{split}/balanced_accuracy", bacc,  epoch)
    writer.add_scalar(f"{split}/quadratic_kappa",   kappa, epoch)
    for cls_idx in range(N_CLASSES):
        cls_name = INT_TO_STR[cls_idx]
        f1 = report.get(cls_name, {}).get("f1-score", 0.0)
        writer.add_scalar(f"{split}/f1_{cls_name.replace('/', '_')}", f1, epoch)

    logger.info(
        "Epoch %3d  %s — loss=%.4f  bacc=%.4f  kappa=%.4f",
        epoch, split.upper(), loss, bacc, kappa,
    )
    return {"loss": loss, "balanced_accuracy": bacc, "quadratic_kappa": kappa,
            "classification_report": report}


# ── main ─────────────────────────────────────────────────────────────────────

def main(cfg: dict):
    run_dir = Path(cfg["output"]["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(run_dir / "tb"))

    device = resolve_device(cfg.get("device", "auto"))
    logger.info("Using device: %s", device)

    # ── data ──────────────────────────────────────────────────────────────────
    full_ds = BIDSDataset(
        data_root=cfg["data"]["data_root"],
        label_files=cfg["data"]["label_files"],
        qc_col=cfg["data"].get("qc_col", "QC_all_T2"),
        dataset_filter=cfg["data"].get("dataset_filter"),
        max_scans=cfg["data"].get("max_scans"),
        subset_seed=cfg.get("seed", 42),
    )
    train_bids, val_bids, test_bids = full_ds.split(
        val_frac=cfg["data"].get("val_frac", 0.15),
        test_frac=cfg["data"].get("test_frac", 0.15),
        seed=cfg.get("seed", 42),
    )

    # Optionally augment training set with synthetic Poor scans
    synth_tsv = cfg["data"].get("synthetic_label_file")
    if synth_tsv and Path(synth_tsv).exists():
        import pandas as pd
        synth_df = pd.read_csv(synth_tsv, sep="\t")
        synth_df["label"] = synth_df["qc_label"].str.lower().map(RAW_TO_INT)
        synth_df = synth_df.dropna(subset=["label"]).copy()
        synth_df["label"] = synth_df["label"].astype(int)
        train_bids.df = pd.concat(
            [train_bids.df, synth_df], ignore_index=True
        )
        logger.info(
            "Added %d synthetic Poor scans; total train=%d",
            len(synth_df), len(train_bids),
        )
    elif synth_tsv:
        logger.warning(
            "synthetic_label_file set but not found: %s — skipping.", synth_tsv
        )

    cache_dir = Path(cfg["output"].get("cache_dir", run_dir / "vol_cache"))
    img_size  = cfg["model"].get("img_size", 224)

    def _make_slice_ds(bids_ds, shuffle):
        sds = SliceBagDataset(bids_ds, img_size=img_size, cache_dir=cache_dir)
        return make_loader(sds, shuffle=shuffle,
                           num_workers=cfg.get("num_workers", 4),
                           pin_memory=(device.type == "cuda"))

    train_loader = _make_slice_ds(train_bids, shuffle=True)
    val_loader   = _make_slice_ds(val_bids,   shuffle=False)
    test_loader  = _make_slice_ds(test_bids,  shuffle=False)

    logger.info("Train=%d  Val=%d  Test=%d scans",
                len(train_bids), len(val_bids), len(test_bids))

    # ── model ─────────────────────────────────────────────────────────────────
    model_cfg = cfg.get("model", {})
    model = SiameseMILCNN(
        pretrained=model_cfg.get("pretrained", True),
        freeze_backbone=model_cfg.get("freeze_backbone", False),
        embed_dim=model_cfg.get("embed_dim", 512),
        attention_hidden=model_cfg.get("attention_hidden", 128),
        dropout=model_cfg.get("dropout", 0.3),
    ).to(device)

    logger.info("Trainable parameters: %s", f"{model.n_trainable_params():,}")

    # ── loss, optimiser, scheduler ────────────────────────────────────────────
    class_weights = compute_class_weights(train_bids.labels, N_CLASSES, device)
    criterion = HyperfindLoss.from_config(cfg, class_weights=class_weights).to(device)

    train_cfg = cfg.get("training", {})

    # AMP: enabled by default on CUDA; always off on CPU
    use_amp = train_cfg.get("amp", True) and device.type == "cuda"
    scaler  = GradScaler(device="cuda") if use_amp else None
    logger.info("Automatic mixed precision: %s", "enabled" if use_amp else "disabled")

    optimiser = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=train_cfg.get("lr", 1e-4),
        weight_decay=train_cfg.get("weight_decay", 1e-4),
    )
    n_epochs = train_cfg.get("n_epochs", 50)
    scheduler = CosineAnnealingLR(optimiser, T_max=n_epochs, eta_min=1e-6)

    # ── training loop ─────────────────────────────────────────────────────────
    patience     = train_cfg.get("patience", 10)
    best_bacc    = -1.0
    patience_ctr = 0
    best_ckpt    = run_dir / "best_model.pt"

    for epoch in range(1, n_epochs + 1):
        t0 = time.time()
        tr_loss, tr_labels, tr_preds = run_epoch(
            model, train_loader, criterion, optimiser, device,
            grad_clip=train_cfg.get("grad_clip", 1.0),
            scaler=scaler,
        )
        scheduler.step()

        tr_bacc = balanced_accuracy_score(tr_labels, tr_preds)
        writer.add_scalar("train/loss",              tr_loss,  epoch)
        writer.add_scalar("train/balanced_accuracy", tr_bacc,  epoch)
        writer.add_scalar("train/lr", optimiser.param_groups[0]["lr"], epoch)
        logger.info(
            "Epoch %3d  TRAIN — loss=%.4f  bacc=%.4f  (%.1fs)",
            epoch, tr_loss, tr_bacc, time.time() - t0,
        )

        val_metrics = evaluate(model, val_loader, criterion, device, "val", writer, epoch)

        # Early stopping on validation balanced accuracy
        if val_metrics["balanced_accuracy"] > best_bacc:
            best_bacc = val_metrics["balanced_accuracy"]
            patience_ctr = 0
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimiser_state": optimiser.state_dict(),
                "val_bacc": best_bacc,
                "cfg": cfg,
            }, best_ckpt)
            logger.info("  ✓ New best val bacc=%.4f — checkpoint saved.", best_bacc)
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                logger.info("Early stopping at epoch %d (patience=%d).", epoch, patience)
                break

    # ── final evaluation on test set ──────────────────────────────────────────
    logger.info("Loading best checkpoint for test evaluation...")
    ckpt = torch.load(best_ckpt, map_location=device)
    model.load_state_dict(ckpt["model_state"])

    test_metrics = evaluate(model, test_loader, criterion, device, "test", writer, epoch)

    results = {
        "best_val_balanced_accuracy": best_bacc,
        "best_epoch": int(ckpt["epoch"]),
        "test": test_metrics,
    }
    with open(run_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    writer.close()
    logger.info("Done. TensorBoard: tensorboard --logdir %s", run_dir / "tb")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train HYPERFIND CNN (Model B)")
    add_config_args(parser)
    args = parser.parse_args()
    main(load_config(args.config, args.overrides))
