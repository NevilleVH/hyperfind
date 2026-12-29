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

from hyperfind.data.augment import resolve_level
from hyperfind.data.slice_dataset import ORIENTATIONS
from hyperfind.data.swoop_dataset import (
    IGNORE_LABEL,
    INT_TO_STR,
    N_CLASSES,
    SwoopDataset,
)
from hyperfind.data.synthetic import load_synthetic_rows
from hyperfind.evaluation.metrics import worst_of_proba
from hyperfind.evaluation.metrics import point_metrics
from hyperfind.evaluation.predictions import export_predictions, softmax
from hyperfind.data.slice_dataset import SliceBagDataset, make_loader
from hyperfind.models.siamese_cnn import SiameseMILCNN
from hyperfind.training.losses import HyperfindLoss
from hyperfind.training.early_stopping import from_config as early_stopper_from_config
from hyperfind.utils.checkpoints import finish_checkpoint
from hyperfind.utils.config import add_config_args, load_config, save_resolved_config
from hyperfind.utils.device import resolve_device
from hyperfind.data.splits import make_splits
from hyperfind.utils.seeding import get_seed, get_split_seed, set_seed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── class weights ─────────────────────────────────────────────────────────────

def compute_class_weights(labels: np.ndarray, n_classes: int, device: torch.device) -> torch.Tensor:
    counts = np.bincount(labels, minlength=n_classes).astype(float)
    # An absent class (possible in small subsets) must not get an enormous weight
    weights = 1.0 / np.maximum(counts, 1.0)
    weights /= weights.sum()
    return torch.tensor(weights * n_classes, dtype=torch.float32, device=device)


# ── auxiliary per-orientation loss ────────────────────────────────────────────

def aux_orientation_loss(
    aux_logits: torch.Tensor,            # (3 orientations, C)
    ori_labels: torch.Tensor,            # (3,) with IGNORE_LABEL where unlabelled
    criteria: dict[str, HyperfindLoss],  # one criterion per orientation
) -> torch.Tensor | None:
    """Mean loss over the orientations that have a label; None if none do."""
    losses = []
    for i, ori in enumerate(ORIENTATIONS):
        if int(ori_labels[i]) == IGNORE_LABEL:
            continue
        losses.append(criteria[ori](aux_logits[i].unsqueeze(0), ori_labels[i].view(1)))
    return torch.stack(losses).mean() if losses else None


# ── one epoch ─────────────────────────────────────────────────────────────────

def run_epoch(
    model: SiameseMILCNN,
    loader,
    criterion: HyperfindLoss,
    optimiser: torch.optim.Optimizer | None,
    device: torch.device,
    grad_clip: float = 1.0,
    scaler: GradScaler | None = None,
    aux_criteria: dict[str, HyperfindLoss] | None = None,
    aux_weight: float = 0.0,
    main_weight: float = 1.0,
) -> dict:
    """
    Run one full epoch.  If optimiser is None, runs in eval mode.

    Parameters
    ----------
    scaler : GradScaler | None
        AMP gradient scaler.  Pass None to disable mixed precision.
    aux_criteria, aux_weight
        Per-orientation criteria and the weight of their mean in the total
        loss.  Only used when the model has auxiliary heads.
    main_weight
        Weight of the fused-head loss.  Without a fusion head (model built with
        ``fusion_head=False``) only the auxiliary loss is used and ``preds`` is the
        worst of the three per-orientation predictions.

    Returns
    -------
    dict with ``loss`` (total), ``main_loss``, ``aux_loss`` (0 if unused),
    ``labels`` / ``preds`` (N,) for the fused head, ``scan_ids`` and ``proba`` (N, 3)
    (the probability of each overall grade: the fused head's softmax, or without a
    fusion head the worst of the three orientations' softmax outputs, assuming
    independent orientations), and ``ori_labels`` / ``ori_preds`` (N, 3) per
    orientation (labels may be IGNORE_LABEL; ``ori_preds`` is None without
    auxiliary heads).
    """
    training   = optimiser is not None
    amp_device = device.type if device.type in ("cuda", "cpu") else "cpu"
    model.train(training)
    use_aux = model.use_aux_heads and aux_criteria is not None

    total = main_total = aux_total = 0.0
    n_aux = n_skipped = 0
    all_labels, all_preds, all_ori_labels, all_ori_preds = [], [], [], []
    all_proba, all_ids = [], []

    for batch in loader:
        # batch_size=1 from DataLoader; unpack the list
        axial    = batch["axial"][0].to(device)     # (N_ax,  3, H, W)
        coronal  = batch["coronal"][0].to(device)   # (N_cor, 3, H, W)
        sagittal = batch["sagittal"][0].to(device)  # (N_sag, 3, H, W)
        label    = batch["label"].to(device)         # (1,)
        ori_lab  = batch["ori_labels"][0].to(device) # (3,)

        with torch.set_grad_enabled(training):
            with autocast(device_type=amp_device, enabled=(scaler is not None)):
                if use_aux:
                    logits, _, aux = model(axial, coronal, sagittal, return_aux=True)
                else:
                    logits, _ = model(axial, coronal, sagittal)   # (3,)
                    aux = None
                if logits is not None:
                    main_loss = criterion(logits.unsqueeze(0), label)
                    loss = main_weight * main_loss
                else:                                   # no fusion head
                    main_loss, loss = None, None
                if aux is not None:
                    a_loss = aux_orientation_loss(aux.float(), ori_lab, aux_criteria)
                    if a_loss is not None:
                        loss = aux_weight * a_loss if loss is None else loss + aux_weight * a_loss
                        aux_total += a_loss.item()
                        n_aux += 1
                if loss is None:
                    # scan has no per-orientation labels and there is no fusion head
                    n_skipped += 1
                    continue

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

        total += loss.item()
        main_total += main_loss.item() if main_loss is not None else 0.0
        all_labels.append(label.item())
        all_preds.append(
            logits.argmax().item() if logits is not None
            else int(aux.argmax(dim=1).max().item())          # worst of the three planes
        )
        if logits is not None:
            all_proba.append(softmax(logits.detach().float().cpu().numpy()))
        else:                                           # worst of the three orientations
            plane_p = softmax(aux.detach().float().cpu().numpy(), axis=1)
            all_proba.append(worst_of_proba(plane_p[None])[0])
        all_ids.append(batch["scan_id"][0])
        all_ori_labels.append(ori_lab.cpu().numpy())
        if aux is not None:
            all_ori_preds.append(aux.argmax(dim=1).cpu().numpy())

    if n_skipped:
        logger.warning("Skipped %d scan(s) with no per-orientation labels (no fusion head).", n_skipped)
    n = max(len(all_labels), 1)
    return {
        "loss": total / n,
        "main_loss": main_total / n,
        "aux_loss": aux_total / max(n_aux, 1),
        "labels": np.array(all_labels),
        "preds": np.array(all_preds),
        "scan_ids": all_ids,
        "proba": np.array(all_proba).reshape(-1, N_CLASSES),
        "ori_labels": np.array(all_ori_labels).reshape(-1, 3),
        "ori_preds": np.array(all_ori_preds).reshape(-1, 3) if all_ori_preds else None,
    }


def orientation_metrics(res: dict) -> dict:
    """
    Per-orientation balanced accuracy (on labelled scans only) and the accuracy of
    the 'worst-of' overall prediction (max over the three per-orientation
    predictions), which is how the overall label is defined.
    """
    if res["ori_preds"] is None:
        return {}
    out = {}
    for i, ori in enumerate(ORIENTATIONS):
        m = res["ori_labels"][:, i] != IGNORE_LABEL
        if m.sum() > 0:
            out[f"bacc_{ori}"] = float(
                balanced_accuracy_score(res["ori_labels"][m, i], res["ori_preds"][m, i])
            )
    if len(res["labels"]) > 0:
        worst = res["ori_preds"].max(axis=1)
        out["bacc_worst_of"] = float(balanced_accuracy_score(res["labels"], worst))
    return out


# ── evaluation ────────────────────────────────────────────────────────────────

def evaluate(
    model: SiameseMILCNN,
    loader,
    criterion: HyperfindLoss,
    device: torch.device,
    split: str,
    writer: SummaryWriter | None,
    epoch: int,
    aux_criteria: dict[str, HyperfindLoss] | None = None,
    aux_weight: float = 0.0,
    main_weight: float = 1.0,
    run_dir: Path | None = None,
) -> dict:
    """
    Evaluate on ``loader``.  ``writer=None`` skips TensorBoard logging.  With ``run_dir`` the
    per-scan probabilities are written to ``predictions_<split>.csv``.  The protocol metrics (computed
    from those probabilities) are always returned under ``protocol_metrics``.
    """
    res = run_epoch(model, loader, criterion, None, device,
                    aux_criteria=aux_criteria, aux_weight=aux_weight,
                    main_weight=main_weight)
    loss, labels, preds = res["loss"], res["labels"], res["preds"]

    bacc  = balanced_accuracy_score(labels, preds)
    kappa = cohen_kappa_score(labels, preds, weights="quadratic")
    report = classification_report(
        labels, preds,
        labels=list(range(N_CLASSES)),
        target_names=[INT_TO_STR[i] for i in range(N_CLASSES)],
        output_dict=True,
        zero_division=0,
    )
    ori = orientation_metrics(res)

    if writer is not None:
        writer.add_scalar(f"{split}/loss",              loss,  epoch)
        writer.add_scalar(f"{split}/balanced_accuracy", bacc,  epoch)
        writer.add_scalar(f"{split}/quadratic_kappa",   kappa, epoch)
        for cls_idx in range(N_CLASSES):
            cls_name = INT_TO_STR[cls_idx]
            f1 = report.get(cls_name, {}).get("f1-score", 0.0)
            writer.add_scalar(f"{split}/f1_{cls_name.replace('/', '_')}", f1, epoch)
        for k, v in ori.items():
            writer.add_scalar(f"{split}/{k}", v, epoch)

    logger.info(
        "Epoch %3d  %s — loss=%.4f  bacc=%.4f  kappa=%.4f%s",
        epoch, split.upper(), loss, bacc, kappa,
        ("  | " + "  ".join(f"{k}={v:.3f}" for k, v in ori.items())) if ori else "",
    )
    out = {"loss": loss, "balanced_accuracy": bacc, "quadratic_kappa": kappa,
           "classification_report": report, "aux_loss": res["aux_loss"],
           "orientation": ori}
    out["protocol_metrics"] = (
        export_predictions(run_dir, split, res["scan_ids"], labels, res["proba"]) if run_dir is not None
        else point_metrics(labels, res["proba"]))
    return out


# ── main ─────────────────────────────────────────────────────────────────────

def main(cfg: dict):
    set_seed(get_seed(cfg))
    augmentation = resolve_level(cfg["data"].get("augmentation", "none"))   # fail on a typo before loading data
    split_seed = get_split_seed(cfg)
    run_dir = Path(cfg["output"]["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    save_resolved_config(cfg, run_dir)
    writer = SummaryWriter(log_dir=str(run_dir / "tb"))

    device = resolve_device(cfg.get("device", "auto"))
    logger.info("Using device: %s", device)

    # ── data ──────────────────────────────────────────────────────────────────
    full_ds = SwoopDataset(
        data_root=cfg["data"]["data_root"],
        label_files=cfg["data"]["label_files"],
        qc_col=cfg["data"].get("qc_col", "QC_all_T2"),
        dataset_filter=cfg["data"].get("dataset_filter"),
        max_scans=cfg["data"].get("max_scans"),
        subset_seed=split_seed,
    )
    train_swoop, val_swoop, test_swoop, eval_name = make_splits(full_ds, cfg, split_seed)

    # Optionally augment the training set with synthetic Poor scans (only those
    # derived from training participants, to avoid leakage into val/test)
    synth_tsv = cfg["data"].get("synthetic_label_file")
    if synth_tsv:
        import pandas as pd
        synth_df = load_synthetic_rows(
            synth_tsv, train_participants=train_swoop.df["participant_id"].unique(),
            max_scans=cfg["data"].get("synthetic_max_scans"), seed=split_seed,
            kinds=cfg["data"].get("synthetic_kinds"), age_range=cfg["data"].get("age_range_months"),
        )
        train_swoop.df = pd.concat([train_swoop.df, synth_df], ignore_index=True)
        logger.info(
            "Added %d synthetic Poor scans; total train=%d",
            len(synth_df), len(train_swoop),
        )

    cache_dir = Path(cfg["output"].get("cache_dir", run_dir / "vol_cache"))
    img_size  = cfg["model"].get("img_size", 224)

    logger.info("Training augmentation: %s", augmentation)

    def _make_slice_ds(swoop_ds, shuffle):
        sds = SliceBagDataset(swoop_ds, img_size=img_size, cache_dir=cache_dir,
                              slice_axes=cfg["data"].get("slice_axes"),
                              slice_range=cfg["data"].get("slice_range"),
                              augmentation=augmentation if shuffle else "none")   # training loader only
        return make_loader(sds, shuffle=shuffle,
                           num_workers=cfg.get("num_workers", 4),
                           pin_memory=(device.type == "cuda"))

    train_loader = _make_slice_ds(train_swoop, shuffle=True)
    val_loader   = _make_slice_ds(val_swoop,   shuffle=False)
    test_loader  = _make_slice_ds(test_swoop,  shuffle=False)

    logger.info("Train=%d  Val=%d  %s=%d scans",
                len(train_swoop), len(val_swoop), eval_name.capitalize(), len(test_swoop))

    # ── model ─────────────────────────────────────────────────────────────────
    model_cfg = cfg.get("model", {})
    main_weight = float(cfg.get("loss", {}).get("main_weight", 1.0))
    if main_weight < 0:
        raise ValueError("loss.main_weight must be >= 0")
    if main_weight == 0 and not model_cfg.get("aux_heads", False):
        raise ValueError(
            "loss.main_weight=0 turns the fusion head off, so the overall prediction "
            "is the worst of the per-orientation outputs; this needs model.aux_heads: true."
        )
    model = SiameseMILCNN(
        pretrained=model_cfg.get("pretrained", True),
        freeze_backbone=model_cfg.get("freeze_backbone", False),
        embed_dim=model_cfg.get("embed_dim", 512),
        attention_hidden=model_cfg.get("attention_hidden", 128),
        dropout=model_cfg.get("dropout", 0.3),
        aux_heads=model_cfg.get("aux_heads", False),
        fusion_head=main_weight > 0,
        pooling=model_cfg.get("pooling", "attention"),
        backbone=model_cfg.get("backbone", "mobilenet_v2"),
    ).to(device)
    if cfg["training"].get("channels_last", False):
        model.use_channels_last()
    logger.info("Overall prediction: %s",
                "fused head" if main_weight > 0 else "worst of per-orientation heads (fusion head off)")

    logger.info("Trainable parameters: %s", f"{model.n_trainable_params():,}")

    # ── loss, optimiser, scheduler ────────────────────────────────────────────
    class_weights = compute_class_weights(train_swoop.labels, N_CLASSES, device)
    criterion = HyperfindLoss.from_config(cfg, class_weights=class_weights).to(device)

    # Auxiliary per-orientation losses (class weights from each orientation's own
    # label distribution; unlabelled scans are ignored)
    aux_criteria, aux_weight = None, 0.0
    if model.use_aux_heads:
        aux_weight = float(cfg.get("loss", {}).get("aux_weight", 0.5))
        aux_criteria = {}
        for ori, key in zip(ORIENTATIONS, ("axi", "cor", "sag")):
            lab = train_swoop.df[f"label_{key}"].to_numpy()
            lab = lab[lab != IGNORE_LABEL]
            w = compute_class_weights(lab, N_CLASSES, device) if len(lab) else None
            aux_criteria[ori] = HyperfindLoss.from_config(cfg, class_weights=w).to(device)
        logger.info("Auxiliary per-orientation heads on (weight=%.2f)", aux_weight)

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
    stopper      = early_stopper_from_config(train_cfg)
    best_bacc    = float("nan")      # val balanced accuracy at the selected checkpoint
    best_ckpt    = run_dir / "best_model.pt"

    for epoch in range(1, n_epochs + 1):
        t0 = time.time()
        tr = run_epoch(
            model, train_loader, criterion, optimiser, device,
            grad_clip=train_cfg.get("grad_clip", 1.0),
            scaler=scaler,
            aux_criteria=aux_criteria, aux_weight=aux_weight, main_weight=main_weight,
        )
        tr_loss, tr_labels, tr_preds = tr["loss"], tr["labels"], tr["preds"]
        scheduler.step()

        tr_bacc = balanced_accuracy_score(tr_labels, tr_preds)
        writer.add_scalar("train/loss",              tr_loss,  epoch)
        writer.add_scalar("train/balanced_accuracy", tr_bacc,  epoch)
        writer.add_scalar("train/lr", optimiser.param_groups[0]["lr"], epoch)
        logger.info(
            "Epoch %3d  TRAIN — loss=%.4f  bacc=%.4f  (%.1fs)",
            epoch, tr_loss, tr_bacc, time.time() - t0,
        )

        val_metrics = evaluate(model, val_loader, criterion, device, "val", writer, epoch,
                                aux_criteria=aux_criteria, aux_weight=aux_weight,
                                main_weight=main_weight)

        # Early stopping on the validation score training.early_stop_metric (default balanced accuracy)
        scores = {"balanced_accuracy": val_metrics["balanced_accuracy"],
                  "quadratic_kappa": val_metrics["quadratic_kappa"], "loss": val_metrics["loss"],
                  **val_metrics["protocol_metrics"]}
        if stopper.update(stopper.score(scores), epoch):
            best_bacc = val_metrics["balanced_accuracy"]
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimiser_state": optimiser.state_dict(),
                "val_bacc": best_bacc,
                "cfg": cfg,
            }, best_ckpt)
            logger.info("  ✓ New best val %s=%.4f — checkpoint saved.", stopper.metric, stopper.best)
        elif stopper.should_stop:
            logger.info("Early stopping at epoch %d (no improvement in val %s for %d epochs).",
                        epoch, stopper.metric, stopper.patience)
            break

    # ── final evaluation on test set ──────────────────────────────────────────
    logger.info("Loading best checkpoint for test evaluation...")
    ckpt = torch.load(best_ckpt, map_location=device)
    model.load_state_dict(ckpt["model_state"])

    test_metrics = evaluate(model, test_loader, criterion, device, eval_name, writer, epoch,
                                 aux_criteria=aux_criteria, aux_weight=aux_weight,
                                 main_weight=main_weight, run_dir=run_dir)
    # validation scans with the best checkpoint too (not logged to TensorBoard: it already has every epoch)
    val_metrics = evaluate(model, val_loader, criterion, device, "val", None, epoch,
                           aux_criteria=aux_criteria, aux_weight=aux_weight,
                           main_weight=main_weight, run_dir=run_dir)

    results = {
        "best_val_balanced_accuracy": best_bacc,
        "best_epoch": int(ckpt["epoch"]),
        "early_stopping": stopper.summary(),
        "val": val_metrics,
        eval_name: test_metrics,
    }
    with open(run_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    writer.close()
    finish_checkpoint(best_ckpt, cfg.get("output", {}).get("keep_checkpoint", True))
    logger.info("Done. TensorBoard: tensorboard --logdir %s", run_dir / "tb")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train HYPERFIND CNN (Model B)")
    add_config_args(parser)
    args = parser.parse_args()
    main(load_config(args.config, args.overrides))
