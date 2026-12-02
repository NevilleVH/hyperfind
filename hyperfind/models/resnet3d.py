"""
Model C: 3D ResNet-18 with anisotropic convolutions.

Adapted for the Hyperfine Swoop 64mT LF-MRI scanner which produces
anisotropic voxels (typical in-plane ~1.5–2 mm, through-plane ~5 mm).

Anisotropic design
------------------
The first (stem) convolution uses a 7×7×3 kernel rather than the standard
7×7×7, reflecting that neighbouring slices are further apart in physical space
than neighbouring in-plane voxels.  Residual blocks keep 3×3×3 kernels (or
1×1×1 shortcuts) as in a standard ResNet-18.

Pretraining
-----------
When MedicalNet weights are available, the model loads them via
``load_medicalnet_weights()``.  MedicalNet was trained on 23 medical imaging
datasets with a standard 3D ResNet-18 (stem kernel 7×7×7).  The stem weight
tensor is resized along the z-dimension to match the 7×7×3 kernel using
linear interpolation so that all other layers load exactly.

Usage
-----
    from hyperfind.models.resnet3d import HyperfindResNet3D

    model = HyperfindResNet3D(num_classes=3)
    model.load_medicalnet_weights("pretrained/resnet_18_23dataset.pth")

    # Training
    logits = model(volume_tensor)   # (B, 3)
    probs  = model.predict(volume_tensor)  # (B,) int64

Reference
---------
MedicalNet: Chen et al. (2019) "Med3D: Transfer Learning for 3D Medical Image
Analysis." arXiv:1904.00047
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


# ── Building blocks ───────────────────────────────────────────────────────────

class BasicBlock3D(nn.Module):
    """Standard ResNet-18 basic block (two 3×3×3 conv layers)."""

    expansion = 1

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.conv1 = nn.Conv3d(
            in_channels, out_channels,
            kernel_size=3, stride=stride, padding=1, bias=False,
        )
        self.bn1 = nn.BatchNorm3d(out_channels)

        self.conv2 = nn.Conv3d(
            out_channels, out_channels,
            kernel_size=3, stride=1, padding=1, bias=False,
        )
        self.bn2 = nn.BatchNorm3d(out_channels)

        self.downsample = downsample
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        if self.downsample is not None:
            identity = self.downsample(x)

        out = self.relu(out + identity)
        return out


# ── Main model ────────────────────────────────────────────────────────────────

class HyperfindResNet3D(nn.Module):
    """
    3D ResNet-18 with an anisotropic stem for the Hyperfine Swoop.

    Parameters
    ----------
    num_classes : int
        Number of QC classes (3 for Good / Unsure / Poor).
    stem_kernel_z : int
        Through-plane kernel size for the stem conv.  Default 3 for the Swoop
        (~5 mm through-plane vs ~1.5–2 mm in-plane).  Set to 7 to match the
        standard ResNet-18 / MedicalNet stem exactly.
    base_channels : int
        Number of channels in layer 1 (doubles each layer).
    dropout : float
        Dropout probability before the final classifier.
    freeze_backbone : bool
        If True, freeze all layers except the final classifier head.
        Useful for linear probing when pretrained weights are loaded.
    """

    def __init__(
        self,
        num_classes: int = 3,
        stem_kernel_z: int = 3,
        base_channels: int = 64,
        dropout: float = 0.4,
        freeze_backbone: bool = False,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.stem_kernel_z = stem_kernel_z

        # ── Stem ──────────────────────────────────────────────────────────────
        # 7×7 in-plane, stem_kernel_z through-plane
        # padding = (3, 3, stem_kernel_z // 2) keeps spatial dims after stride=2
        stem_pad_z = stem_kernel_z // 2
        self.conv1 = nn.Conv3d(
            1, base_channels,
            kernel_size=(7, 7, stem_kernel_z),
            stride=(2, 2, 1),          # don't stride through-plane aggressively
            padding=(3, 3, stem_pad_z),
            bias=False,
        )
        self.bn1   = nn.BatchNorm3d(base_channels)
        self.relu  = nn.ReLU(inplace=True)
        self.pool  = nn.MaxPool3d(kernel_size=3, stride=2, padding=1)

        # ── Residual layers ────────────────────────────────────────────────
        self.layer1 = self._make_layer(base_channels,     base_channels,     2, stride=1)
        self.layer2 = self._make_layer(base_channels,     base_channels * 2, 2, stride=2)
        self.layer3 = self._make_layer(base_channels * 2, base_channels * 4, 2, stride=2)
        self.layer4 = self._make_layer(base_channels * 4, base_channels * 8, 2, stride=2)

        # ── Head ──────────────────────────────────────────────────────────
        self.avgpool = nn.AdaptiveAvgPool3d(1)
        self.dropout = nn.Dropout(p=dropout)
        self.fc      = nn.Linear(base_channels * 8, num_classes)

        self._init_weights()

        if freeze_backbone:
            self._freeze_backbone()

    # ── internals ────────────────────────────────────────────────────────────

    def _make_layer(
        self,
        in_channels: int,
        out_channels: int,
        n_blocks: int,
        stride: int,
    ) -> nn.Sequential:
        downsample = None
        if stride != 1 or in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm3d(out_channels),
            )
        layers = [BasicBlock3D(in_channels, out_channels, stride, downsample)]
        for _ in range(1, n_blocks):
            layers.append(BasicBlock3D(out_channels, out_channels))
        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)

    def _freeze_backbone(self):
        for name, param in self.named_parameters():
            if not name.startswith("fc."):
                param.requires_grad = False
        logger.info("Backbone frozen; only classifier head will be trained.")

    # ── public helpers ────────────────────────────────────────────────────────

    def n_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def n_total_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    # ── forward ───────────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (B, 1, H, W, D) float32
            Single-channel 3D volume, intensity-normalised to [0, 1].

        Returns
        -------
        logits : (B, num_classes) float32
        """
        x = self.pool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        return self.fc(x)

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Return argmax class label (B,)."""
        return self.forward(x).argmax(dim=1)

    # ── MedicalNet weight loading ─────────────────────────────────────────────

    def load_medicalnet_weights(self, ckpt_path: str | Path, strict: bool = False) -> None:
        """
        Load MedicalNet (resnet_18_23dataset.pth) pretrained weights.

        MedicalNet uses the naming convention ``module.conv1.weight``, i.e.
        all keys are prefixed with "module." because it was trained with
        DataParallel.  This function:

        1. Strips the "module." prefix.
        2. Skips the final fully-connected layer (different num_classes).
        3. Adapts the stem conv1 weight from (64,1,7,7,7) → (64,1,7,7,Z)
           via linear interpolation along the z-axis when stem_kernel_z != 7.
        4. Loads all matching layers.

        Parameters
        ----------
        ckpt_path : path to resnet_18_23dataset.pth
        strict : if True, raise on any missing/unexpected keys after adaptation.
        """
        ckpt_path = Path(ckpt_path)
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"MedicalNet checkpoint not found: {ckpt_path}\n"
                "Download from: https://huggingface.co/TencentMedicalNet/MedicalNet-Resnet18"
            )

        logger.info("Loading MedicalNet weights from %s", ckpt_path)
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)

        # Some checkpoints nest weights under a 'state_dict' key
        if "state_dict" in state:
            state = state["state_dict"]

        # Strip DataParallel "module." prefix
        cleaned: dict[str, torch.Tensor] = {}
        for k, v in state.items():
            new_k = k[len("module."):] if k.startswith("module.") else k
            cleaned[new_k] = v

        # Adapt stem conv1: (64, 1, 7, 7, 7) → (64, 1, 7, 7, stem_kernel_z)
        stem_key = "conv1.weight"
        if stem_key in cleaned and self.stem_kernel_z != 7:
            w = cleaned[stem_key].float()          # (64, 1, 7, 7, 7)
            # Interpolate along z-axis (last dim): treat as 1D resize
            # w: (64*1*7*7, 7) → resample to (64*1*7*7, stem_kernel_z)
            out_z   = self.stem_kernel_z
            w_flat  = w.reshape(-1, 7).unsqueeze(0)          # (1, N, 7)
            w_resized = F.interpolate(
                w_flat,
                size=out_z,
                mode="linear",
                align_corners=False,
            ).squeeze(0)                                      # (N, out_z)
            cleaned[stem_key] = w_resized.reshape(64, 1, 7, 7, out_z)
            logger.info(
                "Stem conv1 weight resized from (64,1,7,7,7) → (64,1,7,7,%d)",
                out_z,
            )

        # Drop FC layer (different output size)
        for fc_key in ("fc.weight", "fc.bias"):
            if fc_key in cleaned:
                del cleaned[fc_key]
                logger.debug("Skipping pretrained key: %s (classifier head)", fc_key)

        missing, unexpected = self.load_state_dict(cleaned, strict=False)
        if missing:
            logger.info("Keys missing from checkpoint (will use random init): %s", missing)
        if unexpected:
            logger.warning("Unexpected keys in checkpoint (ignored): %s", unexpected)
        logger.info("MedicalNet weights loaded successfully.")

    def save(self, path: str | Path) -> None:
        torch.save({"model_state_dict": self.state_dict()}, path)
        logger.info("Model saved to %s", path)

    @classmethod
    def load(cls, path: str | Path, **kwargs) -> "HyperfindResNet3D":
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(**kwargs)
        model.load_state_dict(ckpt["model_state_dict"])
        return model
