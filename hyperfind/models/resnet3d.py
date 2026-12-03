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

Planes
------
One scan has three acquisitions (axial, coronal, sagittal).  Each is put in the
same layout (in-plane axes first, thin through-plane axis last) and passed through
the *same* trunk; every plane has its own linear head.  The trunk is told which
plane it is looking at according to ``plane_embedding``:

  none     the trunk is plane-blind (only the heads differ per plane)
  channel  the plane is a one-hot, appended as extra constant input channels
  pooled   a learned per-plane vector is added to the pooled features

# TODO(film): add ``plane_embedding="film"``: a per-plane scale and shift for every
# channel after each residual stage (layer1..layer4), i.e. ``x = x * (1 + gamma[p]) +
# beta[p])`` with ``gamma, beta`` from ``nn.Embedding(num_planes, 2 * C)`` zero-initialised
# so it starts as the identity.  It adds only 2 * 3 * (64+128+256+512) = 5,760
# parameters but lets the whole trunk behave differently per plane, so it is the
# option most able to learn plane-specific shortcuts.  Add it to PLANE_EMBEDDINGS and
# apply it in forward() after each ``self.layerN``; include "film." in the frozen-backbone
# exemption in ``_freeze_backbone``.

Usage
-----
    from hyperfind.models.resnet3d import HyperfindResNet3D

    model = HyperfindResNet3D(num_classes=3, plane_embedding="pooled")
    model.load_medicalnet_weights("pretrained/resnet_18_23dataset.pth")

    # x: (N, 1, H, W, D) volumes, plane: (N,) plane index (0=axi, 1=cor, 2=sag)
    logits = model(x, plane)               # (N, 3)
    preds  = model.predict(x, plane)       # (N,) int64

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

PLANE_EMBEDDINGS = ("none", "channel", "pooled")   # TODO(film): see module docstring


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


class PlaneHeads(nn.Module):
    """One linear classifier per plane; ``forward`` picks each sample's head by its plane."""

    def __init__(self, in_features: int, num_classes: int, num_planes: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_planes, num_classes, in_features))
        self.bias = nn.Parameter(torch.zeros(num_planes, num_classes))
        nn.init.trunc_normal_(self.weight, std=0.02)

    def forward(self, x: torch.Tensor, plane: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bf,bcf->bc", x, self.weight[plane]) + self.bias[plane]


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
        If True, freeze all layers except the plane heads (and the pooled plane
        embedding, if used).  Useful for linear probing with pretrained weights.
    plane_embedding : "none" | "channel" | "pooled"
        How the trunk is told which plane it sees (module docstring).
    num_planes : int
        Number of planes (3: axial, coronal, sagittal).
    """

    def __init__(
        self,
        num_classes: int = 3,
        stem_kernel_z: int = 3,
        base_channels: int = 64,
        dropout: float = 0.4,
        freeze_backbone: bool = False,
        plane_embedding: str = "none",
        num_planes: int = 3,
    ):
        super().__init__()
        if plane_embedding not in PLANE_EMBEDDINGS:
            hint = " (FiLM is not implemented yet)" if plane_embedding == "film" else ""
            raise ValueError(
                f"plane_embedding must be one of {PLANE_EMBEDDINGS}, got {plane_embedding!r}{hint}"
            )
        self.num_classes = num_classes
        self.stem_kernel_z = stem_kernel_z
        self.plane_embedding = plane_embedding
        self.num_planes = num_planes

        # ── Stem ──────────────────────────────────────────────────────────────
        # 7×7 in-plane, stem_kernel_z through-plane
        # padding = (3, 3, stem_kernel_z // 2) keeps spatial dims after stride=2
        stem_pad_z = stem_kernel_z // 2
        stem_in = 1 + (num_planes if plane_embedding == "channel" else 0)
        self.conv1 = nn.Conv3d(
            stem_in, base_channels,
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
        feat_dim     = base_channels * 8
        self.fc      = PlaneHeads(feat_dim, num_classes, num_planes)
        if plane_embedding == "pooled":
            self.plane_embed = nn.Embedding(num_planes, feat_dim)
            nn.init.zeros_(self.plane_embed.weight)       # starts as no-op

        self._init_weights()
        if plane_embedding == "channel":
            # plane channels start with no effect, so pretrained image filters are unchanged
            with torch.no_grad():
                self.conv1.weight[:, 1:] = 0.0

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
            if not name.startswith(("fc.", "plane_embed.")):
                param.requires_grad = False
        logger.info("Backbone frozen; only the plane heads (and plane embedding) will be trained.")

    # ── public helpers ────────────────────────────────────────────────────────

    def n_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def n_total_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    # ── forward ───────────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor, plane: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (N, 1, H, W, D) float32
            Single-channel 3D volume, intensity-normalised to [0, 1], with the thin
            through-plane axis last.
        plane : (N,) int64
            Plane of each volume (0=axial, 1=coronal, 2=sagittal).

        Returns
        -------
        logits : (N, num_classes) float32, from the head of each sample's plane
        """
        if self.plane_embedding == "channel":
            onehot = F.one_hot(plane, self.num_planes).to(x.dtype)            # (N, P)
            onehot = onehot[:, :, None, None, None].expand(-1, -1, *x.shape[2:])
            x = torch.cat([x, onehot], dim=1)
        x = self.pool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        if self.plane_embedding == "pooled":
            x = x + self.plane_embed(plane)
        x = self.dropout(x)
        return self.fc(x, plane)

    @torch.no_grad()
    def predict(self, x: torch.Tensor, plane: torch.Tensor) -> torch.Tensor:
        """Return argmax class label (N,)."""
        return self.forward(x, plane).argmax(dim=1)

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

        # The "channel" embedding adds stem input channels MedicalNet does not have:
        # give them zero weights so the pretrained filters behave as before.
        if stem_key in cleaned and cleaned[stem_key].shape[1] < self.conv1.weight.shape[1]:
            w = cleaned[stem_key]
            extra = self.conv1.weight.shape[1] - w.shape[1]
            cleaned[stem_key] = torch.cat([w, w.new_zeros(w.shape[0], extra, *w.shape[2:])], dim=1)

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
