"""
Model B: Siamese MobileNetV2 + Attention MIL for scan-level QC classification.

Architecture
------------

                    ┌─────────────────────────────────┐
  Axial slices      │  Shared MobileNetV2 backbone     │
  (N_ax,  3,H,W) ──►  (feature extractor, no head)    ├──► (N_ax,  D)
                    │                                   │
  Coronal slices    │  Same weights applied to each     │
  (N_cor, 3,H,W) ──►  slice independently (Siamese)   ├──► (N_cor, D)
                    │                                   │
  Sagittal slices   │                                   │
  (N_sag, 3,H,W) ──►                                  ├──► (N_sag, D)
                    └─────────────────────────────────┘
                              │                │                │
                    AttentionMIL        AttentionMIL     AttentionMIL
                              │                │                │
                           emb_ax          emb_cor         emb_sag   (each D-dim)
                              └────────────────┴────────────────┘
                                               │
                                        concat → (3D,)
                                               │
                                       projection (3D → D)
                                               │
                                       classifier (D → 3 classes)

D = backbone output dim (1280 for MobileNetV2).

The three orientation embeddings are concatenated before the head so the
classifier can learn cross-orientation interactions (e.g. motion visible
in axial but not sagittal → Unsure/Borderline).

Outputs
-------
logits        : (3,)              — raw class scores
attention     : dict with keys "axial", "coronal", "sagittal"
                each a (N_slices,) tensor of attention weights
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from hyperfind.models.mil_attention import AttentionMIL, MeanMIL

N_CLASSES = 3
_BACKBONE_OUT_DIM = 1280   # MobileNetV2 final feature dim


class SiameseMILCNN(nn.Module):
    """
    Siamese MobileNetV2 + Attention MIL scan-level QC classifier.

    Parameters
    ----------
    pretrained : bool
        Load ImageNet weights for MobileNetV2 (strongly recommended).
    freeze_backbone : bool
        If True, backbone weights are frozen and only the MIL + head
        are trained.  Useful for a quick baseline with little data.
    embed_dim : int
        Projected embedding dim before the classifier head.
    attention_hidden : int
        Hidden dim of the attention MLP.
    pooling : "attention" | "mean"
        How the slices of one orientation are combined: learned attention weights, or a plain mean.
    dropout : float
        Dropout before the final classifier.
    aux_heads : bool
        Add one small linear classifier per orientation on that orientation's
        pooled embedding.  They are trained on the per-orientation QC labels
        (``quality_AXI/COR/SAG_T2``) and give the fusion head a per-orientation
        learning signal.  The main (fused) prediction path is unchanged.
    fusion_head : bool
        If False, the fusion head is not built and the overall prediction is the
        worst (max) of the three per-orientation predictions.  Requires
        ``aux_heads=True``; ``forward`` then needs ``return_aux=True`` and
        returns ``logits=None``.
    """

    def __init__(
        self,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        embed_dim: int = 512,
        attention_hidden: int = 128,
        dropout: float = 0.3,
        aux_heads: bool = False,
        fusion_head: bool = True,
        pooling: str = "attention",
    ):
        super().__init__()
        if pooling not in ("attention", "mean"):
            raise ValueError(f"pooling must be 'attention' or 'mean', got {pooling!r}")
        if not fusion_head and not aux_heads:
            raise ValueError("fusion_head=False requires aux_heads=True")
        self.use_aux_heads = aux_heads
        self.use_fusion_head = fusion_head

        # ── shared backbone ───────────────────────────────────────────────────
        weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = mobilenet_v2(weights=weights)
        # Remove the classifier head; keep the feature extractor + adaptive pool
        self.backbone = nn.Sequential(
            backbone.features,                      # conv stack
            nn.AdaptiveAvgPool2d((1, 1)),           # → (B, 1280, 1, 1)
            nn.Flatten(),                           # → (B, 1280)
        )

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        # ── per-orientation attention MIL poolers (share architecture, not weights) ──
        # They don't share weights because each orientation may attend differently
        def make_pool():
            return (AttentionMIL(_BACKBONE_OUT_DIM, attention_hidden, dropout) if pooling == "attention"
                    else MeanMIL())
        self.mil_axial    = make_pool()
        self.mil_coronal  = make_pool()
        self.mil_sagittal = make_pool()

        # ── fusion + classification head ──────────────────────────────────────
        fused_dim = _BACKBONE_OUT_DIM * 3   # concat of three orientation embeddings
        if fusion_head:
            self.head = nn.Sequential(
                nn.Linear(fused_dim, embed_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(embed_dim, N_CLASSES),
            )

        # ── auxiliary per-orientation heads (axial, coronal, sagittal) ────────
        if aux_heads:
            self.aux_heads = nn.ModuleDict({
                ori: nn.Sequential(nn.Dropout(dropout),
                                   nn.Linear(_BACKBONE_OUT_DIM, N_CLASSES))
                for ori in ("axial", "coronal", "sagittal")
            })

    # ── forward ───────────────────────────────────────────────────────────────

    def _embed_bag(self, bag: torch.Tensor) -> torch.Tensor:
        """
        Run backbone on each slice in the bag.

        Parameters
        ----------
        bag : (N_slices, 3, H, W)

        Returns
        -------
        embeddings : (N_slices, 1280)
        """
        return self.backbone(bag)   # handles the whole bag as a mini-batch

    def forward(
        self,
        axial:    torch.Tensor,   # (N_ax,  3, H, W)
        coronal:  torch.Tensor,   # (N_cor, 3, H, W)
        sagittal: torch.Tensor,   # (N_sag, 3, H, W)
        return_aux: bool = False,
    ):
        """
        Returns
        -------
        logits  : (3,)
        attn    : {"axial": (N_ax,), "coronal": (N_cor,), "sagittal": (N_sag,)}
        aux     : (3, 3) per-orientation logits, rows ordered
                  [axial, coronal, sagittal].  Only returned when
                  ``return_aux=True`` (requires ``aux_heads=True``).
        """
        if return_aux and not self.use_aux_heads:
            raise ValueError("return_aux=True requires SiameseMILCNN(aux_heads=True)")
        if not self.use_fusion_head and not return_aux:
            raise ValueError("fusion_head=False: call with return_aux=True "
                             "(overall prediction = worst of the per-orientation outputs)")
        # Embed all slices per orientation
        H_ax  = self._embed_bag(axial)
        H_cor = self._embed_bag(coronal)
        H_sag = self._embed_bag(sagittal)

        # Attention MIL pool → one embedding per orientation
        emb_ax,  attn_ax  = self.mil_axial(H_ax)
        emb_cor, attn_cor = self.mil_coronal(H_cor)
        emb_sag, attn_sag = self.mil_sagittal(H_sag)

        # Fuse orientations
        if self.use_fusion_head:
            fused  = torch.cat([emb_ax, emb_cor, emb_sag], dim=0)   # (3×1280,)
            logits = self.head(fused)                                 # (3,)
        else:
            logits = None

        attn = {
            "axial":    attn_ax,
            "coronal":  attn_cor,
            "sagittal": attn_sag,
        }
        if return_aux:
            aux = torch.stack([
                self.aux_heads["axial"](emb_ax),
                self.aux_heads["coronal"](emb_cor),
                self.aux_heads["sagittal"](emb_sag),
            ])                                                    # (3 orientations, 3 classes)
            return logits, attn, aux
        return logits, attn

    # ── convenience ───────────────────────────────────────────────────────────

    def predict(
        self,
        axial: torch.Tensor,
        coronal: torch.Tensor,
        sagittal: torch.Tensor,
    ) -> tuple[int, dict[str, torch.Tensor]]:
        """Single-scan inference. Returns (class_index, attention_dict).

        Without a fusion head the class is the worst of the per-orientation
        predictions.
        """
        self.eval()
        with torch.no_grad():
            if self.use_fusion_head:
                logits, attn = self(axial, coronal, sagittal)
                return int(logits.argmax().item()), attn
            _, attn, aux = self(axial, coronal, sagittal, return_aux=True)
            return int(aux.argmax(dim=1).max().item()), attn

    def n_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
