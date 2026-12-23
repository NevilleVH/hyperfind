"""
Attention-based Multiple Instance Learning (MIL) pooling.

Reference: Ilse et al. (2018) "Attention-based Deep Multiple Instance
Learning", ICML. https://arxiv.org/abs/1802.04712

Given a bag of instance embeddings (n_slices × embed_dim), produces:
  - a single bag-level embedding (embed_dim,)
  - attention weights (n_slices,) — sum to 1, interpretable per slice

The attention network is a two-layer MLP:
  a_k = softmax( w^T tanh(V h_k) )
  z   = sum_k( a_k * h_k )

where h_k is the k-th instance embedding.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionMIL(nn.Module):
    """
    Attention MIL pooling layer.

    Parameters
    ----------
    embed_dim : int
        Dimensionality of each instance embedding.
    hidden_dim : int
        Hidden size of the attention network (default 128).
    dropout : float
        Dropout on the attention weights (default 0.25).
    """

    def __init__(
        self,
        embed_dim: int,
        hidden_dim: int = 128,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),   # scalar score per instance
        )

    def forward(self, H: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        H : (n_instances, embed_dim)

        Returns
        -------
        bag_embedding : (embed_dim,)
        attention_weights : (n_instances,)   — sum to 1
        """
        # Raw attention scores: (n_instances, 1)
        scores = self.attention(H)
        # Normalise to probabilities: (n_instances, 1)
        weights = F.softmax(scores, dim=0)
        # Weighted sum: (1, embed_dim) → (embed_dim,)
        bag_embedding = (weights * H).sum(dim=0)
        return bag_embedding, weights.squeeze(1)


class MeanMIL(nn.Module):
    """
    Mean pooling over the instances of a bag: every slice counts equally.

    Same interface as ``AttentionMIL`` (so the two are interchangeable), but with no parameters; the returned
    "attention" weights are uniform (1 / n_instances).  Used to test whether learned attention helps.
    """

    def forward(self, H: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = H.shape[0]
        return H.mean(dim=0), H.new_full((n,), 1.0 / n)
