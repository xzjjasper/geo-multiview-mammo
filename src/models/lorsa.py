"""LoRSA (Low-Rank + Dynamically Structured-Sparse Residual Adaptation) linear wrapper.

Inspired by arXiv:2608.07749 ("LoRSA: Toward Generalizable Parameter-Efficient
Fine-Tuning for Biomedical Downstream Tasks").
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRSALinear(nn.Module):
    """Wraps a frozen nn.Linear with a dense low-rank branch + structured-sparse residual branch."""

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int = 16,
        sparse_rank: int = 8,
        alpha: float = 32.0,
        sparse_keep_ratio: float = 0.25,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.base = base_layer
        for p in self.base.parameters():
            p.requires_grad = False

        in_features = base_layer.in_features
        out_features = base_layer.out_features

        self.rank = rank
        self.sparse_rank = sparse_rank
        self.scaling = alpha / max(1, rank)
        self.sparse_scaling = (alpha * 0.5) / max(1, sparse_rank)
        self.sparse_keep_ratio = sparse_keep_ratio
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # Global dense low-rank branch: B @ A
        self.lora_A = nn.Parameter(torch.empty(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))

        # Local dynamically structured-sparse low-rank residual branch: S_B @ (gate * S_A)
        self.sparse_A = nn.Parameter(torch.empty(sparse_rank, in_features))
        self.sparse_B = nn.Parameter(torch.zeros(out_features, sparse_rank))
        self.sparse_gate_logits = nn.Parameter(torch.zeros(out_features))

        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.sparse_A, a=math.sqrt(5))

    def _dynamic_sparse_mask(self, dtype: torch.dtype) -> torch.Tensor:
        """Differentiable top-k structured output-channel mask (Straight-Through Estimator)."""
        scores = self.sparse_gate_logits.abs()
        k = max(1, int(round(scores.numel() * self.sparse_keep_ratio)))
        topk_vals, _ = torch.topk(scores, k)
        thresh = topk_vals[-1]
        hard_mask = (scores >= thresh).to(dtype)
        soft_mask = torch.sigmoid(self.sparse_gate_logits).to(dtype)
        return hard_mask - soft_mask.detach() + soft_mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        x_d = self.drop(x)
        dense_delta = F.linear(F.linear(x_d, self.lora_A), self.lora_B) * self.scaling
        sparse_raw = F.linear(F.linear(x_d, self.sparse_A), self.sparse_B) * self.sparse_scaling
        mask = self._dynamic_sparse_mask(sparse_raw.dtype)
        return out + dense_delta + sparse_raw * mask


def inject_lorsa(
    module: nn.Module,
    target_suffixes: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "query", "key", "value"),
    rank: int = 16,
    sparse_rank: int = 8,
    alpha: float = 32.0,
    sparse_keep_ratio: float = 0.25,
    dropout: float = 0.05,
) -> int:
    """In-place replace matching nn.Linear leaves inside `module` with LoRSALinear."""
    replaced = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and any(name.endswith(s) for s in target_suffixes):
            setattr(
                module,
                name,
                LoRSALinear(
                    child,
                    rank=rank,
                    sparse_rank=sparse_rank,
                    alpha=alpha,
                    sparse_keep_ratio=sparse_keep_ratio,
                    dropout=dropout,
                ),
            )
            replaced += 1
        else:
            replaced += inject_lorsa(
                child,
                target_suffixes=target_suffixes,
                rank=rank,
                sparse_rank=sparse_rank,
                alpha=alpha,
                sparse_keep_ratio=sparse_keep_ratio,
                dropout=dropout,
            )
    return replaced
