"""Class-Query Multi-Task Prediction Head with native per-class spatial activation maps."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.models.fusion import MultiHeadCrossAttention


class ClassQueryMultiTaskHead(nn.Module):
    """Uses learnable per-task queries to attend over breast spatial tokens.

    Queries (7 total):
      0: Architectural_Distortion
      1: Asymmetry_All
      2: Mass
      3: Suspicious_Calcification
      4: Any_Abnormality
      5: BI-RADS (predicts 5-class BI-RADS + binary BI-RADS >= 4)
      6: Density (predicts 4-class Breast Density A-D)

    Because each abnormality class has its own query, the cross-attention weights
    natively yield class-specific spatial activation maps on CC and MLO views!
    """

    NUM_FINDINGS = 5
    NUM_QUERIES = 7  # 5 findings + 1 birads + 1 density

    def __init__(
        self,
        dim: int = 384,
        num_heads: int = 8,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.queries = nn.Parameter(torch.randn(1, self.NUM_QUERIES, dim) * 0.02)
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.cross_attn = MultiHeadCrossAttention(dim, num_heads=num_heads, dropout=dropout)
        self.out_norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

        # Independent linear classifiers for the 5 binary abnormality queries
        self.finding_weights = nn.Parameter(torch.randn(self.NUM_FINDINGS, dim) * 0.02)
        self.finding_bias = nn.Parameter(torch.zeros(self.NUM_FINDINGS))

        # Auxiliary heads
        self.birads_5cls = nn.Linear(dim, 5)
        self.suspicious_b4 = nn.Linear(dim, 1)
        self.density_4cls = nn.Linear(dim, 4)

    def forward(
        self,
        spatial_tokens: torch.Tensor,
        return_attn: bool = False,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            spatial_tokens: (N_items, M_tokens, D)
                - In multi-view mode: N_items = B * 2 (each breast), M_tokens = 2 * H' * W' ([CC, MLO])
                - In single-view mode: N_items = B * 4 (each view), M_tokens = H' * W'
        Returns:
            dict with logits, breast_embed (for asymmetry loss), and optional attn_maps (N_items, 7, M_tokens).
        """
        n_items = spatial_tokens.shape[0]
        q = self.queries.expand(n_items, -1, -1)
        kv = self.norm_kv(spatial_tokens)

        q_out, attn_weights = self.cross_attn(
            self.norm_q(q),
            kv,
            kv,
            need_weights=return_attn,
        )
        q_out = self.out_norm(q + q_out)
        q_drop = self.drop(q_out)

        # 5 finding logits via per-class dot product: (N_items, 5)
        f_feats = q_drop[:, : self.NUM_FINDINGS, :]
        finding_logits = (f_feats * self.finding_weights.unsqueeze(0)).sum(dim=-1) + self.finding_bias

        birads_feat = q_drop[:, 5, :]
        birads_logits = self.birads_5cls(birads_feat)  # (N_items, 5)
        suspicious_logit = self.suspicious_b4(birads_feat).squeeze(-1)  # (N_items,)

        density_feat = q_drop[:, 6, :]
        density_logits = self.density_4cls(density_feat)  # (N_items, 4)

        # Compact breast representation (Any_Abnormality + BI-RADS queries) for STA-Risk asymmetry margin
        breast_embed = 0.5 * (q_out[:, 4, :] + q_out[:, 5, :])

        out: dict[str, torch.Tensor] = {
            "finding_logits": finding_logits,
            "birads_logits": birads_logits,
            "suspicious_logit": suspicious_logit,
            "density_logits": density_logits,
            "breast_embed": breast_embed,
        }
        if return_attn and attn_weights is not None:
            out["query_attn"] = attn_weights  # (N_items, 7, M_tokens)
        return out
