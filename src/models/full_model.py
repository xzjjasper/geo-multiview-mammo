"""End-to-end 4-view geometry-aware mammogram abnormality classification & localization model."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from src.models.backbones import BaseSpatialBackbone, build_backbone
from src.models.fusion import (
    BilateralAsymmetryBlock,
    SoftAPSliceCrossAttentionBlock,
    SpatialAdapter,
)
from src.models.heads import ClassQueryMultiTaskHead


class MultiViewMammoModel(nn.Module):
    """Unifies Backbone -> SpatialAdapter -> Ipsilateral AP-Slice -> Bilateral Asymmetry -> ClassQueryHead.

    Supported `fusion_mode` values (directly matching DESIGN.md ablations):
      - "single_view"             (E0):   No cross-view fusion; independent per-view head, CC+MLO avg
      - "unconstrained_cross_attn"(E2-C): Full patch CC<->MLO cross-attn (no AP mask) + bilateral
      - "ap_slice_only"           (E2-D): Soft AP-Slice CC<->MLO cross-attn only (no bilateral)
      - "full_geo_bilateral"      (E1/E3/E4): Soft AP-Slice CC<->MLO + Bilateral L<->R asymmetry
    """

    def __init__(
        self,
        backbone: BaseSpatialBackbone,
        embed_dim: int = 384,
        grid_size: tuple[int, int] = (48, 28),
        fusion_mode: str = "full_geo_bilateral",
        num_ipsi_layers: int = 2,
        num_heads: int = 8,
        ap_band_delta: int = 2,
        bilateral_radius: int = 4,
        dropout: float = 0.1,
        head_dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.embed_dim = embed_dim
        self.grid_h, self.grid_w = grid_size
        self.fusion_mode = fusion_mode

        self.adapter = SpatialAdapter(
            in_channels=backbone.out_channels,
            embed_dim=embed_dim,
            grid_size=grid_size,
            dropout=dropout,
        )

        # Stage 1: Ipsilateral CC <-> MLO Cross-Attention
        self.use_ipsilateral = fusion_mode in (
            "unconstrained_cross_attn",
            "ap_slice_only",
            "full_geo_bilateral",
        )
        eff_delta = -1 if fusion_mode == "unconstrained_cross_attn" else ap_band_delta
        if self.use_ipsilateral:
            self.ipsi_blocks = nn.ModuleList(
                [
                    SoftAPSliceCrossAttentionBlock(
                        dim=embed_dim,
                        num_heads=num_heads,
                        grid_size=grid_size,
                        band_delta=eff_delta,
                        dropout=dropout,
                    )
                    for _ in range(num_ipsi_layers)
                ]
            )
        else:
            self.ipsi_blocks = nn.ModuleList()

        # Stage 2: Contralateral Left <-> Right Bilateral Asymmetry
        self.use_bilateral = fusion_mode in ("unconstrained_cross_attn", "full_geo_bilateral")
        if self.use_bilateral:
            self.bilateral_block = BilateralAsymmetryBlock(
                dim=embed_dim,
                num_heads=num_heads,
                grid_size=grid_size,
                local_radius=bilateral_radius,
                dropout=dropout,
            )
        else:
            self.bilateral_block = None

        self.head = ClassQueryMultiTaskHead(
            dim=embed_dim, num_heads=num_heads, dropout=head_dropout
        )

    def set_stage(self, stage: int) -> None:
        """Stepped 2-Stage training switch: stage=1 freezes backbone; stage=2 enables PEFT."""
        if stage == 1:
            self.backbone.set_trainable(False)
        elif stage == 2:
            self.backbone.set_trainable(True)
        else:
            raise ValueError(f"Expected stage 1 or 2, got {stage}")

    def parameter_groups(
        self, backbone_lr: float, head_lr: float, weight_decay: float
    ) -> list[dict[str, Any]]:
        backbone_decay, backbone_nodecay = [], []
        head_decay, head_nodecay = [], []

        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            is_no_decay = p.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower() or "embed" in name.lower()
            if name.startswith("backbone."):
                (backbone_nodecay if is_no_decay else backbone_decay).append(p)
            else:
                (head_nodecay if is_no_decay else head_decay).append(p)

        groups = []
        if backbone_decay:
            groups.append({"params": backbone_decay, "lr": backbone_lr, "weight_decay": weight_decay})
        if backbone_nodecay:
            groups.append({"params": backbone_nodecay, "lr": backbone_lr, "weight_decay": 0.0})
        if head_decay:
            groups.append({"params": head_decay, "lr": head_lr, "weight_decay": weight_decay})
        if head_nodecay:
            groups.append({"params": head_nodecay, "lr": head_lr, "weight_decay": 0.0})
        return groups

    def forward(
        self,
        images: torch.Tensor,
        return_explain: bool = False,
    ) -> dict[str, Any]:
        """
        Args:
            images: (B, 4, 3, H, W) ordered as [L_CC, L_MLO, R_CC, R_MLO].
            return_explain: if True, returns spatial Class-Query activation maps and CC<->MLO attn.
        """
        bsz, n_views, c, h, w = images.shape
        assert n_views == 4

        flat_imgs = images.view(bsz * 4, c, h, w)
        feat_maps = self.backbone(flat_imgs)  # (B*4, C_b, H_f, W_f)

        # (B, 2_sides, 2_views, N_spatial, D)
        tokens = self.adapter(feat_maps)
        n_spatial = self.grid_h * self.grid_w

        cross_view_attn: dict[str, torch.Tensor] | None = None

        if self.fusion_mode == "single_view":
            # Independent single-view head over each of the 4 views -> average CC & MLO logits per breast
            view_tokens = tokens.view(bsz * 4, n_spatial, self.embed_dim)
            raw_out = self.head(view_tokens, return_attn=return_explain)

            finding_logits = raw_out["finding_logits"].view(bsz, 2, 2, -1).mean(dim=2)
            birads_logits = raw_out["birads_logits"].view(bsz, 2, 2, -1).mean(dim=2)
            suspicious_logit = raw_out["suspicious_logit"].view(bsz, 2, 2).mean(dim=2)
            density_logits = raw_out["density_logits"].view(bsz, 2, 2, -1).mean(dim=2)
            breast_embed = raw_out["breast_embed"].view(bsz, 2, 2, -1).mean(dim=2)

            out: dict[str, Any] = {
                "finding_logits": finding_logits,  # (B, 2, 5)
                "birads_logits": birads_logits,  # (B, 2, 5)
                "suspicious_logit": suspicious_logit,  # (B, 2)
                "density_logits": density_logits,  # (B, 2, 4)
                "breast_embed": breast_embed,  # (B, 2, D)
                "patient_suspicious_logit": suspicious_logit.max(dim=1).values,  # (B,)
            }
            if return_explain and "query_attn" in raw_out:
                # (B*4, 7, H'*W') -> (B, 2_sides, 7_queries, 2_views, H', W')
                qa = raw_out["query_attn"].view(bsz, 2, 2, -1, self.grid_h, self.grid_w)
                out["activation_maps"] = qa.permute(0, 1, 3, 2, 4, 5).contiguous()
            return out

        # Stage 1: Ipsilateral CC <-> MLO Cross-Attention per breast
        cc = tokens[:, :, 0, :, :].reshape(bsz * 2, n_spatial, self.embed_dim)
        mlo = tokens[:, :, 1, :, :].reshape(bsz * 2, n_spatial, self.embed_dim)

        for idx, blk in enumerate(self.ipsi_blocks):
            want_attn = return_explain and (idx == len(self.ipsi_blocks) - 1)
            cc, mlo, cv_attn = blk(cc, mlo, return_attn=want_attn)
            if want_attn and cv_attn is not None:
                cross_view_attn = {
                    "cc2mlo": cv_attn["cc2mlo"].view(bsz, 2, n_spatial, n_spatial),
                    "mlo2cc": cv_attn["mlo2cc"].view(bsz, 2, n_spatial, n_spatial),
                }

        # Reassemble (B, 2_sides, 2_views, N_spatial, D)
        fused = torch.stack(
            [cc.view(bsz, 2, n_spatial, self.embed_dim), mlo.view(bsz, 2, n_spatial, self.embed_dim)],
            dim=2,
        )

        # Stage 2: Contralateral Left <-> Right Bilateral Asymmetry
        if self.bilateral_block is not None:
            left = fused[:, 0, :, :, :].reshape(bsz * 2, n_spatial, self.embed_dim)
            right = fused[:, 1, :, :, :].reshape(bsz * 2, n_spatial, self.embed_dim)
            left, right = self.bilateral_block(left, right)
            fused = torch.stack(
                [
                    left.view(bsz, 2, n_spatial, self.embed_dim),
                    right.view(bsz, 2, n_spatial, self.embed_dim),
                ],
                dim=1,
            )

        # Concatenate CC & MLO tokens per breast: (B * 2, 2 * N_spatial, D)
        breast_tokens = fused.reshape(bsz * 2, 2 * n_spatial, self.embed_dim)
        head_out = self.head(breast_tokens, return_attn=return_explain)

        finding_logits = head_out["finding_logits"].view(bsz, 2, -1)  # (B, 2, 5)
        birads_logits = head_out["birads_logits"].view(bsz, 2, -1)  # (B, 2, 5)
        suspicious_logit = head_out["suspicious_logit"].view(bsz, 2)  # (B, 2)
        density_logits = head_out["density_logits"].view(bsz, 2, -1)  # (B, 2, 4)
        breast_embed = head_out["breast_embed"].view(bsz, 2, -1)  # (B, 2, D)

        out = {
            "finding_logits": finding_logits,
            "birads_logits": birads_logits,
            "suspicious_logit": suspicious_logit,
            "density_logits": density_logits,
            "breast_embed": breast_embed,
            "patient_suspicious_logit": suspicious_logit.max(dim=1).values,
        }
        if return_explain:
            if "query_attn" in head_out:
                # (B*2, 7, 2*H'*W') -> (B, 2_sides, 7_queries, 2_views, H', W')
                out["activation_maps"] = head_out["query_attn"].view(
                    bsz, 2, -1, 2, self.grid_h, self.grid_w
                )
            if cross_view_attn is not None:
                out["cross_view_attn"] = cross_view_attn
        return out


def build_model(cfg: dict[str, Any]) -> MultiViewMammoModel:
    backbone = build_backbone(cfg["backbone"])
    mcfg = cfg["model"]
    return MultiViewMammoModel(
        backbone=backbone,
        embed_dim=int(mcfg.get("embed_dim", 384)),
        grid_size=(int(mcfg.get("grid_h", 48)), int(mcfg.get("grid_w", 28))),
        fusion_mode=str(mcfg.get("fusion_mode", "full_geo_bilateral")),
        num_ipsi_layers=int(mcfg.get("num_ipsi_layers", 2)),
        num_heads=int(mcfg.get("num_heads", 8)),
        ap_band_delta=int(mcfg.get("ap_band_delta", 2)),
        bilateral_radius=int(mcfg.get("bilateral_radius", 4)),
        dropout=float(mcfg.get("dropout", 0.1)),
        head_dropout=float(mcfg.get("head_dropout", 0.2)),
    )
