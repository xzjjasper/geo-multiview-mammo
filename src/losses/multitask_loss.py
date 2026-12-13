"""Multi-task losses for imbalanced mammography classification + bilateral asymmetry regularization."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class AsymmetricLossMultiLabel(nn.Module):
    """Asymmetric Loss (Ridnik et al., ICCV 2021) for heavily imbalanced multi-label findings."""

    def __init__(
        self,
        gamma_neg: float = 4.0,
        gamma_pos: float = 0.0,
        clip: float = 0.05,
        eps: float = 1e-6,
        class_weights: list[float] | None = None,
    ) -> None:
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps
        if class_weights is not None:
            self.register_buffer("class_weights", torch.tensor(class_weights, dtype=torch.float32))
        else:
            self.class_weights = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Compute in float32 for numerical stability under bf16/fp16 autocast
        x = logits.float()
        y = targets.float()

        xs_pos = torch.sigmoid(x)
        xs_neg = 1.0 - xs_pos

        if self.clip > 0.0:
            xs_neg = (xs_neg + self.clip).clamp(max=1.0)

        los_pos = y * torch.log(xs_pos.clamp(min=self.eps))
        los_neg = (1.0 - y) * torch.log(xs_neg.clamp(min=self.eps))
        loss = los_pos + los_neg

        if self.gamma_neg > 0.0 or self.gamma_pos > 0.0:
            pt0 = xs_pos * y
            pt1 = xs_neg * (1.0 - y)
            pt = pt0 + pt1
            one_sided_gamma = self.gamma_pos * y + self.gamma_neg * (1.0 - y)
            one_sided_w = torch.pow(1.0 - pt, one_sided_gamma)
            loss = loss * one_sided_w

        loss = -loss
        if self.class_weights is not None:
            loss = loss * self.class_weights.to(loss.device)
        return loss.mean()


class BinaryFocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.75, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        x = logits.float()
        y = targets.float()
        bce = F.binary_cross_entropy_with_logits(x, y, reduction="none")
        pt = torch.exp(-bce)
        alpha_t = self.alpha * y + (1.0 - self.alpha) * (1.0 - y)
        return (alpha_t * ((1.0 - pt) ** self.gamma) * bce).mean()


class MultiTaskMammoLoss(nn.Module):
    """Combines ASL (4+1 findings), BI-RADS CE, Suspicious Focal BCE, Density CE, and Asymmetry Margin."""

    def __init__(
        self,
        w_findings: float = 2.0,
        w_suspicious: float = 1.0,
        w_birads: float = 0.5,
        w_density: float = 0.2,
        w_asym: float = 0.05,
        asl_gamma_neg: float = 3.0,
        asl_clip: float = 0.05,
        asym_margin_pos: float = 1.0,
        asym_margin_neg: float = 0.3,
    ) -> None:
        super().__init__()
        self.w_findings = w_findings
        self.w_suspicious = w_suspicious
        self.w_birads = w_birads
        self.w_density = w_density
        self.w_asym = w_asym
        self.asym_margin_pos = asym_margin_pos
        self.asym_margin_neg = asym_margin_neg

        # Slight upweight for rarest core finding (Architectural_Distortion) and Any_Abnormality
        self.findings_loss = AsymmetricLossMultiLabel(
            gamma_neg=asl_gamma_neg,
            gamma_pos=0.0,
            clip=asl_clip,
            class_weights=[1.5, 1.2, 1.0, 1.2, 1.3],
        )
        self.suspicious_loss = BinaryFocalLoss(alpha=0.80, gamma=2.0)

        # Mild inverse-sqrt class weights for BI-RADS 1..5 (VinDr distribution: 5362, 1871, 372, 305, 90)
        self.register_buffer(
            "birads_weights",
            torch.tensor([0.5, 0.8, 1.6, 1.8, 2.8], dtype=torch.float32),
        )
        # Mild class weights for Density A..D (VinDr distribution: 100, 1908, 15292, 2700)
        self.register_buffer(
            "density_weights",
            torch.tensor([3.0, 1.2, 0.5, 1.0], dtype=torch.float32),
        )

    def _asymmetry_margin_loss(
        self, breast_embed: torch.Tensor, asym_label: torch.Tensor
    ) -> torch.Tensor:
        """STA-Risk inspired hinge loss on L2-normalized L-R breast embedding distance."""
        valid = asym_label >= 0.0
        if not valid.any():
            return breast_embed.new_zeros(())
        z = F.normalize(breast_embed[valid].float(), p=2, dim=-1)  # (Bv, 2, D)
        dist = torch.norm(z[:, 0, :] - z[:, 1, :], p=2, dim=-1)  # in [0, 2]
        y = asym_label[valid].float()
        pos_term = y * F.relu(self.asym_margin_pos - dist)
        neg_term = (1.0 - y) * F.relu(dist - self.asym_margin_neg)
        return (pos_term + neg_term).mean()

    def forward(
        self, outputs: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, float]]:
        l_find = self.findings_loss(outputs["finding_logits"], batch["breast_targets"])
        l_susp = self.suspicious_loss(outputs["suspicious_logit"], batch["breast_suspicious"])

        birads_logits = outputs["birads_logits"].float().reshape(-1, 5)
        birads_targets = batch["breast_birads"].reshape(-1)
        l_birads = F.cross_entropy(
            birads_logits,
            birads_targets,
            weight=self.birads_weights.to(birads_logits.device),
            label_smoothing=0.05,
        )

        dens_logits = outputs["density_logits"].float().reshape(-1, 4)
        dens_targets = batch["breast_density"].reshape(-1)
        l_dens = F.cross_entropy(
            dens_logits,
            dens_targets,
            weight=self.density_weights.to(dens_logits.device),
        )

        if self.w_asym > 0.0:
            l_asym = self._asymmetry_margin_loss(outputs["breast_embed"], batch["asym_label"])
        else:
            l_asym = l_find.new_zeros(())

        total = (
            self.w_findings * l_find
            + self.w_suspicious * l_susp
            + self.w_birads * l_birads
            + self.w_density * l_dens
            + self.w_asym * l_asym
        )

        logs = {
            "loss_total": float(total.detach().item()),
            "loss_findings": float(l_find.detach().item()),
            "loss_suspicious": float(l_susp.detach().item()),
            "loss_birads": float(l_birads.detach().item()),
            "loss_density": float(l_dens.detach().item()),
            "loss_asym": float(l_asym.detach().item()),
        }
        return total, logs
