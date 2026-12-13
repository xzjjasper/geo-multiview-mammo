"""Spatial Adapter, Geometry-Guided Soft AP-Slice Cross-Attention, and Bilateral Asymmetry Fusion."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _build_2d_sincos_pos_embed(h: int, w: int, dim: int) -> torch.Tensor:
    """Return fixed 2D sinusoidal positional embedding of shape (1, h * w, dim)."""
    assert dim % 4 == 0, f"embed_dim ({dim}) must be divisible by 4"
    half = dim // 2
    quarter = dim // 4
    omega = torch.arange(quarter, dtype=torch.float32) / quarter
    omega = 1.0 / (10000.0 ** omega)

    grid_y = torch.linspace(-1.0, 1.0, h)
    grid_x = torch.linspace(-1.0, 1.0, w)
    yy, xx = torch.meshgrid(grid_y, grid_x, indexing="ij")

    out_y = yy.reshape(-1, 1) * omega.unsqueeze(0)
    out_x = xx.reshape(-1, 1) * omega.unsqueeze(0)
    emb_y = torch.cat([torch.sin(out_y), torch.cos(out_y)], dim=-1)  # (HW, dim/2)
    emb_x = torch.cat([torch.sin(out_x), torch.cos(out_x)], dim=-1)  # (HW, dim/2)
    return torch.cat([emb_y, emb_x], dim=-1).unsqueeze(0)  # (1, HW, dim)


class SpatialAttentionPool2d(nn.Module):
    """Learnable attention-weighted spatial pooling to preserve sharp focal lesions (e.g. calcifications)."""

    def __init__(self, channels: int, target_size: tuple[int, int]) -> None:
        super().__init__()
        self.target_h, self.target_w = target_size
        self.score_conv = nn.Sequential(
            nn.Conv2d(channels, max(32, channels // 4), kernel_size=1),
            nn.GELU(),
            nn.Conv2d(max(32, channels // 4), 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, C, H, W)
        _, _, h, w = x.shape
        if (h, w) == (self.target_h, self.target_w):
            return x
        if h >= self.target_h and w >= self.target_w:
            # Attention-weighted adaptive pooling: highlights salient sub-patches inside each super-patch
            logits = self.score_conv(x)  # (N, 1, H, W)
            # Stabilize exponent via local max subtraction
            weights = torch.exp((logits - logits.amax(dim=(-2, -1), keepdim=True)).clamp(-10.0, 0.0))
            num = F.adaptive_avg_pool2d(x * weights, (self.target_h, self.target_w))
            den = F.adaptive_avg_pool2d(weights, (self.target_h, self.target_w)).clamp_min(1e-6)
            return num / den
        # Fallback if backbone feature map is slightly smaller on one axis (e.g. EffNet 47x28 -> 48x28)
        return F.interpolate(
            x, size=(self.target_h, self.target_w), mode="bilinear", align_corners=False
        )


class SpatialAdapter(nn.Module):
    """Projects arbitrary backbone spatial maps to unified (B, 4, H'*W', D) tokens with view/side/2D pos."""

    def __init__(
        self,
        in_channels: int,
        embed_dim: int = 384,
        grid_size: tuple[int, int] = (48, 28),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.grid_h, self.grid_w = grid_size
        self.embed_dim = embed_dim

        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, embed_dim, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups=16, num_channels=embed_dim),
            nn.GELU(),
        )
        self.pool = SpatialAttentionPool2d(embed_dim, grid_size)
        self.out_norm = nn.LayerNorm(embed_dim)
        self.drop = nn.Dropout(dropout)

        # Learnable view (0=CC, 1=MLO) and side (0=L, 1=R) embeddings (STA-Risk)
        self.view_embed = nn.Parameter(torch.randn(2, 1, embed_dim) * 0.02)
        self.side_embed = nn.Parameter(torch.randn(2, 1, embed_dim) * 0.02)
        self.pos_learn = nn.Parameter(torch.randn(1, self.grid_h * self.grid_w, embed_dim) * 0.02)
        self.register_buffer(
            "pos_sincos",
            _build_2d_sincos_pos_embed(self.grid_h, self.grid_w, embed_dim),
            persistent=False,
        )

    def forward(self, feat_4views: torch.Tensor) -> torch.Tensor:
        """
        Args:
            feat_4views: (B * 4, C_in, H_f, W_f) ordered as [L_CC, L_MLO, R_CC, R_MLO] per exam.
        Returns:
            tokens: (B, 2, 2, H'*W', D) indexed as [batch, side(L/R), view(CC/MLO), spatial, dim].
        """
        n_total = feat_4views.shape[0]
        assert n_total % 4 == 0
        bsz = n_total // 4

        x = self.proj(feat_4views)  # (B*4, D, H_f, W_f)
        x = self.pool(x)  # (B*4, D, H', W')
        x = x.flatten(2).transpose(1, 2)  # (B*4, H'*W', D)
        x = x.view(bsz, 2, 2, self.grid_h * self.grid_w, self.embed_dim)

        # Add 2D pos + side + view embeddings
        pos = (self.pos_sincos + self.pos_learn).view(1, 1, 1, -1, self.embed_dim)
        side = self.side_embed.view(1, 2, 1, 1, self.embed_dim)
        view = self.view_embed.view(1, 1, 2, 1, self.embed_dim)
        x = self.out_norm(x + pos + side + view)
        return self.drop(x)


class MultiHeadCrossAttention(nn.Module):
    """Explicit multi-head cross-attention supporting additive/boolean masks and optional weight export."""

    def __init__(self, dim: int, num_heads: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.attn_drop = dropout
        self.proj_drop = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        need_weights: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # query: (B, Nq, D), key/value: (B, Nk, D)
        bsz, nq, _ = query.shape
        nk = key.shape[1]

        q = self.q_proj(query).view(bsz, nq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(bsz, nk, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(bsz, nk, self.num_heads, self.head_dim).transpose(1, 2)

        if not need_weights:
            # Fast Flash / Memory-Efficient SDPA path
            sdpa_mask = attn_mask
            if sdpa_mask is not None and sdpa_mask.ndim == 2:
                sdpa_mask = sdpa_mask.unsqueeze(0).unsqueeze(0)  # (1, 1, Nq, Nk)
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=sdpa_mask,
                dropout_p=self.attn_drop if self.training else 0.0,
            )
            attn_weights = None
        else:
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, H, Nq, Nk)
            if attn_mask is not None:
                if attn_mask.dtype == torch.bool:
                    scores = scores.masked_fill(~attn_mask, float("-inf"))
                else:
                    scores = scores + attn_mask
            attn_weights = F.softmax(scores, dim=-1)
            attn_weights_drop = F.dropout(attn_weights, p=self.attn_drop, training=self.training)
            out = torch.matmul(attn_weights_drop, v)
            # Average across heads for interpretability export: (B, Nq, Nk)
            attn_weights = attn_weights.mean(dim=1)

        out = out.transpose(1, 2).contiguous().view(bsz, nq, self.dim)
        out = self.proj_drop(self.out_proj(out))
        return out, attn_weights


def build_ap_slice_mask(grid_h: int, grid_w: int, band_delta: int) -> torch.Tensor:
    """Build boolean mask (N, N) allowing query (i, j) to attend only to MLO/CC cols |c - j| <= delta.

    Because chest wall is canonicalized to the LEFT, the column index j is the
    Anterior-Posterior (AP, chest-wall-to-nipple) depth coordinate.
    If band_delta < 0, returns an all-True mask (unconstrained full-patch baseline E2-C).
    """
    n = grid_h * grid_w
    if band_delta < 0:
        return torch.ones((n, n), dtype=torch.bool)
    cols = torch.arange(grid_w).repeat(grid_h)  # length H*W: col index for each token
    diff = (cols.unsqueeze(1) - cols.unsqueeze(0)).abs()  # (N, N)
    return diff <= band_delta


class SoftAPSliceCrossAttentionBlock(nn.Module):
    """Stage 1: Bidirectional Ipsilateral CC <-> MLO Soft AP-Slice Cross-Attention block."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        grid_size: tuple[int, int] = (48, 28),
        band_delta: int = 2,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.grid_h, self.grid_w = grid_size
        self.band_delta = band_delta

        self.norm_cc_q = nn.LayerNorm(dim)
        self.norm_mlo_kv = nn.LayerNorm(dim)
        self.attn_cc2mlo = MultiHeadCrossAttention(dim, num_heads=num_heads, dropout=dropout)

        self.norm_mlo_q = nn.LayerNorm(dim)
        self.norm_cc_kv = nn.LayerNorm(dim)
        self.attn_mlo2cc = MultiHeadCrossAttention(dim, num_heads=num_heads, dropout=dropout)

        hidden = int(dim * mlp_ratio)
        self.ffn_cc = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )
        self.ffn_mlo = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

        # Boolean mask where True = allowed to attend (PyTorch SDPA bool mask convention)
        self.register_buffer(
            "ap_mask",
            build_ap_slice_mask(self.grid_h, self.grid_w, band_delta),
            persistent=False,
        )

    def forward(
        self,
        cc: torch.Tensor,
        mlo: torch.Tensor,
        return_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor] | None]:
        # cc, mlo: (B*2, N, D)
        mask = None if self.band_delta < 0 else self.ap_mask

        cc_delta, w_cc2mlo = self.attn_cc2mlo(
            self.norm_cc_q(cc),
            self.norm_mlo_kv(mlo),
            self.norm_mlo_kv(mlo),
            attn_mask=mask,
            need_weights=return_attn,
        )
        mlo_delta, w_mlo2cc = self.attn_mlo2cc(
            self.norm_mlo_q(mlo),
            self.norm_cc_kv(cc),
            self.norm_cc_kv(cc),
            attn_mask=mask,
            need_weights=return_attn,
        )

        cc_out = cc + cc_delta
        cc_out = cc_out + self.ffn_cc(cc_out)

        mlo_out = mlo + mlo_delta
        mlo_out = mlo_out + self.ffn_mlo(mlo_out)

        attn_dict = None
        if return_attn:
            assert w_cc2mlo is not None and w_mlo2cc is not None
            attn_dict = {"cc2mlo": w_cc2mlo, "mlo2cc": w_mlo2cc}
        return cc_out, mlo_out, attn_dict


class BilateralAsymmetryBlock(nn.Module):
    """Stage 2: Contralateral Left <-> Right same-view spatial asymmetry comparison."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        grid_size: tuple[int, int] = (48, 28),
        local_radius: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.grid_h, self.grid_w = grid_size
        self.local_radius = local_radius

        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.cross_attn = MultiHeadCrossAttention(dim, num_heads=num_heads, dropout=dropout)

        # Gated asymmetry residual: combines self feature & signed difference from contralateral match
        self.asym_gate = nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Linear(dim * 2, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )
        self.gamma = nn.Parameter(torch.full((dim,), 0.1))

        # Local spatial neighborhood mask so bilateral comparison attends to anatomically corresponding regions
        self.register_buffer(
            "bilateral_mask",
            self._build_local_window_mask(self.grid_h, self.grid_w, local_radius),
            persistent=False,
        )

    @staticmethod
    def _build_local_window_mask(grid_h: int, grid_w: int, radius: int) -> torch.Tensor:
        n = grid_h * grid_w
        if radius < 0:
            return torch.ones((n, n), dtype=torch.bool)
        ys = torch.arange(grid_h).repeat_interleave(grid_w)
        xs = torch.arange(grid_w).repeat(grid_h)
        dy = (ys.unsqueeze(1) - ys.unsqueeze(0)).abs()
        dx = (xs.unsqueeze(1) - xs.unsqueeze(0)).abs()
        return (dy <= radius) & (dx <= radius)

    def forward(self, left: torch.Tensor, right: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            left, right: (B * 2, N, D) where the 2 views are [CC, MLO].
        """
        mask = None if self.local_radius < 0 else self.bilateral_mask

        l_match, _ = self.cross_attn(
            self.norm_q(left),
            self.norm_kv(right),
            self.norm_kv(right),
            attn_mask=mask,
            need_weights=False,
        )
        r_match, _ = self.cross_attn(
            self.norm_q(right),
            self.norm_kv(left),
            self.norm_kv(left),
            attn_mask=mask,
            need_weights=False,
        )

        l_diff = left - l_match
        r_diff = right - r_match

        l_out = left + self.gamma * self.asym_gate(torch.cat([left, l_diff], dim=-1))
        r_out = right + self.gamma * self.asym_gate(torch.cat([right, r_diff], dim=-1))
        return l_out, r_out
