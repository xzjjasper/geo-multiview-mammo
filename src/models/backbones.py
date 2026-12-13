"""Unified spatial feature backbones: DINOv3-ViT (Frozen/LoRA/LoRSA), DINOv3-ConvNeXt, Mammo-FM."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from src.models.lorsa import inject_lorsa


class BaseSpatialBackbone(nn.Module):
    """All backbones map (N, 3, H, W) -> (N, out_channels, H_f, W_f)."""

    out_channels: int

    def set_trainable(self, enabled: bool) -> None:
        raise NotImplementedError


class DummySpatialBackbone(BaseSpatialBackbone):
    """Lightweight CNN stub for fast offline shape/gradient unit tests."""

    def __init__(self, out_channels: int = 128, stride: int = 16) -> None:
        super().__init__()
        self.out_channels = out_channels
        layers: list[nn.Module] = []
        in_c = 3
        cur_stride = 1
        while cur_stride < stride:
            next_c = min(out_channels, max(32, in_c * 2))
            layers.extend(
                [
                    nn.Conv2d(in_c, next_c, kernel_size=3, stride=2, padding=1),
                    nn.BatchNorm2d(next_c),
                    nn.GELU(),
                ]
            )
            in_c = next_c
            cur_stride *= 2
        if in_c != out_channels:
            layers.append(nn.Conv2d(in_c, out_channels, kernel_size=1))
        self.net = nn.Sequential(*layers)
        self._trainable = True

    def set_trainable(self, enabled: bool) -> None:
        self._trainable = enabled
        for p in self.parameters():
            p.requires_grad = enabled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self._trainable:
            with torch.no_grad():
                return self.net(x)
        return self.net(x)


def _find_transformer_blocks(model: nn.Module) -> nn.ModuleList:
    """Locate the transformer block ModuleList across HF DINOv3 / ViT / timm wrappers."""
    for attr_path in (
        ("model", "layer"),
        ("model", "layers"),
        ("layer",),
        ("layers",),
        ("encoder", "layer"),
        ("encoder", "layers"),
        ("blocks",),
        ("base_model", "model", "layer"),
        ("base_model", "model", "encoder", "layer"),
    ):
        cur: Any = model
        ok = True
        for attr in attr_path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and isinstance(cur, nn.ModuleList) and len(cur) > 0:
            return cur
    # Generic fallback: pick the longest nn.ModuleList in the module tree
    best: nn.ModuleList | None = None
    for _, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and (best is None or len(mod) > len(best)):
            best = mod
    if best is not None and len(best) > 0:
        return best
    raise RuntimeError(f"Could not locate transformer block list inside {type(model).__name__}")


class LoRALinear(nn.Module):
    """Standard LoRA (Hu et al., 2022) wrapper around a frozen nn.Linear."""

    def __init__(
        self,
        base: nn.Linear,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        import math

        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.scaling = alpha / max(1, rank)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        import torch.nn.functional as F

        return self.base(x) + F.linear(F.linear(self.drop(x), self.lora_A), self.lora_B) * self.scaling


def _inject_lora_to_block(
    block: nn.Module,
    rank: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.05,
    target_suffixes: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "query", "key", "value"),
) -> int:
    """Clean self-contained LoRA injection into targeted Linear layers of a single block."""
    replaced = 0
    for name, child in list(block.named_children()):
        if isinstance(child, nn.Linear) and any(name.endswith(s) for s in target_suffixes):
            setattr(block, name, LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout))
            replaced += 1
        else:
            replaced += _inject_lora_to_block(
                child, rank=rank, alpha=alpha, dropout=dropout, target_suffixes=target_suffixes
            )
    return replaced


class DINOv3ViTBackbone(BaseSpatialBackbone):
    """Meta DINOv3 ViT backbone (patch16 + 2D RoPE + 4 registers) with Frozen / LoRA / LoRSA PEFT."""

    def __init__(
        self,
        model_id: str = "facebook/dinov3-vitb16-pretrain-lvd1689m",
        peft_mode: str = "lora",  # "frozen" | "lora" | "lorsa" | "full_last_k"
        peft_last_k_layers: int = 6,
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.05,
        lorsa_sparse_rank: int = 8,
        gradient_checkpointing: bool = True,
        hf_token: str | None = None,
    ) -> None:
        super().__init__()
        from transformers import AutoModel

        token = hf_token or os.environ.get("HF_TOKEN")
        self.model = AutoModel.from_pretrained(model_id, token=token)
        self.config = self.model.config
        self.patch_size = int(getattr(self.config, "patch_size", 16))
        self.num_register_tokens = int(getattr(self.config, "num_register_tokens", 4))
        self.out_channels = int(getattr(self.config, "hidden_size", 768))
        self.peft_mode = peft_mode
        self.peft_last_k_layers = peft_last_k_layers

        # Freeze entire base model first
        for p in self.model.parameters():
            p.requires_grad = False

        blocks = _find_transformer_blocks(self.model)
        self.num_layers = len(blocks)
        start_idx = max(0, self.num_layers - peft_last_k_layers)
        self._peft_params: list[nn.Parameter] = []

        if peft_mode == "lora":
            total_rep = 0
            for idx in range(start_idx, self.num_layers):
                total_rep += _inject_lora_to_block(
                    blocks[idx], rank=lora_rank, alpha=lora_alpha, dropout=lora_dropout
                )
            if total_rep == 0:
                raise RuntimeError("LoRA injection matched 0 linear layers! Check DINOv3 layer names.")
            for name, p in self.model.named_parameters():
                if "lora_" in name:
                    p.requires_grad = True
                    self._peft_params.append(p)
        elif peft_mode == "lorsa":
            total_rep = 0
            for idx in range(start_idx, self.num_layers):
                total_rep += inject_lorsa(
                    blocks[idx],
                    rank=lora_rank,
                    sparse_rank=lorsa_sparse_rank,
                    alpha=lora_alpha,
                    dropout=lora_dropout,
                )
            if total_rep == 0:
                raise RuntimeError("LoRSA injection matched 0 linear layers!")
            for name, p in self.model.named_parameters():
                if any(k in name for k in ("lora_", "sparse_")):
                    p.requires_grad = True
                    self._peft_params.append(p)
        elif peft_mode == "full_last_k":
            for idx in range(start_idx, self.num_layers):
                for p in blocks[idx].parameters():
                    p.requires_grad = True
                    self._peft_params.append(p)
        elif peft_mode == "frozen":
            pass
        else:
            raise ValueError(f"Unsupported peft_mode: {peft_mode}")

        if gradient_checkpointing and peft_mode != "frozen" and hasattr(self.model, "gradient_checkpointing_enable"):
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )

        self._trainable = peft_mode != "frozen"

    def set_trainable(self, enabled: bool) -> None:
        if self.peft_mode == "frozen":
            enabled = False
        self._trainable = enabled
        for p in self._peft_params:
            p.requires_grad = enabled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, 3, H, W)
        bsz, _, h, w = x.shape
        assert h % self.patch_size == 0 and w % self.patch_size == 0, (
            f"Input ({h}, {w}) must be divisible by patch_size={self.patch_size}"
        )
        hp = h // self.patch_size
        wp = w // self.patch_size
        n_patches = hp * wp

        if not self._trainable:
            with torch.no_grad():
                outputs = self.model(pixel_values=x)
        else:
            outputs = self.model(pixel_values=x)

        tokens = outputs.last_hidden_state  # (N, 1 + R + hp*wp, C)
        # Strip [CLS] + register tokens robustly by slicing the trailing spatial patch tokens
        patch_tokens = tokens[:, -n_patches:, :]  # (N, hp*wp, C)
        feat = patch_tokens.transpose(1, 2).contiguous().view(bsz, self.out_channels, hp, wp)
        return feat


class DINOv3ConvNeXtBackbone(BaseSpatialBackbone):
    """Meta DINOv3 ConvNeXt backbone (CNN control variable under identical DINOv3 pretraining)."""

    def __init__(
        self,
        model_id: str = "facebook/dinov3-convnext-base-pretrain-lvd1689m",
        peft_mode: str = "frozen",  # "frozen" | "lora" | "unfreeze_last_stage"
        peft_last_k_layers: int = 12,
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.05,
        hf_token: str | None = None,
    ) -> None:
        super().__init__()
        from transformers import AutoModel

        token = hf_token or os.environ.get("HF_TOKEN")
        self.model = AutoModel.from_pretrained(model_id, token=token)
        self.peft_mode = peft_mode

        # Probe output channel count cleanly
        cfg = self.model.config
        hidden_sizes = getattr(cfg, "hidden_sizes", None)
        self.out_channels = int(hidden_sizes[-1]) if hidden_sizes else 1024

        for p in self.model.parameters():
            p.requires_grad = False

        self._trainable_params: list[nn.Parameter] = []
        if peft_mode == "lora":
            # Collect ConvNeXt blocks in stage order (stages 0..3 -> 3+3+27+3 = 36 blocks)
            all_blocks: list[nn.Module] = []
            stages = getattr(getattr(self.model, "model", self.model), "stages", None)
            if stages is None:
                raise RuntimeError("Could not locate ConvNeXt stages inside DINOv3ConvNextModel")
            for st in stages:
                layers = getattr(st, "layers", None)
                if layers is not None:
                    all_blocks.extend(list(layers))
            if not all_blocks:
                raise RuntimeError("No ConvNeXt blocks found inside DINOv3ConvNextModel stages")

            start_idx = max(0, len(all_blocks) - peft_last_k_layers)
            total_rep = 0
            for idx in range(start_idx, len(all_blocks)):
                total_rep += _inject_lora_to_block(
                    all_blocks[idx],
                    rank=lora_rank,
                    alpha=lora_alpha,
                    dropout=lora_dropout,
                    target_suffixes=("pointwise_conv1", "pointwise_conv2", "pwconv1", "pwconv2"),
                )
            if total_rep == 0:
                raise RuntimeError("ConvNeXt LoRA injection matched 0 Linear layers!")
            for name, p in self.model.named_parameters():
                if "lora_" in name or name.startswith("layer_norm."):
                    p.requires_grad = True
                    self._trainable_params.append(p)
        elif peft_mode == "unfreeze_last_stage":
            # Unfreeze the last ConvNeXt stage (stages.3) + final layer_norm
            for name, p in self.model.named_parameters():
                if "stages.3" in name or name.startswith("layer_norm."):
                    p.requires_grad = True
                    self._trainable_params.append(p)
            if not self._trainable_params:
                raise RuntimeError("unfreeze_last_stage matched 0 parameters in DINOv3ConvNextModel!")
        elif peft_mode == "frozen":
            pass
        else:
            raise ValueError(f"Unsupported DINOv3ConvNeXt peft_mode: {peft_mode}")

        self._trainable = peft_mode != "frozen"

    def set_trainable(self, enabled: bool) -> None:
        if self.peft_mode == "frozen":
            enabled = False
        self._trainable = enabled
        for p in self._trainable_params:
            p.requires_grad = enabled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self._trainable:
            with torch.no_grad():
                outputs = self.model(pixel_values=x)
        else:
            outputs = self.model(pixel_values=x)
        # HF DINOv3ConvNextModel returns (N, 1 + (H//32)*(W//32), C) or (N, C, H//32, W//32)
        feat = outputs.last_hidden_state
        if feat.ndim == 3:
            bsz, _, h, w = x.shape
            hp, wp = h // 32, w // 32
            n_spatial = hp * wp
            assert feat.shape[1] >= n_spatial, (
                f"Expected at least {n_spatial} spatial tokens for ({h},{w}), got {feat.shape}"
            )
            feat = feat[:, -n_spatial:, :].transpose(1, 2).contiguous().view(bsz, self.out_channels, hp, wp)
        return feat


class MammoFMBackbone(BaseSpatialBackbone):
    """Domain-specific mammography CNN foundation model (batmanLab/Mammo-FM, EfficientNet-B5).

    Uses `efficientnet_pytorch` matching the exact key layout of `Mammo-FM_BatmanlabTrained_CLIP.tar`
    (`image_encoder._conv_stem`, `image_encoder._blocks.0..38`, `image_encoder._conv_head`, `_bn1`).
    """

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        timm_name: str = "efficientnet-b5",
        peft_mode: str = "frozen",  # "frozen" | "unfreeze_last_2_stages"
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        from efficientnet_pytorch import EfficientNet

        self.peft_mode = peft_mode
        if checkpoint_path is not None:
            self.encoder = EfficientNet.from_name("efficientnet-b5")
        else:
            self.encoder = EfficientNet.from_pretrained("efficientnet-b5")
        self.out_channels = 2048

        if checkpoint_path is not None:
            self._load_mammo_fm_weights(Path(checkpoint_path))

        for p in self.encoder.parameters():
            p.requires_grad = False

        self._trainable_params: list[nn.Parameter] = []
        if peft_mode == "unfreeze_last_2_stages":
            # EfficientNet-B5 has 39 MBConv blocks (0..38): unfreeze final stages (_blocks.30..38 + head)
            for name, p in self.encoder.named_parameters():
                if name.startswith(("_conv_head", "_bn1")):
                    p.requires_grad = True
                    self._trainable_params.append(p)
                elif name.startswith("_blocks."):
                    blk_idx = int(name.split(".")[1])
                    if blk_idx >= 30:
                        p.requires_grad = True
                        self._trainable_params.append(p)
        elif peft_mode == "frozen":
            pass
        else:
            raise ValueError(f"Unsupported MammoFM peft_mode: {peft_mode}")

        self._trainable = peft_mode != "frozen"

    def _load_mammo_fm_weights(self, ckpt_path: Path) -> None:
        """Load image encoder weights cleanly from a Mammo-FM / Mammo-CLIP checkpoint."""
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict):
            sd = ckpt.get(
                "model_state_dict",
                ckpt.get("model", ckpt.get("state_dict", ckpt)),
            )
        else:
            sd = ckpt

        cleaned: dict[str, torch.Tensor] = {}
        prefixes = (
            "module.image_encoder._net.",
            "module.image_encoder.model.",
            "image_encoder._net.",
            "image_encoder.model.",
            "module.image_encoder.",
            "image_encoder.",
            "visual.",
            "encoder.",
            "module.",
        )
        for k, v in sd.items():
            nk = k
            for pref in prefixes:
                if nk.startswith(pref):
                    nk = nk[len(pref) :]
                    break
            cleaned[nk] = v

        enc_sd = self.encoder.state_dict()
        matched = {
            k: v for k, v in cleaned.items() if k in enc_sd and tuple(v.shape) == tuple(enc_sd[k].shape)
        }
        missing, unexpected = self.encoder.load_state_dict(matched, strict=False)
        # Ignore classifier _fc.* keys since we only use extract_features()
        non_fc_total = sum(1 for k in enc_sd if not k.startswith("_fc."))
        non_fc_matched = sum(1 for k in matched if not k.startswith("_fc."))
        ratio = non_fc_matched / max(1, non_fc_total)
        print(
            f"[MammoFM] Loaded {non_fc_matched}/{non_fc_total} ({100*ratio:.1f}%) backbone tensors "
            f"from {ckpt_path.name} (missing={len(missing)}, unexpected={len(unexpected)})",
            flush=True,
        )
        if ratio < 0.90:
            raise RuntimeError(
                f"Mammo-FM weight key mismatch! Only matched {100*ratio:.1f}%. "
                f"Sample ckpt keys: {list(sd.keys())[:10]}"
            )

    def set_trainable(self, enabled: bool) -> None:
        if self.peft_mode == "frozen":
            enabled = False
        self._trainable = enabled
        for p in self._trainable_params:
            p.requires_grad = enabled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self._trainable:
            with torch.no_grad():
                return self.encoder.extract_features(x)
        return self.encoder.extract_features(x)


def build_backbone(cfg: dict[str, Any]) -> BaseSpatialBackbone:
    btype = cfg["type"]
    if btype == "dinov3_vit":
        return DINOv3ViTBackbone(
            model_id=cfg.get("model_id", "facebook/dinov3-vitb16-pretrain-lvd1689m"),
            peft_mode=cfg.get("peft_mode", "lora"),
            peft_last_k_layers=int(cfg.get("peft_last_k_layers", 6)),
            lora_rank=int(cfg.get("lora_rank", 16)),
            lora_alpha=float(cfg.get("lora_alpha", 32.0)),
            lora_dropout=float(cfg.get("lora_dropout", 0.05)),
            lorsa_sparse_rank=int(cfg.get("lorsa_sparse_rank", 8)),
            gradient_checkpointing=bool(cfg.get("gradient_checkpointing", True)),
        )
    if btype == "dinov3_convnext":
        return DINOv3ConvNeXtBackbone(
            model_id=cfg.get("model_id", "facebook/dinov3-convnext-base-pretrain-lvd1689m"),
            peft_mode=cfg.get("peft_mode", "frozen"),
            peft_last_k_layers=int(cfg.get("peft_last_k_layers", 12)),
            lora_rank=int(cfg.get("lora_rank", 16)),
            lora_alpha=float(cfg.get("lora_alpha", 32.0)),
            lora_dropout=float(cfg.get("lora_dropout", 0.05)),
        )
    if btype == "mammo_fm":
        return MammoFMBackbone(
            checkpoint_path=cfg.get("checkpoint_path"),
            timm_name=cfg.get("timm_name", "tf_efficientnet_b5.ns_jft_in1k"),
            peft_mode=cfg.get("peft_mode", "frozen"),
            gradient_checkpointing=bool(cfg.get("gradient_checkpointing", True)),
        )
    if btype == "dummy":
        return DummySpatialBackbone(
            out_channels=int(cfg.get("out_channels", 128)),
            stride=int(cfg.get("stride", 16)),
        )
    raise ValueError(f"Unknown backbone type: {btype}")
