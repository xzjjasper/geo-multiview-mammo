"""Fast unit tests for all fusion modes, LoRSA, losses, metrics, and localization scores."""

from __future__ import annotations

import numpy as np
import torch

from src.evaluation.explainability import evaluate_batch_localization
from src.evaluation.metrics import compute_all_metrics
from src.losses.multitask_loss import MultiTaskMammoLoss
from src.models.full_model import build_model
from src.models.lorsa import LoRSALinear


def _dummy_batch(bsz: int = 2, h: int = 256, w: int = 160) -> dict[str, torch.Tensor]:
    return {
        "images": torch.randn(bsz, 4, 3, h, w),
        "breast_targets": torch.randint(0, 2, (bsz, 2, 5)).float(),
        "breast_birads": torch.randint(0, 5, (bsz, 2)),
        "breast_suspicious": torch.randint(0, 2, (bsz, 2)).float(),
        "breast_density": torch.randint(0, 4, (bsz, 2)),
        "patient_suspicious": torch.randint(0, 2, (bsz,)).float(),
        "asym_label": torch.tensor([1.0, 0.0][:bsz]),
    }


def test_all_fusion_modes_and_grad_flow() -> None:
    criterion = MultiTaskMammoLoss()
    for mode in ("single_view", "unconstrained_cross_attn", "ap_slice_only", "full_geo_bilateral"):
        cfg = {
            "backbone": {"type": "dummy", "out_channels": 64, "stride": 16},
            "model": {
                "embed_dim": 64,
                "grid_h": 16,
                "grid_w": 10,
                "fusion_mode": mode,
                "num_ipsi_layers": 2,
                "num_heads": 4,
                "ap_band_delta": 1,
                "bilateral_radius": 2,
            },
        }
        model = build_model(cfg)
        batch = _dummy_batch(bsz=2, h=256, w=160)

        # Stage 1 (backbone frozen)
        model.set_stage(1)
        out = model(batch["images"], return_explain=True)
        assert out["finding_logits"].shape == (2, 2, 5)
        assert out["birads_logits"].shape == (2, 2, 5)
        assert out["suspicious_logit"].shape == (2, 2)
        assert out["density_logits"].shape == (2, 2, 4)
        assert out["activation_maps"].shape == (2, 2, 7, 2, 16, 10)

        loss, logs = criterion(out, batch)
        assert torch.isfinite(loss), f"Non-finite loss in {mode}: {logs}"
        loss.backward()
        # Verify backbone has no grad in stage 1
        assert all(p.grad is None for p in model.backbone.parameters())

        # Stage 2 (backbone trainable)
        model.zero_grad()
        model.set_stage(2)
        out2 = model(batch["images"], return_explain=False)
        loss2, _ = criterion(out2, batch)
        loss2.backward()
        assert any(p.grad is not None for p in model.backbone.parameters())
        print(f"[PASS] mode={mode} | loss={logs['loss_total']:.4f}")


def test_highres_spatial_attention_pool_downsample() -> None:
    """Verify 95x57 (1520x912 / 16) downsamples cleanly to 48x28 via SpatialAttentionPool2d."""
    cfg = {
        "backbone": {"type": "dummy", "out_channels": 64, "stride": 16},
        "model": {
            "embed_dim": 64,
            "grid_h": 12,
            "grid_w": 7,
            "fusion_mode": "full_geo_bilateral",
            "num_ipsi_layers": 1,
            "num_heads": 4,
            "ap_band_delta": 1,
            "bilateral_radius": 2,
        },
    }
    model = build_model(cfg)
    # Input gives 24x14 feature map -> pooled to 12x7
    batch = _dummy_batch(bsz=1, h=384, w=224)
    out = model(batch["images"], return_explain=True)
    assert out["activation_maps"].shape == (1, 2, 7, 2, 12, 7)
    assert "cross_view_attn" in out
    assert out["cross_view_attn"]["cc2mlo"].shape == (1, 2, 84, 84)
    print("[PASS] high-res SpatialAttentionPool2d downsample + cross_view_attn")


def test_lorsa_module() -> None:
    lin = torch.nn.Linear(64, 64)
    lorsa = LoRSALinear(lin, rank=8, sparse_rank=4, alpha=16.0)
    x = torch.randn(2, 10, 64)
    y = lorsa(x)
    assert y.shape == (2, 10, 64)
    y.sum().backward()
    assert lorsa.lora_A.grad is not None
    assert lorsa.sparse_A.grad is not None
    assert lorsa.sparse_gate_logits.grad is not None
    assert all(p.grad is None for p in lorsa.base.parameters())
    print("[PASS] LoRSALinear forward & STE backward")


def test_metrics_and_explainability() -> None:
    rng = np.random.default_rng(0)
    n = 40
    m = compute_all_metrics(
        finding_probs=rng.random((n, 2, 5)),
        finding_targets=rng.integers(0, 2, (n, 2, 5)),
        birads_probs=rng.dirichlet(np.ones(5), size=(n, 2)),
        birads_targets=rng.integers(0, 5, (n, 2)),
        suspicious_probs=rng.random((n, 2)),
        suspicious_targets=rng.integers(0, 2, (n, 2)),
        density_probs=rng.dirichlet(np.ones(4), size=(n, 2)),
        density_targets=rng.integers(0, 4, (n, 2)),
    )
    assert "primary_score" in m and np.isfinite(m["primary_score"])

    # Synthetic activation map with clear peak inside GT box -> PG should be 1.0
    amaps = np.zeros((1, 2, 7, 2, 16, 10), dtype=np.float32)
    amaps[0, 0, 4, 0, 8, 5] = 10.0  # L-CC peak at center
    amaps[0, 0, 2, 0, 8, 5] = 10.0  # Mass query peak at center
    bboxes = [
        [
            [{"xmin": 0.3, "ymin": 0.3, "xmax": 0.7, "ymax": 0.7, "core_classes": ["Mass"]}],
            [{"xmin": 0.3, "ymin": 0.3, "xmax": 0.7, "ymax": 0.7, "core_classes": ["Mass"]}],
            [],
            [],
        ]
    ]
    cv_attn = {"cc2mlo": np.zeros((1, 2, 160, 160), dtype=np.float32)}
    cv_attn["cc2mlo"][0, 0, 8 * 10 + 5, 8 * 10 + 5] = 1.0
    loc = evaluate_batch_localization(amaps, bboxes, cross_view_attn=cv_attn)
    assert loc["pg_any"][0] == 1.0
    assert loc["pg_class_matched"][0] == 1.0
    assert loc["cross_view_pg"][0] == 1.0
    print("[PASS] metrics & localization Pointing Game / EBPG / Cross-View")


if __name__ == "__main__":
    test_all_fusion_modes_and_grad_flow()
    test_highres_spatial_attention_pool_downsample()
    test_lorsa_module()
    test_metrics_and_explainability()
    print("ALL TESTS PASSED!")
