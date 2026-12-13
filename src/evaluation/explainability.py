"""Explainability metrics (Pointing Game, EBPG, Weak IoU, Cross-View Consistency) & overlay rendering."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data.manifest import CORE_TARGETS

TARGET_TO_QUERY_IDX = {name: i for i, name in enumerate(CORE_TARGETS)}


def _normalize_map(amap: np.ndarray) -> np.ndarray:
    m = amap.astype(np.float32)
    m = m - m.min()
    mx = m.max()
    return m / mx if mx > 1e-8 else np.zeros_like(m)


def _upsample_map(amap: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    pil = Image.fromarray(amap.astype(np.float32), mode="F")
    up = pil.resize((out_w, out_h), resample=Image.Resampling.BILINEAR)
    return np.asarray(up, dtype=np.float32)


def compute_localization_for_view(
    amap_grid: np.ndarray,  # (H', W')
    bboxes: list[dict[str, Any]],  # normalized [0, 1] coords in canonical view
    eval_h: int = 192,
    eval_w: int = 112,
) -> dict[str, float] | None:
    """Compute Pointing Game, Energy-Based Pointing Game (EBPG), and IoU@0.1/0.25 for one view."""
    if not bboxes:
        return None
    amap = _normalize_map(_upsample_map(amap_grid, eval_h, eval_w))

    gt_mask = np.zeros((eval_h, eval_w), dtype=bool)
    for b in bboxes:
        x1 = int(np.floor(b["xmin"] * eval_w))
        y1 = int(np.floor(b["ymin"] * eval_h))
        x2 = int(np.ceil(b["xmax"] * eval_w))
        y2 = int(np.ceil(b["ymax"] * eval_h))
        x1, x2 = max(0, x1), min(eval_w, max(x1 + 1, x2))
        y1, y2 = max(0, y1), min(eval_h, max(y1 + 1, y2))
        gt_mask[y1:y2, x1:x2] = True

    if not gt_mask.any():
        return None

    # 1. Pointing Game: is argmax peak inside GT box?
    peak_y, peak_x = np.unravel_index(np.argmax(amap), amap.shape)
    pg_hit = 1.0 if gt_mask[peak_y, peak_x] else 0.0

    # 2. Energy-Based Pointing Game (EBPG): fraction of activation mass inside GT box
    total_energy = float(amap.sum())
    ebpg = float(amap[gt_mask].sum() / total_energy) if total_energy > 1e-8 else 0.0

    # 3. Weakly-supervised IoU at top-15% activation mask
    thresh = np.quantile(amap, 0.85)
    pred_mask = amap >= max(thresh, 0.3)
    inter = float(np.logical_and(pred_mask, gt_mask).sum())
    union = float(np.logical_or(pred_mask, gt_mask).sum())
    iou = inter / union if union > 0 else 0.0

    return {
        "pg_hit": pg_hit,
        "ebpg": ebpg,
        "iou": iou,
        "iou_at_10": 1.0 if iou >= 0.10 else 0.0,
        "iou_at_25": 1.0 if iou >= 0.25 else 0.0,
    }


def evaluate_batch_localization(
    activation_maps: np.ndarray,  # (B, 2_sides, 7_queries, 2_views, H', W')
    batch_bboxes: list[list[list[dict[str, Any]]]],  # B x 4 views ([L_CC, L_MLO, R_CC, R_MLO])
    cross_view_attn: dict[str, np.ndarray] | None = None,  # cc2mlo/mlo2cc: (B, 2, N, N)
) -> dict[str, list[float]]:
    """Accumulate quantitative localization scores across a batch."""
    accum: dict[str, list[float]] = {
        "pg_any": [],
        "ebpg_any": [],
        "iou10_any": [],
        "iou25_any": [],
        "pg_class_matched": [],
        "ebpg_class_matched": [],
        "cross_view_pg": [],
    }
    bsz, _, _, _, gh, gw = activation_maps.shape

    for b in range(bsz):
        views_boxes = batch_bboxes[b]  # [L_CC, L_MLO, R_CC, R_MLO]
        for v_idx in range(4):
            side_idx = v_idx // 2
            view_in_side = v_idx % 2  # 0=CC, 1=MLO
            vboxes = views_boxes[v_idx]
            if not vboxes:
                continue

            # Any_Abnormality query (index 4)
            amap_any = activation_maps[b, side_idx, 4, view_in_side]
            res_any = compute_localization_for_view(amap_any, vboxes)
            if res_any is not None:
                accum["pg_any"].append(res_any["pg_hit"])
                accum["ebpg_any"].append(res_any["ebpg"])
                accum["iou10_any"].append(res_any["iou_at_10"])
                accum["iou25_any"].append(res_any["iou_at_25"])

            # Per-class matched localization
            for cname in CORE_TARGETS[:4]:
                c_boxes = [bx for bx in vboxes if cname in bx.get("core_classes", [])]
                if not c_boxes:
                    continue
                q_idx = TARGET_TO_QUERY_IDX[cname]
                res_c = compute_localization_for_view(
                    activation_maps[b, side_idx, q_idx, view_in_side], c_boxes
                )
                if res_c is not None:
                    accum["pg_class_matched"].append(res_c["pg_hit"])
                    accum["ebpg_class_matched"].append(res_c["ebpg"])

        # Cross-View Consistency: when BOTH CC and MLO of a breast have GT bboxes
        if cross_view_attn is not None:
            cc2mlo = cross_view_attn["cc2mlo"]  # (B, 2, N, N)
            for side_idx in range(2):
                cc_boxes = views_boxes[side_idx * 2]
                mlo_boxes = views_boxes[side_idx * 2 + 1]
                if not cc_boxes or not mlo_boxes:
                    continue
                # Query from center of first CC lesion box -> check if top MLO attention hits MLO GT box
                bx = cc_boxes[0]
                cy = int(np.clip(((bx["ymin"] + bx["ymax"]) * 0.5) * gh, 0, gh - 1))
                cx = int(np.clip(((bx["xmin"] + bx["xmax"]) * 0.5) * gw, 0, gw - 1))
                q_tok = cy * gw + cx
                mlo_attn_map = cc2mlo[b, side_idx, q_tok].reshape(gh, gw)
                res_cv = compute_localization_for_view(mlo_attn_map, mlo_boxes)
                if res_cv is not None:
                    accum["cross_view_pg"].append(res_cv["pg_hit"])

    return accum


def render_exam_heatmap_panel(
    image_dir: Path,
    image_ids: list[str],  # [L_CC, L_MLO, R_CC, R_MLO]
    flipped: list[bool],
    bboxes_canonical: list[list[dict[str, Any]]],
    activation_maps: np.ndarray,  # (2_sides, 7_queries, 2_views, H', W')
    finding_probs: np.ndarray,  # (2_sides, 5)
    patient_id: str,
    out_path: Path,
    query_idx: int = 4,  # 4 = Any_Abnormality (or specific class 0..3)
    query_name: str = "Any_Abnormality",
) -> None:
    """Render a 4-view original-coordinate mammogram panel overlaid with activation maps & GT boxes."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 4, figsize=(16, 6.5), dpi=140)
    view_titles = ["L-CC", "L-MLO", "R-CC", "R-MLO"]

    for v_idx in range(4):
        side_idx = v_idx // 2
        view_in_side = v_idx % 2
        ax = axes[v_idx]

        img_path = image_dir / image_ids[v_idx]
        with Image.open(img_path) as im:
            orig_gray = np.asarray(im.convert("L"), dtype=np.float32)
        orig_h, orig_w = orig_gray.shape

        # Upsample activation map and un-flip back to ORIGINAL native image coordinates!
        amap = _normalize_map(_upsample_map(activation_maps[side_idx, query_idx, view_in_side], orig_h, orig_w))
        if flipped[v_idx]:
            amap = np.ascontiguousarray(amap[:, ::-1])

        ax.imshow(orig_gray, cmap="gray")
        ax.imshow(amap, cmap="jet", alpha=0.38, vmin=0.0, vmax=1.0)

        # Draw GT bboxes mapped back to original coordinates
        for bx in bboxes_canonical[v_idx]:
            x1, x2 = bx["xmin"], bx["xmax"]
            if flipped[v_idx]:
                x1, x2 = 1.0 - x2, 1.0 - x1
            rx1, rx2 = x1 * orig_w, x2 * orig_w
            ry1, ry2 = bx["ymin"] * orig_h, bx["ymax"] * orig_h
            rect = plt.Rectangle(
                (rx1, ry1), rx2 - rx1, ry2 - ry1,
                fill=False, edgecolor="lime", linewidth=2.0
            )
            ax.add_patch(rect)

        prob = finding_probs[side_idx, min(query_idx, 4)]
        ax.set_title(f"{view_titles[v_idx]} | p={prob:.2f}", fontsize=10)
        ax.axis("off")

    fig.suptitle(f"Patient {patient_id[:10]} — Activation Map: {query_name} (Green = GT BBox)", fontsize=12)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
