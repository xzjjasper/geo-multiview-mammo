#!/usr/bin/env python3
"""Generate publication-ready pure-SVG comparison figures across all 9 single models + top ensembles."""
import argparse
import json
from pathlib import Path

SINGLE_RUNS = [
    ("e0_dinov3_singleview", "E0: ViT Single", "#95a5a6"),
    ("e1a_dinov3_frozen_geo", "E1-A: ViT Frz", "#5dade2"),
    ("e1c_dinov3_lora_geo", "E1-C: ViT LoRA 768", "#2471a3"),
    ("e2c_dinov3_lora_unconstrained", "E2-C: Unconst", "#af7ac5"),
    ("e4a_dinov3_lora_geo_1520", "E4-A: ViT 1520", "#16a085"),
    ("e3a1_dinov3_convnext_frozen_geo", "E3-A1: ConvNeXt Frz", "#f4d03f"),
    ("e3a2_dinov3_convnext_lora_geo", "E3-A2: ConvNeXt LoRA", "#d4ac0d"),
    ("e3b_mammofm_frozen_geo", "E3-B: MammoFM Frz", "#e67e22"),
    ("e3c_mammofm_ft_geo", "E3-C: MammoFM FT", "#c0392b"),
]

ENSEMBLE_SERIES = [
    ("ens_3family_e3b_e1c_e3a2", "3-Family Triad", "#1b4f72"),
    ("ens_3family_all_best", "3-Family All-Best", "#117a65"),
]

ALL_BAR_SERIES = SINGLE_RUNS + ENSEMBLE_SERIES


def load_data(results_dir: Path):
    metrics = {}
    histories = {}
    single_root = results_dir / "single_models" if (results_dir / "single_models").exists() else results_dir
    for key, _, _ in SINGLE_RUNS:
        tm = single_root / key / "test_metrics.json"
        ml = single_root / key / "metrics.jsonl"
        if tm.exists():
            metrics[key] = json.loads(tm.read_text(encoding="utf-8"))["test_metrics"]
        if ml.exists():
            histories[key] = [
                json.loads(line) for line in ml.read_text(encoding="utf-8").splitlines() if line.strip()
            ]

    ens_candidates = (
        results_dir / "ensemble" / "ensemble_results.json",
        results_dir / "ensemble_eval_final" / "ensemble_results.json",
    )
    ens_path = next((p for p in ens_candidates if p.exists()), None)
    if ens_path is not None:
        ens_data = json.loads(ens_path.read_text(encoding="utf-8"))["ensembles"]
        for key, _, _ in ENSEMBLE_SERIES:
            if key in ens_data:
                metrics[key] = ens_data[key]["logit_avg"]
    return metrics, histories


def draw_grouped_bars(svg, x0, y0, w, h, title, groups, metrics, series, ymin=0.0, ymax=1.0, fmt="{:.2f}"):
    svg.append(f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>')
    svg.append(f'<text x="{x0 + 18}" y="{y0 + 28}" font-size="15" font-weight="700" fill="#1e293b">{title}</text>')

    px, py = x0 + 54, y0 + 48
    pw, ph = w - 74, h - 98

    ticks = 5
    for i in range(ticks + 1):
        val = ymin + (ymax - ymin) * i / ticks
        yy = py + ph - ph * (val - ymin) / (ymax - ymin)
        svg.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px + pw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        svg.append(f'<text x="{px - 8}" y="{yy + 4:.1f}" font-size="10.5" fill="#64748b" text-anchor="end">{val:.2f}</text>')

    svg.append(f'<line x1="{px}" y1="{py + ph}" x2="{px + pw}" y2="{py + ph}" stroke="#94a3b8" stroke-width="1.2"/>')

    n_groups = len(groups)
    n_runs = len(series)
    group_w = pw / n_groups
    bar_area = group_w * 0.84
    bar_w = bar_area / n_runs

    for gi, (g_key, g_label) in enumerate(groups):
        gx = px + gi * group_w + group_w * 0.08
        vals = []
        for rk, _, _ in series:
            v = metrics.get(rk, {}).get(g_key, None)
            vals.append(v if (v is not None and v == v) else None)
        best_v = max([v for v in vals if v is not None], default=-1)

        best_indices = [
            ri for ri, v in enumerate(vals) if v is not None and abs(v - best_v) < 1e-9
        ]
        for ri, (rk, _, color) in enumerate(series):
            v = vals[ri]
            if v is None:
                continue
            clipped = max(ymin, min(ymax, v))
            bh = ph * (clipped - ymin) / (ymax - ymin)
            bx = gx + ri * bar_w
            by = py + ph - bh
            is_best = ri in best_indices
            is_ens = rk.startswith("ens_")
            opacity = "1.0" if (is_best or is_ens) else "0.84"
            stroke = "#0f172a" if is_best else ("#334155" if is_ens else "none")
            sw = "1.3" if is_best else ("0.8" if is_ens else "0")
            svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{max(2.0, bar_w - 1.2):.1f}" height="{bh:.1f}" rx="2" fill="{color}" fill-opacity="{opacity}" stroke="{stroke}" stroke-width="{sw}"/>')

        if best_indices:
            # Center one crisp label over single or tied best bars so adjacent ties never collide
            center_x = sum(gx + idx * bar_w + max(2.0, bar_w - 1.2) / 2 for idx in best_indices) / len(best_indices)
            best_by = py + ph - ph * (max(ymin, min(ymax, best_v)) - ymin) / (ymax - ymin)
            svg.append(f'<text x="{center_x:.1f}" y="{best_by - 4:.1f}" font-size="9.2" font-weight="700" fill="#0f172a" text-anchor="middle">{fmt.format(best_v)}</text>')

        svg.append(f'<text x="{px + gi * group_w + group_w / 2:.1f}" y="{py + ph + 18}" font-size="11.5" font-weight="600" fill="#334155" text-anchor="middle">{g_label}</text>')


def draw_learning_curves(svg, x0, y0, w, h, title, histories):
    svg.append(f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>')
    svg.append(f'<text x="{x0 + 18}" y="{y0 + 28}" font-size="15" font-weight="700" fill="#1e293b">{title}</text>')

    px, py = x0 + 54, y0 + 48
    pw, ph = w - 74, h - 90
    ymin, ymax = 0.60, 0.88
    xmax = 11

    for i in range(6):
        val = ymin + (ymax - ymin) * i / 5
        yy = py + ph - ph * (val - ymin) / (ymax - ymin)
        svg.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px + pw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        svg.append(f'<text x="{px - 8}" y="{yy + 4:.1f}" font-size="10.5" fill="#64748b" text-anchor="end">{val:.2f}</text>')

    for ep in range(0, xmax + 1):
        xx = px + pw * ep / xmax
        svg.append(f'<text x="{xx:.1f}" y="{py + ph + 16}" font-size="10.5" fill="#64748b" text-anchor="middle">{ep}</text>')
    svg.append(f'<text x="{px + pw / 2:.1f}" y="{py + ph + 34}" font-size="11.5" font-weight="600" fill="#334155" text-anchor="middle">Epoch (Stage 1: Ep 0-3 Frozen | Stage 2: Ep 4+ PEFT / FT)</text>')

    sx = px + pw * 3.5 / xmax
    svg.append(f'<line x1="{sx:.1f}" y1="{py}" x2="{sx:.1f}" y2="{py + ph}" stroke="#94a3b8" stroke-dasharray="5,4" stroke-width="1.2"/>')
    svg.append(f'<text x="{sx + 5:.1f}" y="{py + 14}" font-size="10" fill="#64748b">Stage 2 Unfreeze</text>')

    for rk, _, color in SINGLE_RUNS:
        hist = histories.get(rk, [])
        if not hist:
            continue
        # Deduplicate epochs if resumed
        by_ep = {}
        for row in hist:
            if row.get("val_primary_score") is not None:
                by_ep[int(row["epoch"])] = float(row["val_primary_score"])
        pts = []
        best_pt = None
        best_v = -1
        for ep in sorted(by_ep):
            v = by_ep[ep]
            xx = px + pw * ep / xmax
            yy = py + ph - ph * (max(ymin, min(ymax, v)) - ymin) / (ymax - ymin)
            pts.append(f"{xx:.1f},{yy:.1f}")
            if v > best_v:
                best_v = v
                best_pt = (xx, yy)
        if pts:
            svg.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.1" points="{" ".join(pts)}"/>')
            for pt in pts:
                cx, cy = pt.split(",")
                svg.append(f'<circle cx="{cx}" cy="{cy}" r="2.4" fill="{color}"/>')
            if best_pt:
                svg.append(f'<circle cx="{best_pt[0]:.1f}" cy="{best_pt[1]:.1f}" r="4.2" fill="{color}" stroke="#0f172a" stroke-width="1.2"/>')


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Generate SVG multi-panel comparison charts.")
    parser.add_argument("--results-dir", type=Path, default=root / "results")
    parser.add_argument("--out", type=Path, default=root / "figures" / "comparison_charts.svg")
    args = parser.parse_args()

    metrics, histories = load_data(args.results_dir)

    W, H = 1360, 960
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif">',
        f'<rect width="{W}" height="{H}" fill="#f8fafc"/>',
        '<text x="30" y="36" font-size="20" font-weight="800" fill="#0f172a">VinDr-Mammo 4-View Explainable Classification — 9 Single Models + 3-Family Ensembles (Blind Test N=1,000)</text>',
    ]

    # 2-row compact legend
    lx, ly = 30, 52
    for i, (rk, label, color) in enumerate(ALL_BAR_SERIES):
        row = i // 6
        col = i % 6
        ix = lx + col * 218
        iy = ly + row * 22
        stroke = "#0f172a" if rk.startswith("ens_") else "none"
        svg.append(f'<rect x="{ix}" y="{iy}" width="13" height="13" rx="3" fill="{color}" stroke="{stroke}" stroke-width="1"/>')
        fw = "700" if rk.startswith("ens_") else "600"
        svg.append(f'<text x="{ix + 18}" y="{iy + 11}" font-size="11.2" font-weight="{fw}" fill="#334155">{label}</text>')

    # Panel A: Classification AUROC (all 9 single + 2 top 3-family ensembles)
    draw_grouped_bars(
        svg, 24, 106, 1312, 385,
        "A. Official Blind Test Classification AUROC (9 Single Models + Zero-Retraining 3-Family Ensembles; bold = overall best)",
        [
            ("primary_score", "Primary Score"),
            ("auc_core4_mean", "Core-4 Mean"),
            ("auc_Any_Abnormality", "Any Abnormality"),
            ("auc_Mass", "Mass"),
            ("auc_Suspicious_Calcification", "Calcification"),
            ("auc_Asymmetry_All", "Asymmetry"),
            ("auc_Architectural_Distortion", "Arch. Distortion"),
            ("auc_breast_birads4", "BI-RADS >= 4"),
        ],
        metrics, ALL_BAR_SERIES, ymin=0.68, ymax=1.00, fmt="{:.3f}"
    )

    # Panel B: Weakly-Supervised Localization
    draw_grouped_bars(
        svg, 24, 512, 730, 424,
        "B. Weakly-Supervised Localization (GT BBox Eval; Ensembles Hit 72.9% PG / 51.7% IoU@0.25)",
        [
            ("loc_pg_any", "Pointing Game"),
            ("loc_iou10_any", "IoU@0.10"),
            ("loc_iou25_any", "IoU@0.25"),
            ("loc_pg_class_matched", "Class-PG"),
            ("loc_cross_view_pg", "Cross-View PG"),
        ],
        metrics, ALL_BAR_SERIES, ymin=0.0, ymax=0.78, fmt="{:.2f}"
    )

    # Panel C: Validation Primary Score Convergence
    draw_learning_curves(
        svg, 774, 512, 562, 424,
        "C. Validation Primary Score Trajectory (All 9 Single Models)",
        histories,
    )

    svg.append("</svg>")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(svg), encoding="utf-8")
    print(f"Wrote {args.out} ({len(svg)} elements)")


if __name__ == "__main__":
    main()
