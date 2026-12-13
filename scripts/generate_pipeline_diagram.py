#!/usr/bin/env python3
"""Generate a clean, minimalist graphical-abstract pipeline diagram for Jasper Xiang's project.

Features:
  - Project title + Author (Jasper Xiang)
  - High-level, clutter-free 5-stage pipeline (LoRA DINOv3 backbone only, no dense text or metrics)
  - Two visually illustrated Key Selling Points:
      1. Simpler & Efficient Training (Frozen DINOv3 + lightweight LoRA, weak labels only, 2-stage stepped)
      2. Built-In Clinical Explainability (real unmodified test-set dual-view heatmaps vs GT boxes)

Outputs:
  - figures/pipeline_dinov3_lora_xai.svg
  - figures/pipeline_dinov3_lora_xai.png  (4000x2320 4K raster)
  - figures/pipeline_dinov3_lora_xai.pdf  (vector PDF)
"""

from __future__ import annotations

import base64
import html
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_CANDIDATE_HEATMAP_DIRS = (
    ROOT / "results" / "heatmaps" / "e1c_dinov3_lora_geo",
    ROOT / "runs" / "e1c_dinov3_lora_geo" / "test_heatmaps",
)
HEATMAP_DIR = next((d for d in _CANDIDATE_HEATMAP_DIRS if d.exists()), _CANDIDATE_HEATMAP_DIRS[0])
OUT_DIR = ROOT / "figures"

# Exact verified subplot crops inside the 2186x898 test_heatmaps panels (1px inset)
PANEL_X = {
    "L_CC": 15,
    "L_MLO": 570,
    "R_CC": 1125,
    "R_MLO": 1679,
}
CROP_W = 493
CROP_H = 822
CROP_Y = 61

FONT_SANS = "Helvetica Neue, Arial, sans-serif"


def esc(text: str) -> str:
    return html.escape(text, quote=True)


def crop_panel_to_b64(src_png: Path, view_key: str, tmp_dir: Path) -> str:
    x = PANEL_X[view_key]
    out_png = tmp_dir / f"{src_png.stem}_{view_key}.png"
    subprocess.run(
        [
            "magick",
            str(src_png),
            "-crop",
            f"{CROP_W}x{CROP_H}+{x}+{CROP_Y}",
            "+repage",
            str(out_png),
        ],
        check=True,
    )
    b64 = base64.b64encode(out_png.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


class SVGCanvas:
    def __init__(self, width: int, height: int) -> None:
        self.w = width
        self.h = height
        self.defs: list[str] = []
        self.body: list[str] = []

    def add_def(self, s: str) -> None:
        self.defs.append(s)

    def add(self, s: str) -> None:
        self.body.append(s)

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        rx: float = 10,
        fill: str = "#FFFFFF",
        stroke: str = "none",
        stroke_w: float = 1.6,
        dash: str | None = None,
        opacity: float = 1.0,
        shadow: bool = False,
    ) -> None:
        if shadow:
            self.add(
                f'<rect x="{x+2:.1f}" y="{y+3:.1f}" width="{w:.1f}" height="{h:.1f}" '
                f'rx="{rx:.1f}" fill="#0F172A" opacity="0.06"/>'
            )
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        op = f' opacity="{opacity:.2f}"' if opacity < 1.0 else ""
        self.add(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="{rx:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="{stroke_w:.1f}"{extra}{op}/>'
        )

    def text(
        self,
        x: float,
        y: float,
        content: str,
        size: float = 14,
        weight: str = "normal",
        fill: str = "#0F172A",
        anchor: str = "start",
        font: str = FONT_SANS,
    ) -> None:
        self.add(
            f'<text x="{x:.1f}" y="{y:.1f}" font-family="{font}" font-size="{size:.1f}" '
            f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{esc(content)}</text>'
        )

    def pill(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        label: str,
        fill: str,
        text_color: str = "#FFFFFF",
        stroke: str = "none",
        size: float = 12,
        weight: str = "bold",
        rx: float | None = None,
    ) -> None:
        r = h / 2.0 if rx is None else rx
        self.rect(x, y, w, h, rx=r, fill=fill, stroke=stroke, stroke_w=1.2 if stroke != "none" else 0)
        self.text(
            x + w / 2.0,
            y + h / 2.0 + size * 0.35,
            label,
            size=size,
            weight=weight,
            fill=text_color,
            anchor="middle",
        )

    def arrow(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        color: str = "#334155",
        width: float = 2.6,
        dash: str | None = None,
        marker: str = "arr-slate",
        halo: bool = False,
    ) -> None:
        if halo:
            self.add(
                f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2-4:.1f}" y2="{y2:.1f}" '
                f'stroke="#FFFFFF" stroke-width="{width+6.0:.1f}" stroke-linecap="round"/>'
            )
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{color}" stroke-width="{width:.1f}"{d} marker-end="url(#{marker})"/>'
        )

    def path_arrow(
        self,
        d_str: str,
        color: str = "#334155",
        width: float = 2.4,
        dash: str | None = None,
        marker: str = "arr-slate",
        marker_start: str | None = None,
    ) -> None:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        ms = f' marker-start="url(#{marker_start})"' if marker_start else ""
        me = f' marker-end="url(#{marker})"' if marker else ""
        self.add(
            f'<path d="{d_str}" fill="none" stroke="{color}" stroke-width="{width:.1f}" '
            f'stroke-linecap="round" stroke-linejoin="round"{da}{ms}{me}/>'
        )

    def stage_card(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        num: str,
        title: str,
        fill: str,
        border: str,
        header_bg: str,
    ) -> None:
        self.rect(x, y, w, h, rx=14, fill=fill, stroke=border, stroke_w=2.0, shadow=True)
        hh = 44
        self.add(
            f'<path d="M {x+14:.1f} {y:.1f} H {x+w-14:.1f} Q {x+w:.1f} {y:.1f} {x+w:.1f} {y+14:.1f} '
            f'V {y+hh:.1f} H {x:.1f} V {y+14:.1f} Q {x:.1f} {y:.1f} {x+14:.1f} {y:.1f} Z" '
            f'fill="{header_bg}"/>'
        )
        self.pill(x + 12, y + 9, 26, 26, num, fill="#FFFFFF", text_color=header_bg, size=13, rx=8)
        self.text(x + 48, y + 27, title, size=15.0, weight="bold", fill="#FFFFFF")

    def render(self) -> str:
        defs_str = "\n  ".join(self.defs)
        body_str = "\n  ".join(self.body)
        return (
            f'<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
            f'width="{self.w}" height="{self.h}" viewBox="0 0 {self.w} {self.h}">\n'
            f'  <defs>\n  {defs_str}\n  </defs>\n'
            f'  {body_str}\n'
            f'</svg>\n'
        )


def draw_mammogram_icon(
    c: SVGCanvas,
    x: float,
    y: float,
    w: float,
    h: float,
    view_label: str,
    chest_side: str,
    is_mlo: bool,
    flip_badge: bool = False,
) -> None:
    """Clean radiographic icon illustrating 4-view input & canonical chest-wall alignment."""
    c.rect(x, y, w, h, rx=7, fill="#0B1120", stroke="#334155", stroke_w=1.4)

    if chest_side == "left":
        if not is_mlo:
            d_tissue = (
                f"M {x+2:.1f} {y+8:.1f} "
                f"C {x+w*0.58:.1f} {y+14:.1f}, {x+w*0.84:.1f} {y+h*0.36:.1f}, {x+w*0.84:.1f} {y+h*0.50:.1f} "
                f"C {x+w*0.84:.1f} {y+h*0.64:.1f}, {x+w*0.58:.1f} {y+h-14:.1f}, {x+2:.1f} {y+h-8:.1f} Z"
            )
            c.add(f'<path d="{d_tissue}" fill="url(#mammo-grad-l)" opacity="0.92"/>')
            c.add(f'<ellipse cx="{x+w*0.85:.1f}" cy="{y+h*0.50:.1f}" rx="4" ry="5" fill="#94A3B8" opacity="0.85"/>')
        else:
            d_tissue = (
                f"M {x+2:.1f} {y+4:.1f} H {x+w*0.55:.1f} "
                f"C {x+w*0.68:.1f} {y+h*0.34:.1f}, {x+w*0.85:.1f} {y+h*0.56:.1f}, {x+w*0.82:.1f} {y+h*0.72:.1f} "
                f"C {x+w*0.76:.1f} {y+h*0.88:.1f}, {x+w*0.42:.1f} {y+h-6:.1f}, {x+2:.1f} {y+h-10:.1f} Z"
            )
            c.add(f'<path d="{d_tissue}" fill="url(#mammo-grad-l)" opacity="0.92"/>')
            d_pec = f"M {x+2:.1f} {y+4:.1f} L {x+w*0.52:.1f} {y+4:.1f} L {x+2:.1f} {y+h*0.46:.1f} Z"
            c.add(f'<path d="{d_pec}" fill="#CBD5E1" opacity="0.30"/>')
            c.add(f'<ellipse cx="{x+w*0.83:.1f}" cy="{y+h*0.70:.1f}" rx="4" ry="4.5" fill="#94A3B8" opacity="0.85"/>')
        c.add(
            f'<line x1="{x+3:.1f}" y1="{y+5:.1f}" x2="{x+3:.1f}" y2="{y+h-5:.1f}" '
            f'stroke="#38BDF8" stroke-width="3.2" stroke-linecap="round"/>'
        )
    else:
        if not is_mlo:
            d_tissue = (
                f"M {x+w-2:.1f} {y+8:.1f} "
                f"C {x+w*0.42:.1f} {y+14:.1f}, {x+w*0.16:.1f} {y+h*0.36:.1f}, {x+w*0.16:.1f} {y+h*0.50:.1f} "
                f"C {x+w*0.16:.1f} {y+h*0.64:.1f}, {x+w*0.42:.1f} {y+h-14:.1f}, {x+w-2:.1f} {y+h-8:.1f} Z"
            )
            c.add(f'<path d="{d_tissue}" fill="url(#mammo-grad-r)" opacity="0.90"/>')
            c.add(f'<ellipse cx="{x+w*0.15:.1f}" cy="{y+h*0.50:.1f}" rx="4" ry="5" fill="#94A3B8" opacity="0.85"/>')
        else:
            d_tissue = (
                f"M {x+w-2:.1f} {y+4:.1f} H {x+w*0.45:.1f} "
                f"C {x+w*0.32:.1f} {y+h*0.34:.1f}, {x+w*0.15:.1f} {y+h*0.56:.1f}, {x+w*0.18:.1f} {y+h*0.72:.1f} "
                f"C {x+w*0.24:.1f} {y+h*0.88:.1f}, {x+w*0.58:.1f} {y+h-6:.1f}, {x+w-2:.1f} {y+h-10:.1f} Z"
            )
            c.add(f'<path d="{d_tissue}" fill="url(#mammo-grad-r)" opacity="0.90"/>')
            d_pec = f"M {x+w-2:.1f} {y+4:.1f} L {x+w*0.48:.1f} {y+4:.1f} L {x+w-2:.1f} {y+h*0.46:.1f} Z"
            c.add(f'<path d="{d_pec}" fill="#CBD5E1" opacity="0.30"/>')
            c.add(f'<ellipse cx="{x+w*0.17:.1f}" cy="{y+h*0.70:.1f}" rx="4" ry="4.5" fill="#94A3B8" opacity="0.85"/>')
        c.add(
            f'<line x1="{x+w-3:.1f}" y1="{y+5:.1f}" x2="{x+w-3:.1f}" y2="{y+h-5:.1f}" '
            f'stroke="#F59E0B" stroke-width="3.2" stroke-dasharray="4,3" stroke-linecap="round"/>'
        )

    tx = x + w - 46 if chest_side == "left" else x + 5
    c.pill(tx, y + 6, 41, 18, view_label, fill="#1E293B", text_color="#F8FAFC", size=10.0, rx=4)

    if flip_badge:
        c.pill(x + 8, y + h - 24, w - 16, 18, "Flip → Left", fill="#D97706", text_color="#FFFFFF", size=9.6, rx=5)


def draw_ap_slice_mini(c: SVGCanvas, x: float, y: float, w: float, h: float) -> None:
    """Minimal visual diagram of Ipsilateral AP-Slice Cross-Attention (CC <-> MLO)."""
    c.rect(x, y, w, h, rx=10, fill="#FFFFFF", stroke="#6EE7B7", stroke_w=1.5)
    c.text(x + w / 2, y + 21, "Ipsilateral AP-Slice Attention (CC ↔ MLO)", size=12.2, weight="bold", fill="#065F46", anchor="middle")

    cols, rows = 12, 8
    gw, gh = 108, 72
    cw, ch = gw / cols, gh / rows
    gx1 = x + 28
    gy1 = y + 36
    gx2 = x + w - 28 - gw
    gy2 = gy1

    # CC grid
    c.rect(gx1, gy1, gw, gh, rx=3, fill="#F8FAFC", stroke="#64748B", stroke_w=1.2)
    for r in range(1, rows):
        c.add(f'<line x1="{gx1:.1f}" y1="{gy1+r*ch:.1f}" x2="{gx1+gw:.1f}" y2="{gy1+r*ch:.1f}" stroke="#E2E8F0" stroke-width="0.7"/>')
    for col in range(1, cols):
        c.add(f'<line x1="{gx1+col*cw:.1f}" y1="{gy1:.1f}" x2="{gx1+col*cw:.1f}" y2="{gy1+gh:.1f}" stroke="#E2E8F0" stroke-width="0.7"/>')
    c.add(f'<line x1="{gx1:.1f}" y1="{gy1:.1f}" x2="{gx1:.1f}" y2="{gy1+gh:.1f}" stroke="#0284C7" stroke-width="3.0"/>')
    qj, qi = 5, 3
    c.rect(gx1 + qj * cw, gy1 + qi * ch, cw, ch, rx=1.5, fill="#EF4444", stroke="#991B1B", stroke_w=1.1)

    # MLO grid with highlighted AP band
    c.rect(gx2, gy2, gw, gh, rx=3, fill="#F8FAFC", stroke="#64748B", stroke_w=1.2)
    c.rect(gx2 + 3 * cw, gy2 + 1, 5 * cw, gh - 2, rx=1, fill="#10B981", opacity=0.30)
    c.rect(gx2 + qj * cw, gy2 + 1, cw, gh - 2, rx=1, fill="#059669", opacity=0.36)
    for r in range(1, rows):
        c.add(f'<line x1="{gx2:.1f}" y1="{gy2+r*ch:.1f}" x2="{gx2+gw:.1f}" y2="{gy2+r*ch:.1f}" stroke="#CBD5E1" stroke-width="0.7"/>')
    for col in range(1, cols):
        c.add(f'<line x1="{gx2+col*cw:.1f}" y1="{gy2:.1f}" x2="{gx2+col*cw:.1f}" y2="{gy2+gh:.1f}" stroke="#CBD5E1" stroke-width="0.7"/>')
    c.rect(gx2 + 3 * cw, gy2, 5 * cw, gh, rx=1, fill="none", stroke="#047857", stroke_w=1.8)
    c.add(f'<line x1="{gx2:.1f}" y1="{gy2:.1f}" x2="{gx2:.1f}" y2="{gy2+gh:.1f}" stroke="#0284C7" stroke-width="3.0"/>')

    # Attention arc
    mx = (gx1 + gw + gx2) / 2.0
    c.path_arrow(
        f"M {gx1+(qj+1)*cw+2:.1f} {gy1+(qi+0.5)*ch:.1f} C {mx-12:.1f} {gy1+4:.1f}, {mx+12:.1f} {gy2+4:.1f}, {gx2+3*cw-3:.1f} {gy2+gh*0.42:.1f}",
        color="#047857", width=2.2, marker="arr-emerald",
    )
    c.path_arrow(
        f"M {gx2-4:.1f} {gy2+gh*0.76:.1f} C {mx+10:.1f} {gy2+gh*0.88:.1f}, {mx-10:.1f} {gy1+gh*0.88:.1f}, {gx1+gw+4:.1f} {gy1+gh*0.76:.1f}",
        color="#059669", width=1.8, dash="4,3", marker="arr-emerald",
    )
    c.pill(mx - 34, gy1 + 26, 68, 22, "AP Band", fill="#059669", text_color="#FFFFFF", size=10.5, rx=11)

    c.text(gx1 + gw / 2, gy1 + gh + 16, "CC View", size=10.5, weight="bold", fill="#334155", anchor="middle")
    c.text(gx2 + gw / 2, gy2 + gh + 16, "MLO View", size=10.5, weight="bold", fill="#334155", anchor="middle")
    c.text(x + w / 2, y + h - 10, "Matches corresponding depth across CC & MLO", size=10.6, fill="#047857", anchor="middle")


def draw_bilateral_mini(c: SVGCanvas, x: float, y: float, w: float, h: float) -> None:
    """Minimal visual diagram of Contralateral Bilateral Asymmetry Fusion (Left <-> Right)."""
    c.rect(x, y, w, h, rx=10, fill="#FFFFFF", stroke="#C4B5FD", stroke_w=1.5)
    c.text(x + w / 2, y + 21, "Bilateral Asymmetry Fusion (Left ↔ Right)", size=12.2, weight="bold", fill="#5B21B6", anchor="middle")

    gw, gh = 92, 62
    gx1 = x + 36
    gy1 = y + 34
    gx2 = x + w - 36 - gw
    gy2 = gy1

    # Left breast grid
    c.rect(gx1, gy1, gw, gh, rx=4, fill="#FAF5FF", stroke="#8B5CF6", stroke_w=1.3)
    c.add(f'<line x1="{gx1:.1f}" y1="{gy1:.1f}" x2="{gx1:.1f}" y2="{gy1+gh:.1f}" stroke="#0284C7" stroke-width="3.0"/>')
    c.rect(gx1 + 38, gy1 + 24, 11, 11, rx=2, fill="#EF4444", stroke="#991B1B", stroke_w=1.1)

    # Right breast grid + local neighborhood
    c.rect(gx2, gy2, gw, gh, rx=4, fill="#FAF5FF", stroke="#8B5CF6", stroke_w=1.3)
    c.add(f'<line x1="{gx2:.1f}" y1="{gy2:.1f}" x2="{gx2:.1f}" y2="{gy2+gh:.1f}" stroke="#0284C7" stroke-width="3.0"/>')
    c.rect(gx2 + 26, gy2 + 12, 35, 35, rx=3, fill="#8B5CF6", opacity=0.25, stroke="#6D28D9", stroke_w=1.5)
    c.rect(gx2 + 38, gy2 + 24, 11, 11, rx=2, fill="#7C3AED", opacity=0.80)

    mx = (gx1 + gw + gx2) / 2.0
    c.path_arrow(
        f"M {gx1+gw+6:.1f} {gy1+gh/2:.1f} L {gx2-6:.1f} {gy2+gh/2:.1f}",
        color="#6D28D9", width=2.2, marker="arr-purple", marker_start="arr-purple-rev",
    )
    c.pill(mx - 44, gy1 + 6, 88, 20, "Compare Diff", fill="#EDE9FE", text_color="#5B21B6", stroke="#C4B5FD", size=9.8, rx=10)

    c.text(gx1 + gw / 2, gy1 + gh + 16, "Left Breast", size=10.5, weight="bold", fill="#334155", anchor="middle")
    c.text(gx2 + gw / 2, gy2 + gh + 16, "Right Breast", size=10.5, weight="bold", fill="#334155", anchor="middle")
    c.text(x + w / 2, y + h - 10, "Amplifies unilateral abnormalities & focal asymmetry", size=10.6, fill="#6D28D9", anchor="middle")


def build_diagram() -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    W, H = 2000, 1160
    c = SVGCanvas(W, H)

    # ===== DEFS =====
    c.add_def(
        """<linearGradient id="header-grad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#0F172A"/>
      <stop offset="65%" stop-color="#1E293B"/>
      <stop offset="100%" stop-color="#1E3A5F"/>
    </linearGradient>"""
    )
    c.add_def(
        """<linearGradient id="mammo-grad-l" x1="0%" y1="50%" x2="100%" y2="50%">
      <stop offset="0%" stop-color="#CBD5E1"/>
      <stop offset="55%" stop-color="#94A3B8"/>
      <stop offset="100%" stop-color="#475569"/>
    </linearGradient>"""
    )
    c.add_def(
        """<linearGradient id="mammo-grad-r" x1="100%" y1="50%" x2="0%" y2="50%">
      <stop offset="0%" stop-color="#CBD5E1"/>
      <stop offset="55%" stop-color="#94A3B8"/>
      <stop offset="100%" stop-color="#475569"/>
    </linearGradient>"""
    )
    c.add_def(
        """<linearGradient id="jet-bar" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#000080"/>
      <stop offset="22%" stop-color="#0044FF"/>
      <stop offset="44%" stop-color="#00D4FF"/>
      <stop offset="64%" stop-color="#80FF00"/>
      <stop offset="82%" stop-color="#FFAE00"/>
      <stop offset="100%" stop-color="#B80000"/>
    </linearGradient>"""
    )

    markers = [
        ("arr-slate", "#334155"),
        ("arr-indigo", "#4338CA"),
        ("arr-cyan", "#0E7490"),
        ("arr-emerald", "#047857"),
        ("arr-purple", "#6D28D9"),
        ("arr-rose", "#BE123C"),
        ("arr-amber", "#D97706"),
        ("arr-teal", "#0F766E"),
    ]
    for mid, col in markers:
        c.add_def(
            f'<marker id="{mid}" viewBox="0 0 10 10" refX="8.5" refY="5" '
            f'markerWidth="7" markerHeight="7" orient="auto">'
            f'<path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="{col}"/></marker>'
        )
    c.add_def(
        '<marker id="arr-purple-rev" viewBox="0 0 10 10" refX="1.5" refY="5" '
        'markerWidth="7" markerHeight="7" orient="auto">'
        '<path d="M 10 1.2 L 1 5 L 10 8.8 z" fill="#6D28D9"/></marker>'
    )

    # ===== CANVAS BACKGROUND =====
    c.rect(0, 0, W, H, rx=0, fill="#FFFFFF")
    c.rect(12, 12, W - 24, H - 24, rx=18, fill="#FFFFFF", stroke="#E2E8F0", stroke_w=1.8)

    # ===== HEADER BANNER (Project Title + Author: Jasper Xiang) =====
    c.rect(28, 24, W - 56, 84, rx=14, fill="url(#header-grad)", shadow=True)
    c.text(
        54,
        60,
        "Explainable Multi-View Breast Cancer Screening with LoRA-Adapted DINOv3",
        size=24.0,
        weight="bold",
        fill="#FFFFFF",
    )
    c.text(
        54,
        88,
        "Geometry-Aware 4-View Mammography Pipeline  •  Simpler Training  •  Built-In Lesion Explainability",
        size=13.8,
        fill="#CBD5E1",
    )

    # Author Badge (Jasper Xiang) on right side of banner
    c.rect(W - 294, 38, 242, 56, rx=10, fill="#1E293B", stroke="#38BDF8", stroke_w=1.6)
    c.text(W - 173, 59, "AUTHOR", size=9.8, weight="bold", fill="#38BDF8", anchor="middle")
    c.text(W - 173, 82, "Jasper Xiang", size=18.5, weight="bold", fill="#FFFFFF", anchor="middle")

    # =========================================================================
    # TOP BAND: MINIMALIST 5-STAGE PIPELINE (y = 128 .. 608, height = 480)
    # =========================================================================
    Y0 = 128
    TH = 478

    # -------------------------------------------------------------------------
    # STAGE 1: 4-VIEW INPUT & ALIGNMENT (x=28, w=322)
    # -------------------------------------------------------------------------
    s1x, s1w = 28, 322
    c.stage_card(s1x, Y0, s1w, TH, "1", "4-View Input & Alignment", "#F8FAFC", "#475569", "#334155")

    c.text(s1x + s1w / 2, Y0 + 70, "VinDr-Mammo 4-View Exam", size=13.0, weight="bold", fill="#1E293B", anchor="middle")

    # 2x2 Radiographic Icons
    draw_mammogram_icon(c, s1x + 24, Y0 + 86, 126, 128, "L-CC", "left", is_mlo=False)
    draw_mammogram_icon(c, s1x + 172, Y0 + 86, 126, 128, "L-MLO", "left", is_mlo=True)
    draw_mammogram_icon(c, s1x + 24, Y0 + 230, 126, 128, "R-CC", "right", is_mlo=False, flip_badge=True)
    draw_mammogram_icon(c, s1x + 172, Y0 + 230, 126, 128, "R-MLO", "right", is_mlo=True, flip_badge=True)

    # Canonical Alignment Bar
    c.rect(s1x + 22, Y0 + 374, s1w - 44, 42, rx=8, fill="#F0F9FF", stroke="#7DD3FC", stroke_w=1.4)
    c.text(s1x + 34, Y0 + 393, "Chest Wall", size=10.5, weight="bold", fill="#0369A1")
    c.arrow(s1x + 106, Y0 + 389, s1x + 228, Y0 + 389, color="#0284C7", width=2.2, marker="arr-cyan")
    c.text(s1x + 238, Y0 + 393, "Nipple", size=10.5, weight="bold", fill="#0369A1")
    c.text(s1x + s1w / 2, Y0 + 409, "Shared AP Depth Axis across all 4 views", size=10.0, fill="#0C4A6E", anchor="middle")

    c.pill(s1x + 22, Y0 + 430, s1w - 44, 30, "Geometry-Safe Augmentation", fill="#E2E8F0", text_color="#1E293B", size=11.0, rx=8)

    # -------------------------------------------------------------------------
    # STAGE 2: SHARED DINOV3 + LORA BACKBONE (x=384, w=366)
    # -------------------------------------------------------------------------
    s2x, s2w = 384, 366
    c.stage_card(s2x, Y0, s2w, TH, "2", "DINOv3 + LoRA Backbone", "#EEF2FF", "#4F46E5", "#3730A3")

    c.pill(s2x + 22, Y0 + 58, s2w - 44, 26, "Shared Weights Across All 4 Views", fill="#312E81", text_color="#E0E7FF", size=11.0, rx=7)

    # Patch Embed
    c.rect(s2x + 22, Y0 + 96, s2w - 44, 44, rx=9, fill="#FFFFFF", stroke="#A5B4FC", stroke_w=1.5)
    c.text(s2x + s2w / 2, Y0 + 116, "Patch Embedding + 2D RoPE", size=12.4, weight="bold", fill="#312E81", anchor="middle")
    c.text(s2x + s2w / 2, Y0 + 132, "Spatial Patches + [CLS] & Registers", size=10.2, fill="#64748B", anchor="middle")

    c.arrow(s2x + s2w / 2, Y0 + 140, s2x + s2w / 2, Y0 + 160, color="#4338CA", width=2.2, marker="arr-indigo")

    # Frozen Lower Blocks
    c.rect(s2x + 22, Y0 + 162, s2w - 44, 54, rx=9, fill="#F1F5F9", stroke="#64748B", stroke_w=1.6, dash="6,3")
    c.pill(s2x + 34, Y0 + 178, 76, 22, "FROZEN", fill="#475569", text_color="#FFFFFF", size=10.2, rx=5)
    c.text(s2x + 122, Y0 + 188, "Lower ViT Blocks", size=12.8, weight="bold", fill="#1E293B")
    c.text(s2x + 122, Y0 + 205, "Pretrained visual features kept fixed", size=10.2, fill="#64748B")

    c.arrow(s2x + s2w / 2, Y0 + 216, s2x + s2w / 2, Y0 + 236, color="#4338CA", width=2.2, marker="arr-indigo")

    # Upper ViT Blocks + LoRA visual branch
    ux, uy, uw, uh = s2x + 22, Y0 + 238, s2w - 44, 152
    c.rect(ux, uy, uw, uh, rx=10, fill="#FFFFFF", stroke="#4F46E5", stroke_w=2.0)
    c.pill(ux + 12, uy + 10, 74, 22, "LoRA", fill="#D97706", text_color="#FFFFFF", size=10.8, rx=5)
    c.text(ux + 96, uy + 26, "Upper ViT Blocks", size=13.0, weight="bold", fill="#312E81")

    # Clean visual parallel LoRA diagram (no equations!)
    c.rect(ux + 14, uy + 42, uw - 28, 96, rx=8, fill="#FFFBEB", stroke="#F59E0B", stroke_w=1.4)
    # Frozen path
    c.rect(ux + 54, uy + 52, 166, 30, rx=6, fill="#E2E8F0", stroke="#64748B", stroke_w=1.3)
    c.text(ux + 137, uy + 71, "Frozen Attention Weights", size=10.8, weight="bold", fill="#334155", anchor="middle")
    # Trainable LoRA path
    c.rect(ux + 54, uy + 94, 72, 32, rx=6, fill="#FEF3C7", stroke="#D97706", stroke_w=1.6)
    c.text(ux + 90, uy + 114, "LoRA A", size=11.0, weight="bold", fill="#92400E", anchor="middle")
    c.arrow(ux + 126, uy + 110, ux + 146, uy + 110, color="#D97706", width=1.8, marker="arr-amber")
    c.rect(ux + 148, uy + 94, 72, 32, rx=6, fill="#FEF3C7", stroke="#D97706", stroke_w=1.6)
    c.text(ux + 184, uy + 114, "LoRA B", size=11.0, weight="bold", fill="#92400E", anchor="middle")
    # Input split & sum circle
    c.add(f'<circle cx="{ux+32:.1f}" cy="{uy+88:.1f}" r="6" fill="#312E81"/>')
    c.path_arrow(f"M {ux+32:.1f} {uy+82:.1f} V {uy+67:.1f} H {ux+52:.1f}", color="#475569", width=1.6, marker="arr-slate")
    c.path_arrow(f"M {ux+32:.1f} {uy+94:.1f} V {uy+110:.1f} H {ux+52:.1f}", color="#D97706", width=1.8, marker="arr-amber")
    px, py = ux + 260, uy + 88
    c.add(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="14" fill="#4F46E5" stroke="#312E81" stroke-width="1.5"/>')
    c.text(px, py + 5, "+", size=16, weight="bold", fill="#FFFFFF", anchor="middle")
    c.path_arrow(f"M {ux+220:.1f} {uy+67:.1f} H {px:.1f} V {py-16:.1f}", color="#475569", width=1.6, marker="arr-slate")
    c.path_arrow(f"M {ux+220:.1f} {uy+110:.1f} H {px:.1f} V {py+16:.1f}", color="#D97706", width=1.8, marker="arr-amber")

    c.arrow(s2x + s2w / 2, uy + uh, s2x + s2w / 2, Y0 + 412, color="#4338CA", width=2.2, marker="arr-indigo")

    # Strip registers -> Spatial Tokens
    c.rect(s2x + 22, Y0 + 414, s2w - 44, 48, rx=9, fill="#FFFFFF", stroke="#A5B4FC", stroke_w=1.5)
    c.text(s2x + s2w / 2, Y0 + 435, "Drop [CLS] & Register Tokens", size=12.0, weight="bold", fill="#991B1B", anchor="middle")
    c.text(s2x + s2w / 2, Y0 + 452, "Clean Spatial Feature Maps (4 Views)", size=10.6, fill="#312E81", anchor="middle")

    # -------------------------------------------------------------------------
    # STAGE 3: SPATIAL ADAPTER (x=784, w=234)
    # -------------------------------------------------------------------------
    s3x, s3w = 784, 234
    c.stage_card(s3x, Y0, s3w, TH, "3", "Spatial Adapter", "#ECFEFF", "#0891B2", "#0E7490")

    c.rect(s3x + 18, Y0 + 68, s3w - 36, 72, rx=10, fill="#FFFFFF", stroke="#67E8F9", stroke_w=1.5)
    c.text(s3x + s3w / 2, Y0 + 96, "Project &", size=13.0, weight="bold", fill="#155E75", anchor="middle")
    c.text(s3x + s3w / 2, Y0 + 114, "Attention Pool", size=13.0, weight="bold", fill="#155E75", anchor="middle")
    c.text(s3x + s3w / 2, Y0 + 131, "Unified Spatial Grid", size=10.2, fill="#64748B", anchor="middle")

    c.arrow(s3x + s3w / 2, Y0 + 140, s3x + s3w / 2, Y0 + 170, color="#0E7490", width=2.2, marker="arr-cyan")

    c.rect(s3x + 18, Y0 + 172, s3w - 36, 166, rx=10, fill="#FFFFFF", stroke="#67E8F9", stroke_w=1.5)
    c.text(s3x + s3w / 2, Y0 + 196, "Anatomical Tags", size=12.8, weight="bold", fill="#155E75", anchor="middle")
    c.pill(s3x + 30, Y0 + 212, s3w - 60, 30, "+ 2D Position", fill="#E0F2FE", text_color="#0369A1", stroke="#7DD3FC", size=11.2, rx=7)
    c.pill(s3x + 30, Y0 + 252, s3w - 60, 30, "+ Side (L / R)", fill="#EDE9FE", text_color="#5B21B6", stroke="#C4B5FD", size=11.2, rx=7)
    c.pill(s3x + 30, Y0 + 292, s3w - 60, 30, "+ View (CC / MLO)", fill="#D1FAE5", text_color="#065F46", stroke="#6EE7B7", size=11.2, rx=7)

    c.arrow(s3x + s3w / 2, Y0 + 338, s3x + s3w / 2, Y0 + 368, color="#0E7490", width=2.2, marker="arr-cyan")

    c.rect(s3x + 18, Y0 + 370, s3w - 36, 90, rx=10, fill="#FFFFFF", stroke="#0891B2", stroke_w=1.6)
    c.text(s3x + s3w / 2, Y0 + 392, "4 Tagged Grids", size=12.0, weight="bold", fill="#155E75", anchor="middle")
    c.pill(s3x + 28, Y0 + 402, 84, 22, "L-CC", fill="#ECFDF5", text_color="#065F46", stroke="#10B981", size=10.5, rx=5)
    c.pill(s3x + 122, Y0 + 402, 84, 22, "L-MLO", fill="#ECFDF5", text_color="#065F46", stroke="#10B981", size=10.5, rx=5)
    c.pill(s3x + 28, Y0 + 430, 84, 22, "R-CC", fill="#F5F3FF", text_color="#5B21B6", stroke="#8B5CF6", size=10.5, rx=5)
    c.pill(s3x + 122, Y0 + 430, 84, 22, "R-MLO", fill="#F5F3FF", text_color="#5B21B6", stroke="#8B5CF6", size=10.5, rx=5)

    # -------------------------------------------------------------------------
    # STAGE 4: GEOMETRY-AWARE MULTI-VIEW FUSION (x=1052, w=478)
    # -------------------------------------------------------------------------
    s4x, s4w = 1052, 478
    c.stage_card(s4x, Y0, s4w, TH, "4", "Geometry-Aware Multi-View Fusion", "#F0FDF4", "#059669", "#047857")

    # 4a: Ipsilateral AP-Slice
    ap_x, ap_y, ap_w, ap_h = s4x + 18, Y0 + 62, s4w - 36, 174
    draw_ap_slice_mini(c, ap_x, ap_y, ap_w, ap_h)

    c.arrow(s4x + s4w / 2, ap_y + ap_h, s4x + s4w / 2, Y0 + 266, color="#6D28D9", width=2.4, marker="arr-purple")

    # 4b: Bilateral Asymmetry
    bi_x, bi_y, bi_w, bi_h = s4x + 18, Y0 + 268, s4w - 36, 152
    draw_bilateral_mini(c, bi_x, bi_y, bi_w, bi_h)

    c.pill(s4x + 18, Y0 + 432, s4w - 36, 30, "Fused Per-Breast Spatial Tokens  [CC ‖ MLO]", fill="#1E293B", text_color="#A7F3D0", size=11.5, rx=8)

    # -------------------------------------------------------------------------
    # STAGE 5: CLASS-QUERY MULTI-TASK HEAD (x=1564, w=408)
    # -------------------------------------------------------------------------
    s5x, s5w = 1564, 408
    c.stage_card(s5x, Y0, s5w, TH, "5", "Class-Query Multi-Task Head", "#FFF1F2", "#E11D48", "#BE123C")

    # Learnable Task Queries Box
    qx, qy, qw, qh = s5x + 18, Y0 + 62, s5w - 36, 150
    c.rect(qx, qy, qw, qh, rx=10, fill="#FFFFFF", stroke="#FDA4AF", stroke_w=1.5)
    c.text(qx + qw / 2, qy + 24, "Learnable Task Queries (Cross-Attention)", size=12.6, weight="bold", fill="#881337", anchor="middle")
    c.text(qx + qw / 2, qy + 42, "Each clinical concept attends directly to spatial patches", size=10.4, fill="#64748B", anchor="middle")

    c.pill(qx + 14, qy + 56, 108, 28, "Mass", fill="#FEE2E2", text_color="#991B1B", stroke="#FCA5A5", size=11.0, rx=7)
    c.pill(qx + 132, qy + 56, 108, 28, "Calcification", fill="#FEE2E2", text_color="#991B1B", stroke="#FCA5A5", size=11.0, rx=7)
    c.pill(qx + 250, qy + 56, 108, 28, "Asymmetry", fill="#FEE2E2", text_color="#991B1B", stroke="#FCA5A5", size=11.0, rx=7)
    c.pill(qx + 14, qy + 94, 114, 28, "Arch. Dist.", fill="#FEE2E2", text_color="#991B1B", stroke="#FCA5A5", size=11.0, rx=7)
    c.pill(qx + 138, qy + 94, 106, 28, "BI-RADS", fill="#FEF3C7", text_color="#92400E", stroke="#FBBF24", size=11.0, rx=7)
    c.pill(qx + 254, qy + 94, 104, 28, "Density", fill="#E0F2FE", text_color="#075985", stroke="#7DD3FC", size=11.0, rx=7)

    c.arrow(s5x + s5w / 2, qy + qh, s5x + s5w / 2, Y0 + 238, color="#BE123C", width=2.2, marker="arr-rose")

    # Outputs Box
    ox, oy, ow, oh = s5x + 18, Y0 + 240, s5w - 36, 166
    c.rect(ox, oy, ow, oh, rx=10, fill="#FFFFFF", stroke="#FDA4AF", stroke_w=1.5)
    c.text(ox + ow / 2, oy + 24, "Multi-Task Clinical Predictions", size=12.6, weight="bold", fill="#881337", anchor="middle")

    c.rect(ox + 14, oy + 36, ow - 28, 36, rx=8, fill="#FFF1F2", stroke="#FECDD3", stroke_w=1.2)
    c.text(ox + ow / 2, oy + 59, "Abnormality Findings  (Multi-Label)", size=11.5, weight="bold", fill="#9F1239", anchor="middle")

    c.rect(ox + 14, oy + 80, ow - 28, 36, rx=8, fill="#FFFBEB", stroke="#FDE68A", stroke_w=1.2)
    c.text(ox + ow / 2, oy + 103, "BI-RADS Grade & Patient Risk Score", size=11.5, weight="bold", fill="#92400E", anchor="middle")

    c.rect(ox + 14, oy + 124, ow - 28, 32, rx=8, fill="#F0F9FF", stroke="#BAE6FD", stroke_w=1.2)
    c.text(ox + ow / 2, oy + 145, "Breast Density  (Auxiliary Task)", size=11.2, weight="bold", fill="#075985", anchor="middle")

    # Native XAI Export Pill
    c.pill(s5x + 18, Y0 + 422, s5w - 36, 38, "Native Per-Class Spatial Attention Maps", fill="#CCFBF1", text_color="#115E59", stroke="#0D9488", size=12.0, rx=9)

    # =========================================================================
    # CONNECTORS FROM TOP PIPELINE -> BOTTOM SELLING POINTS
    # =========================================================================
    Y_BOT = 656
    H_BOT = 472

    # Amber dashed arrow: Stage 2 (DINOv3 + LoRA) -> Selling Point 1 (Simpler Training)
    c.path_arrow(
        f"M {s2x+s2w/2:.1f} {Y0+TH:.1f} V {Y_BOT-6:.1f}",
        color="#D97706", width=2.6, dash="7,4", marker="arr-amber",
    )
    c.pill(s2x + s2w / 2 + 14, Y0 + TH + 11, 206, 24, "Why Training Is Simpler", fill="#FFFBEB", text_color="#B45309", stroke="#F59E0B", size=11.0, rx=12)

    # Teal dashed arrows: Stage 4 (AP-Slice) + Stage 5 (Class-Query Maps) -> Selling Point 2 (Explainability)
    c.path_arrow(
        f"M {s4x+s4w/2:.1f} {Y0+TH:.1f} V {Y_BOT-6:.1f}",
        color="#0F766E", width=2.6, dash="7,4", marker="arr-teal",
    )
    c.path_arrow(
        f"M {s5x+s5w/2:.1f} {Y0+TH:.1f} V {Y_BOT-6:.1f}",
        color="#0F766E", width=2.6, dash="7,4", marker="arr-teal",
    )
    c.pill(1418, Y0 + TH + 11, 272, 24, "Attention Maps → Original Image", fill="#F0FDFA", text_color="#0F766E", stroke="#14B8A6", size=11.0, rx=12)

    # =========================================================================
    # TOP HORIZONTAL INTER-STAGE ARROWS
    # =========================================================================
    c.arrow(s1x + s1w + 2, Y0 + 250, s2x - 4, Y0 + 250, color="#334155", width=3.0, marker="arr-slate")
    c.arrow(s2x + s2w + 2, Y0 + 250, s3x - 4, Y0 + 250, color="#4338CA", width=3.0, marker="arr-indigo")
    c.arrow(s3x + s3w + 2, Y0 + 250, s4x - 4, Y0 + 250, color="#0E7490", width=3.0, marker="arr-cyan")
    c.arrow(s4x + s4w + 2, Y0 + 250, s5x - 4, Y0 + 250, color="#6D28D9", width=3.0, marker="arr-purple")

    # =========================================================================
    # BOTTOM BAND: TWO VISUAL KEY SELLING POINTS
    # =========================================================================

    # -------------------------------------------------------------------------
    # SELLING POINT 1 (LEFT): SIMPLER & ACCESSIBLE TRAINING (x=28, w=722)
    # -------------------------------------------------------------------------
    sp1x, sp1w = 28, 722
    c.rect(sp1x, Y_BOT, sp1w, H_BOT, rx=16, fill="#FFFBEB", stroke="#D97706", stroke_w=2.2, shadow=True)
    # Header bar
    c.add(
        f'<path d="M {sp1x+16:.1f} {Y_BOT:.1f} H {sp1x+sp1w-16:.1f} Q {sp1x+sp1w:.1f} {Y_BOT:.1f} {sp1x+sp1w:.1f} {Y_BOT+16:.1f} '
        f'V {Y_BOT+48:.1f} H {sp1x:.1f} V {Y_BOT+16:.1f} Q {sp1x:.1f} {Y_BOT:.1f} {sp1x+16:.1f} {Y_BOT:.1f} Z" fill="#B45309"/>'
    )
    c.pill(sp1x + 16, Y_BOT + 11, 148, 26, "KEY ADVANTAGE 1", fill="#FEF3C7", text_color="#92400E", size=11.2, rx=7)
    c.text(sp1x + 178, Y_BOT + 30, "Simpler & More Accessible Training", size=17.0, weight="bold", fill="#FFFFFF")

    # Visual Pillar 1A: Freeze Pretrained DINOv3 + Tune Tiny LoRA
    p1y = Y_BOT + 64
    c.rect(sp1x + 18, p1y, sp1w - 36, 122, rx=12, fill="#FFFFFF", stroke="#FCD34D", stroke_w=1.5)
    c.text(sp1x + 34, p1y + 25, "1. Lightweight LoRA Adaptation — No Medical Pretraining Needed", size=13.5, weight="bold", fill="#92400E")
    # Visual parameter proportion bar (schematic, zero clutter numbers!)
    bar_x, bar_y, bar_w, bar_h = sp1x + 34, p1y + 40, sp1w - 68, 38
    c.rect(bar_x, bar_y, bar_w * 0.86, bar_h, rx=8, fill="#E2E8F0", stroke="#64748B", stroke_w=1.5)
    c.text(bar_x + bar_w * 0.43, bar_y + 24, "Pretrained DINOv3 Backbone  (Kept Frozen)", size=12.4, weight="bold", fill="#334155", anchor="middle")
    c.rect(bar_x + bar_w * 0.875, bar_y, bar_w * 0.125, bar_h, rx=8, fill="#F59E0B", stroke="#B45309", stroke_w=1.6)
    c.text(bar_x + bar_w * 0.9375, bar_y + 24, "LoRA", size=12.4, weight="bold", fill="#FFFFFF", anchor="middle")
    c.text(sp1x + 34, p1y + 102, "Reuses general visual foundation weights; only compact LoRA adapters & fusion layers update.", size=11.4, fill="#475569")

    # Visual Pillar 1B: Weak Image-Level Supervision (No Expensive Box Annotations)
    p2y = Y_BOT + 200
    c.rect(sp1x + 18, p2y, sp1w - 36, 126, rx=12, fill="#FFFFFF", stroke="#FCD34D", stroke_w=1.5)
    c.text(sp1x + 34, p2y + 25, "2. Weak Supervision Only — No Bounding-Box Labels Needed", size=13.5, weight="bold", fill="#92400E")

    # Left mini illustration: Expensive Box Labels (crossed out) with mini breast silhouette
    lx1, ly1, lw1, lh1 = sp1x + 34, p2y + 40, 295, 70
    c.rect(lx1, ly1, lw1, lh1, rx=9, fill="#FEF2F2", stroke="#FCA5A5", stroke_w=1.4, dash="5,3")
    c.rect(lx1 + 12, ly1 + 9, 40, 52, rx=5, fill="#0F172A", stroke="#334155", stroke_w=1.0)
    c.add(
        f'<path d="M {lx1+13:.1f} {ly1+14:.1f} C {lx1+36:.1f} {ly1+18:.1f}, {lx1+46:.1f} {ly1+28:.1f}, {lx1+46:.1f} {ly1+35:.1f} '
        f'C {lx1+46:.1f} {ly1+42:.1f}, {lx1+36:.1f} {ly1+52:.1f}, {lx1+13:.1f} {ly1+56:.1f} Z" fill="url(#mammo-grad-l)" opacity="0.85"/>'
    )
    c.rect(lx1 + 22, ly1 + 25, 16, 15, rx=1, fill="none", stroke="#EF4444", stroke_w=2.0)
    c.text(lx1 + 64, ly1 + 31, "Manual Lesion BBoxes", size=12.0, weight="bold", fill="#991B1B")
    c.text(lx1 + 64, ly1 + 50, "Not required for training", size=10.6, fill="#B91C1C")
    c.pill(lx1 + lw1 - 36, ly1 + 21, 26, 26, "✕", fill="#DC2626", text_color="#FFFFFF", size=13.0, rx=13)

    # Arrow between them
    c.arrow(lx1 + lw1 + 10, ly1 + 35, lx1 + lw1 + 54, ly1 + 35, color="#D97706", width=2.6, marker="arr-amber")

    # Right mini illustration: Breast-Level Labels Only (check) with glowing attention dot on breast silhouette
    lx2, ly2, lw2, lh2 = lx1 + lw1 + 64, p2y + 40, 295, 70
    c.rect(lx2, ly2, lw2, lh2, rx=9, fill="#ECFDF5", stroke="#34D399", stroke_w=1.6)
    c.rect(lx2 + 12, ly2 + 9, 40, 52, rx=5, fill="#0F172A", stroke="#334155", stroke_w=1.0)
    c.add(
        f'<path d="M {lx2+13:.1f} {ly2+14:.1f} C {lx2+36:.1f} {ly2+18:.1f}, {lx2+46:.1f} {ly2+28:.1f}, {lx2+46:.1f} {ly2+35:.1f} '
        f'C {lx2+46:.1f} {ly2+42:.1f}, {lx2+36:.1f} {ly2+52:.1f}, {lx2+13:.1f} {ly2+56:.1f} Z" fill="url(#mammo-grad-l)" opacity="0.85"/>'
    )
    c.add(f'<circle cx="{lx2+30:.1f}" cy="{ly2+33:.1f}" r="9" fill="#F59E0B" opacity="0.55"/>')
    c.add(f'<circle cx="{lx2+30:.1f}" cy="{ly2+33:.1f}" r="4.5" fill="#EF4444" opacity="0.92"/>')
    c.text(lx2 + 64, ly2 + 31, "Breast-Level Labels Only", size=12.0, weight="bold", fill="#065F46")
    c.text(lx2 + 64, ly2 + 50, "Still learns lesion localization", size=10.6, fill="#047857")
    c.pill(lx2 + lw2 - 36, ly2 + 21, 26, 26, "✓", fill="#059669", text_color="#FFFFFF", size=13.5, rx=13)

    # Visual Pillar 1C: 2-Stage Stepped Training
    p3y = Y_BOT + 340
    c.rect(sp1x + 18, p3y, sp1w - 36, 114, rx=12, fill="#FFFFFF", stroke="#FCD34D", stroke_w=1.5)
    c.text(sp1x + 34, p3y + 25, "3. Stable 2-Stage Stepped Training — Single-GPU Friendly", size=13.5, weight="bold", fill="#92400E")

    # Two-step visual flow (matching exact symmetry with Pillar 1B)
    st1x, st1y, stw, sth = sp1x + 34, p3y + 40, 295, 56
    c.rect(st1x, st1y, stw, sth, rx=9, fill="#F1F5F9", stroke="#64748B", stroke_w=1.5)
    c.pill(st1x + 10, st1y + 16, 72, 24, "Stage 1", fill="#334155", text_color="#FFFFFF", size=11.0, rx=6)
    c.text(st1x + 94, st1y + 25, "Freeze Backbone", size=12.0, weight="bold", fill="#1E293B")
    c.text(st1x + 94, st1y + 44, "Warm up Fusion & Query Head", size=10.5, fill="#475569")

    c.arrow(st1x + stw + 10, st1y + 28, st1x + stw + 54, st1y + 28, color="#D97706", width=2.6, marker="arr-amber")

    st2x = st1x + stw + 64
    c.rect(st2x, st1y, 295, sth, rx=9, fill="#FEF3C7", stroke="#D97706", stroke_w=1.6)
    c.pill(st2x + 10, st1y + 16, 72, 24, "Stage 2", fill="#D97706", text_color="#FFFFFF", size=11.0, rx=6)
    c.text(st2x + 94, st1y + 25, "Unfreeze LoRA Layers", size=12.0, weight="bold", fill="#92400E")
    c.text(st2x + 94, st1y + 44, "Gentle end-to-end refinement", size=10.5, fill="#78350F")

    # -------------------------------------------------------------------------
    # SELLING POINT 2 (RIGHT): BUILT-IN EXPLAINABILITY + REAL HEATMAP EXAMPLES
    # (x=774, w=1198)
    # -------------------------------------------------------------------------
    sp2x, sp2w = 774, 1198
    c.rect(sp2x, Y_BOT, sp2w, H_BOT, rx=16, fill="#F0FDFA", stroke="#0F766E", stroke_w=2.2, shadow=True)
    c.add(
        f'<path d="M {sp2x+16:.1f} {Y_BOT:.1f} H {sp2x+sp2w-16:.1f} Q {sp2x+sp2w:.1f} {Y_BOT:.1f} {sp2x+sp2w:.1f} {Y_BOT+16:.1f} '
        f'V {Y_BOT+48:.1f} H {sp2x:.1f} V {Y_BOT+16:.1f} Q {sp2x:.1f} {Y_BOT:.1f} {sp2x+16:.1f} {Y_BOT:.1f} Z" fill="#115E59"/>'
    )
    c.pill(sp2x + 16, Y_BOT + 11, 148, 26, "KEY ADVANTAGE 2", fill="#CCFBF1", text_color="#115E59", size=11.2, rx=7)
    c.text(sp2x + 178, Y_BOT + 30, "Built-In Clinical Explainability  —  Real Blind Test Examples", size=17.0, weight="bold", fill="#FFFFFF")

    # 2 Curated Dual-View Real Test Cases (4 LARGE crystal-clear unmodified mammograms!)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        cases = [
            {
                "badge": "Example A  •  Cross-View Lesion Agreement",
                "badge_bg": "#059669",
                "caption": "Left Breast Mass  —  Both CC & MLO lock onto the exact tumor region",
                "v1": "L-CC",
                "v2": "L-MLO",
                "img1": crop_panel_to_b64(HEATMAP_DIR / "heatmap_06_0910d926.png", "L_CC", tmp),
                "img2": crop_panel_to_b64(HEATMAP_DIR / "heatmap_06_0910d926.png", "L_MLO", tmp),
            },
            {
                "badge": "Example B  •  AP-Slice Alignment & Inverse Mapping",
                "badge_bg": "#0284C7",
                "caption": "Right Breast Mass & Asymmetry  —  Un-flipped back to native coordinates",
                "v1": "R-CC",
                "v2": "R-MLO",
                "img1": crop_panel_to_b64(HEATMAP_DIR / "heatmap_10_0f19f51d.png", "R_CC", tmp),
                "img2": crop_panel_to_b64(HEATMAP_DIR / "heatmap_10_0f19f51d.png", "R_MLO", tmp),
            },
        ]

        card_w = 570
        card_h = 344
        card_gap = 22
        cx0 = sp2x + 18
        cy0 = Y_BOT + 62

        for idx, cs in enumerate(cases):
            cx = cx0 + idx * (card_w + card_gap)
            c.rect(cx, cy0, card_w, card_h, rx=12, fill="#0B1120", stroke="#334155", stroke_w=1.6, shadow=True)

            # Clean card header
            c.pill(cx + 14, cy0 + 9, 344, 22, cs["badge"], fill=cs["badge_bg"], text_color="#FFFFFF", size=11.2, rx=6)
            c.text(cx + 16, cy0 + 44, cs["caption"], size=11.2, fill="#E2E8F0")

            # Larger unmodified real mammogram panels (exact 493:822 = 0.60 aspect ratio)
            img_h = 268
            img_w = 161
            iy = cy0 + 52
            ix1 = cx + 48
            ix2 = cx + card_w - 48 - img_w

            c.add(
                f'<image x="{ix1:.1f}" y="{iy:.1f}" width="{img_w:.1f}" height="{img_h:.1f}" '
                f'preserveAspectRatio="xMidYMid meet" href="{cs["img1"]}"/>'
            )
            c.rect(ix1, iy, img_w, img_h, rx=2, fill="none", stroke="#475569", stroke_w=1.2)

            c.add(
                f'<image x="{ix2:.1f}" y="{iy:.1f}" width="{img_w:.1f}" height="{img_h:.1f}" '
                f'preserveAspectRatio="xMidYMid meet" href="{cs["img2"]}"/>'
            )
            c.rect(ix2, iy, img_w, img_h, rx=2, fill="none", stroke="#475569", stroke_w=1.2)

            # Center AP-Correspondence connector linking CC and MLO
            mid_x = (ix1 + img_w + ix2) / 2.0
            mid_y = iy + img_h / 2.0
            c.add(f'<line x1="{ix1+img_w+8:.1f}" y1="{mid_y:.1f}" x2="{ix2-8:.1f}" y2="{mid_y:.1f}" stroke="#5EEAD4" stroke-width="2.0" stroke-dasharray="4,3"/>')
            c.pill(mid_x - 40, mid_y - 14, 80, 28, "CC ↔ MLO", fill="#0F766E", text_color="#CCFBF1", stroke="#5EEAD4", size=10.8, rx=14)

            # Clean view labels underneath
            c.text(ix1 + img_w / 2, cy0 + card_h - 8, cs["v1"], size=11.8, weight="bold", fill="#F8FAFC", anchor="middle")
            c.text(ix2 + img_w / 2, cy0 + card_h - 8, cs["v2"], size=11.8, weight="bold", fill="#F8FAFC", anchor="middle")

    # Compact Clean Bottom Legend Strip inside Selling Point 2
    ly_leg = Y_BOT + 416
    c.rect(sp2x + 18, ly_leg, sp2w - 36, 42, rx=10, fill="#FFFFFF", stroke="#99F6E4", stroke_w=1.4)

    c.text(sp2x + 36, ly_leg + 26, "Model Attention:", size=12.0, weight="bold", fill="#1E293B")
    c.text(sp2x + 150, ly_leg + 25, "Low", size=10.8, fill="#475569")
    c.rect(sp2x + 180, ly_leg + 13, 190, 16, rx=4, fill="url(#jet-bar)", stroke="#64748B", stroke_w=0.9)
    c.text(sp2x + 378, ly_leg + 25, "High", size=10.8, weight="bold", fill="#991B1B")

    c.rect(sp2x + 448, ly_leg + 10, 30, 22, rx=3, fill="#0B1120", stroke="#22C55E", stroke_w=2.8)
    c.text(sp2x + 490, ly_leg + 25, "Radiologist Ground-Truth Box  (Used ONLY for Visual Audit — Never Seen During Training)", size=11.8, weight="bold", fill="#15803D")

    svg_path = OUT_DIR / "pipeline_dinov3_lora_xai.svg"
    png_path = OUT_DIR / "pipeline_dinov3_lora_xai.png"
    pdf_path = OUT_DIR / "pipeline_dinov3_lora_xai.pdf"

    svg_path.write_text(c.render(), encoding="utf-8")

    subprocess.run(
        ["rsvg-convert", "--zoom=2", "--format=png", "-o", str(png_path), str(svg_path)],
        check=True,
    )
    subprocess.run(
        ["rsvg-convert", "--format=pdf", "-o", str(pdf_path), str(svg_path)],
        check=True,
    )
    print(f"Wrote:\n  SVG: {svg_path}\n  PNG: {png_path}\n  PDF: {pdf_path}")
    return png_path


if __name__ == "__main__":
    build_diagram()
