"""Aggregate test_metrics.json across runs into a clean Markdown comparison table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


COLUMNS = [
    ("primary_score", "Primary"),
    ("auc_core4_mean", "Core4 AUC"),
    ("auc_Any_Abnormality", "AnyAbn AUC"),
    ("auc_Mass", "Mass"),
    ("auc_Suspicious_Calcification", "Calc"),
    ("auc_Asymmetry_All", "Asym"),
    ("auc_Architectural_Distortion", "ArchDist"),
    ("auc_breast_birads4", "BI-RADS>=4"),
    ("auc_density_macro", "Density"),
    ("loc_pg_any", "PG"),
    ("loc_ebpg_any", "EBPG"),
    ("loc_cross_view_pg", "CV-PG"),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, default=None)
    args = parser.parse_args()

    files = sorted(args.runs_dir.glob("*/test_metrics.json"))
    if not files:
        print(f"No test_metrics.json found under {args.runs_dir}")
        return

    header = "| Experiment | Trainable (M) | " + " | ".join(lbl for _, lbl in COLUMNS) + " |"
    sep = "| :--- | :---: | " + " | ".join(":---:" for _ in COLUMNS) + " |"
    lines = [header, sep]

    for fp in files:
        data = json.loads(fp.read_text(encoding="utf-8"))
        m = data.get("test_metrics", {})
        row = [data.get("exp_name", fp.parent.name), f"{data.get('trainable_params_m', 0):.2f}"]
        for key, _ in COLUMNS:
            val = m.get(key)
            row.append(f"{val:.4f}" if isinstance(val, (int, float)) and val == val else "-")
        lines.append("| " + " | ".join(row) + " |")

    table = "\n".join(lines) + "\n"
    print(table)
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(table, encoding="utf-8")
        print(f"Saved summary table to {args.out_md}")


if __name__ == "__main__":
    main()
