"""Dataset ingestion, orientation/bbox audit, and optional tar sharding for VinDr-Mammo.

Steps:
1. Downloads `shantanughosh/vindr-mammogram-dataset-dicom-to-png` via `kagglehub`
   (or reads an existing local directory via `--local-png-dir`).
2. Audits image dimensions, modes, laterality chest-wall orientation, and bbox alignment.
3. Renders sample bbox overlay sanity images for visual verification.
4. Optionally packs all PNGs into uncompressed `.tar` shards grouped by `patient_id`
   and uploads to remote storage via `rclone` (when `--remote-dest` is provided).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tarfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw


def _find_all_pngs(root_dir: Path) -> dict[str, Path]:
    """Map image_id (basename, e.g. xxx.png) -> absolute Path."""
    mapping: dict[str, Path] = {}
    duplicates = 0
    for p in root_dir.rglob("*.png"):
        name = p.name
        if name in mapping:
            duplicates += 1
        mapping[name] = p
    print(f"[scan] Found {len(mapping)} unique PNGs under {root_dir} (duplicates={duplicates})")
    return mapping


def _inspect_single_image(args: tuple[str, Path, str, str]) -> dict[str, Any]:
    iid, path, lat, view = args
    with Image.open(path) as im:
        w, h = im.size
        mode = im.mode
        arr = np.asarray(im)
        if arr.ndim == 3:
            gray = arr.mean(axis=-1)
        else:
            gray = arr
        # Chest-wall side heuristic: compare mean pixel intensity of left 25% vs right 25%
        q = max(1, w // 4)
        left_mean = float(gray[:, :q].mean())
        right_mean = float(gray[:, -q:].mean())
        chest_side = "LEFT" if left_mean >= right_mean else "RIGHT"
    return {
        "image_id": iid,
        "laterality": lat,
        "view": view,
        "width": w,
        "height": h,
        "mode": mode,
        "left_mean": round(left_mean, 2),
        "right_mean": round(right_mean, 2),
        "chest_side": chest_side,
    }


def _render_bbox_samples(
    exams: list[dict[str, Any]],
    png_map: dict[str, Path],
    out_dir: Path,
    max_samples: int = 8,
) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    # Pick diverse exams that have bboxes on both L and R or Mass & Calcification
    candidates = []
    for e in exams:
        if not e["has_all_4_views"]:
            continue
        for vkey, v in e["views"].items():
            if v["bboxes"] and v["image_id"] in png_map:
                candidates.append((e["patient_id"], vkey, v))
    # Prefer balanced L/R and CC/MLO samples
    picked = []
    seen_vkey_cnt: Counter[str] = Counter()
    for pid, vkey, v in candidates:
        if seen_vkey_cnt[vkey] < max(2, max_samples // 4):
            picked.append((pid, vkey, v))
            seen_vkey_cnt[vkey] += 1
        if len(picked) >= max_samples:
            break

    for idx, (pid, vkey, v) in enumerate(picked):
        p = png_map[v["image_id"]]
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            draw = ImageDraw.Draw(rgb)
            for box in v["bboxes"]:
                draw.rectangle(
                    [box["xmin"], box["ymin"], box["xmax"], box["ymax"]],
                    outline=(255, 60, 60),
                    width=5,
                )
                label = ",".join(box["core_classes"] or box["categories"])
                draw.text((box["xmin"] + 4, max(0, box["ymin"] - 18)), label, fill=(255, 220, 60))
            out_file = out_dir / f"sample_{idx:02d}_{vkey}_{pid[:8]}.jpg"
            # Save reasonably sized preview JPEG for fast inspection
            rgb.thumbnail((900, 1500))
            rgb.save(out_file, quality=88)
            saved.append(out_file.name)
    return saved


def _shard_id_for_patient(patient_id: str, num_shards: int) -> int:
    digest = hashlib.md5(patient_id.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % num_shards


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("data/exam_manifest.json"))
    parser.add_argument("--local-png-dir", type=Path, default=None, help="Skip kagglehub download and read existing PNGs from this directory")
    parser.add_argument("--work-dir", type=Path, default=Path("data/vindr_prep"))
    parser.add_argument("--rclone-config", type=Path, default=None)
    parser.add_argument("--remote-dest", type=str, default=None, help="Optional rclone remote destination (e.g. gdrive:mammo/data)")
    parser.add_argument("--num-shards", type=int, default=4)
    parser.add_argument("--audit-sample-size", type=int, default=600)
    parser.add_argument("--skip-shards", action="store_true", help="Skip packing .tar shards")
    parser.add_argument("--skip-upload", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    args.work_dir.mkdir(parents=True, exist_ok=True)

    with args.manifest.open("r", encoding="utf-8") as f:
        manifest = json.load(f)
    exams = manifest["exams"]

    # 1. Download via kagglehub or use local directory
    if args.local_png_dir is not None:
        dl_path = args.local_png_dir
        print(f"[step 1/5] Using local PNG directory: {dl_path}")
    else:
        print("[step 1/5] Downloading shantanughosh/vindr-mammogram-dataset-dicom-to-png via kagglehub...")
        import kagglehub

        dl_path = Path(kagglehub.dataset_download("shantanughosh/vindr-mammogram-dataset-dicom-to-png"))
        print(f"[step 1/5] Downloaded to {dl_path} in {time.time() - t0:.1f}s")

    # Also record top-level directory listing for diagnostics
    top_entries = sorted(p.name for p in dl_path.iterdir())
    print(f"[scan] Top-level entries: {top_entries[:20]}")

    png_map = _find_all_pngs(dl_path)

    # 2. Verify coverage against manifest
    print("[step 2/5] Verifying 100% image coverage against exam_manifest.json...")
    expected_images: list[tuple[str, str, str, str]] = []  # (pid, iid, lat, view)
    missing_images: list[str] = []
    for e in exams:
        pid = e["patient_id"]
        for vkey, v in e["views"].items():
            iid = v["image_id"]
            if iid not in png_map:
                missing_images.append(iid)
            else:
                expected_images.append((pid, iid, v["laterality"], v["view"]))

    # Also check if dataset has any extra images not in deduplicated views (e.g. duplicate L-CC of incomplete patient)
    print(
        f"[coverage] Matched={len(expected_images)} | Missing={len(missing_images)} | Total PNGs on disk={len(png_map)}"
    )
    if missing_images:
        print(f"[WARNING] First 10 missing image_ids: {missing_images[:10]}")

    # 3. Audit dimensions, modes, and chest-wall orientation
    print(f"[step 3/5] Auditing {args.audit_sample_size} stratified images for size/mode/orientation...")
    step = max(1, len(expected_images) // args.audit_sample_size)
    sample_tasks = [
        (iid, png_map[iid], lat, view) for (_, iid, lat, view) in expected_images[::step]
    ][: args.audit_sample_size]

    with ThreadPoolExecutor(max_workers=8) as ex:
        audit_rows = list(ex.map(_inspect_single_image, sample_tasks))

    size_counts = Counter((r["height"], r["width"]) for r in audit_rows)
    mode_counts = Counter(r["mode"] for r in audit_rows)
    orient_by_view = defaultdict(Counter)
    for r in audit_rows:
        orient_by_view[f"{r['laterality']}_{r['view']}"][r["chest_side"]] += 1

    # Render bbox sanity overlays
    sample_dir = args.work_dir / "audit_samples"
    saved_samples = _render_bbox_samples(exams, png_map, sample_dir, max_samples=8)

    audit_report = {
        "download_path": str(dl_path),
        "top_entries": top_entries[:30],
        "total_pngs_found": len(png_map),
        "manifest_matched_images": len(expected_images),
        "manifest_missing_images": len(missing_images),
        "missing_examples": missing_images[:20],
        "sampled_count": len(audit_rows),
        "size_hw_counts": {f"{h}x{w}": c for (h, w), c in size_counts.items()},
        "mode_counts": dict(mode_counts),
        "chest_wall_side_by_view": {k: dict(v) for k, v in sorted(orient_by_view.items())},
        "rendered_bbox_samples": saved_samples,
    }
    audit_path = args.work_dir / "audit_report.json"
    with audit_path.open("w", encoding="utf-8") as f:
        json.dump(audit_report, f, indent=2)
    print("[audit] Report:\n" + json.dumps(audit_report, indent=2))

    # 4. Optionally pack all manifest images into N uncompressed tar shards grouped by patient_id
    if not args.skip_shards:
        print(f"[step 4/5] Packing {len(expected_images)} PNGs into {args.num_shards} uncompressed .tar shards...")
        shards_dir = args.work_dir / "shards"
        shards_dir.mkdir(parents=True, exist_ok=True)

        shard_buckets: dict[int, list[tuple[str, Path]]] = defaultdict(list)
        shard_index: dict[str, str] = {}
        seen_iid: set[str] = set()
        for pid, iid, _, _ in expected_images:
            if iid in seen_iid:
                continue
            seen_iid.add(iid)
            sid = _shard_id_for_patient(pid, args.num_shards)
            shard_name = f"vindr_png_shard_{sid:02d}.tar"
            shard_buckets[sid].append((iid, png_map[iid]))
            shard_index[iid] = shard_name

        shard_stats: dict[str, dict[str, Any]] = {}
        t_pack = time.time()
        for sid in range(args.num_shards):
            shard_name = f"vindr_png_shard_{sid:02d}.tar"
            shard_path = shards_dir / shard_name
            items = shard_buckets[sid]
            with tarfile.open(shard_path, "w") as tf:
                for iid, fpath in items:
                    tf.add(fpath, arcname=iid)
            size_mb = shard_path.stat().st_size / (1024 * 1024)
            shard_stats[shard_name] = {"num_files": len(items), "size_mb": round(size_mb, 2)}
            print(f"  -> {shard_name}: {len(items)} PNGs, {size_mb:.1f} MB")
        print(f"[step 4/5] Sharding completed in {time.time() - t_pack:.1f}s")

        shard_index_path = args.work_dir / "shard_index.json"
        with shard_index_path.open("w", encoding="utf-8") as f:
            json.dump({"shards": shard_stats, "image_to_shard": shard_index}, f)

        # Copy manifest alongside metadata
        manifest_copy = args.work_dir / "exam_manifest.json"
        manifest_copy.write_bytes(args.manifest.read_bytes())

    # 5. Optional upload to remote storage via rclone
    if not args.skip_upload and args.remote_dest:
        print(f"[step 5/5] Uploading shards and metadata to {args.remote_dest} via rclone...")
        t_up = time.time()
        cmd = [
            "rclone",
            "copy",
            str(args.work_dir),
            args.remote_dest,
            "--transfers",
            "8",
            "--checkers",
            "8",
            "--drive-chunk-size",
            "128M",
            "--stats",
            "15s",
            "--stats-one-line",
            "-v",
        ]
        if args.rclone_config is not None:
            cmd.extend(["--config", str(args.rclone_config)])
        subprocess.run(cmd, check=True)
        print(f"[step 5/5] Upload completed in {time.time() - t_up:.1f}s")

    print(f"[DONE] Total elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
