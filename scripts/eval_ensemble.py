"""Zero-retraining multi-model ensemble evaluator (classification + weakly-supervised localization).

Strictly leakage-free protocol:
  - Evaluates each saved `best.pt` on both Val Fold 0 (1,000 exams) and locked Blind Test (1,000 exams).
  - Caches per-model logits, probabilities, and (48x28) activation maps on disk & Google Drive.
  - Reports 4 ensemble strategies for every model combination:
      1. `prob_avg`    : Equal-weight probability average (0 hyperparameters)
      2. `logit_avg`   : Equal-weight logit average (0 hyperparameters)
      3. `val_global`  : Single simplex weight vector tuned strictly on Val Fold 0 `primary_score`
      4. `val_pertask` : Per-task simplex weight vector tuned strictly on Val Fold 0 AUROC
  - Evaluates ensembled spatial activation maps (PG, EBPG, IoU@0.10, IoU@0.25, Class-PG, Class-EBPG)
    and renders blind-test heatmap panels for the same 12 positive test patients.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.special import expit, softmax
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
import yaml

from src.data.dataset import VIEW_ORDER, VinDr4ViewDataset, exam_collate_fn
from src.data.manifest import CORE_TARGETS
from src.evaluation.explainability import (
    evaluate_batch_localization,
    render_exam_heatmap_panel,
)
from src.evaluation.metrics import compute_all_metrics
from src.models.full_model import build_model


def _rclone_copy(src: str, dst: str, rclone_conf: Path | None, includes: list[str] | None = None) -> bool:
    if not rclone_conf or not rclone_conf.exists():
        return False
    cmd = ["rclone", "copy", src, dst, "--config", str(rclone_conf), "--transfers", "4"]
    for inc in includes or []:
        cmd.extend(["--include", inc])
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if res.returncode != 0:
        print(f"[rclone][WARN] copy {src} -> {dst}: {res.stderr.decode(errors='ignore')[:250]}", flush=True)
        return False
    return True


def _ensure_mammo_fm_weights(ckpt_target: Path) -> None:
    if ckpt_target.exists():
        return
    ckpt_target.parent.mkdir(parents=True, exist_ok=True)
    print(f"[mammo-fm] Downloading batmanLab/Mammo-FM -> {ckpt_target}...", flush=True)
    from huggingface_hub import hf_hub_download

    dl = hf_hub_download(
        repo_id="batmanLab/Mammo-FM",
        filename="Mammo-FM_BatmanlabTrained_CLIP.tar",
        token=os.environ.get("HF_TOKEN"),
    )
    shutil.copy2(dl, ckpt_target)


def _select_amp_dtype(device: torch.device) -> tuple[bool, torch.dtype]:
    if device.type != "cuda":
        return False, torch.float32
    if torch.cuda.is_bf16_supported():
        return True, torch.bfloat16
    return True, torch.float16


@torch.no_grad()
def _run_split_inference(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    collect_amaps: bool = False,
) -> tuple[dict[str, np.ndarray], np.ndarray | None]:
    model.eval()
    f_logits, f_probs, f_targs = [], [], []
    b_logits, b_probs, b_targs = [], [], []
    s_logits, s_probs, s_targs = [], [], []
    d_logits, d_probs, d_targs = [], [], []
    pids: list[str] = []
    amaps_list: list[np.ndarray] = []

    for batch in loader:
        images = batch["images"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(images, return_explain=collect_amaps)

        fl = out["finding_logits"].float().cpu().numpy()
        bl = out["birads_logits"].float().cpu().numpy()
        sl = out["suspicious_logit"].float().cpu().numpy()
        dl = out["density_logits"].float().cpu().numpy()

        f_logits.append(fl)
        f_probs.append(expit(fl))
        f_targs.append(batch["breast_targets"].numpy())

        b_logits.append(bl)
        b_probs.append(softmax(bl, axis=-1))
        b_targs.append(batch["breast_birads"].numpy())

        s_logits.append(sl)
        s_probs.append(expit(sl))
        s_targs.append(batch["breast_suspicious"].numpy())

        d_logits.append(dl)
        d_probs.append(softmax(dl, axis=-1))
        d_targs.append(batch["breast_density"].numpy())

        pids.extend(batch["patient_id"])

        if collect_amaps and "activation_maps" in out:
            amaps_list.append(out["activation_maps"].float().cpu().numpy().astype(np.float16))

    preds = {
        "patient_ids": np.array(pids),
        "finding_logits": np.concatenate(f_logits, axis=0).astype(np.float32),
        "finding_probs": np.concatenate(f_probs, axis=0).astype(np.float32),
        "finding_targets": np.concatenate(f_targs, axis=0).astype(np.float32),
        "birads_logits": np.concatenate(b_logits, axis=0).astype(np.float32),
        "birads_probs": np.concatenate(b_probs, axis=0).astype(np.float32),
        "birads_targets": np.concatenate(b_targs, axis=0).astype(np.int64),
        "suspicious_logits": np.concatenate(s_logits, axis=0).astype(np.float32),
        "suspicious_probs": np.concatenate(s_probs, axis=0).astype(np.float32),
        "suspicious_targets": np.concatenate(s_targs, axis=0).astype(np.float32),
        "density_logits": np.concatenate(d_logits, axis=0).astype(np.float32),
        "density_probs": np.concatenate(d_probs, axis=0).astype(np.float32),
        "density_targets": np.concatenate(d_targs, axis=0).astype(np.int64),
    }
    amaps = np.concatenate(amaps_list, axis=0) if amaps_list else None
    return preds, amaps


def _load_or_cache_model(
    exp_name: str,
    runs_root: Path,
    cache_dir: Path,
    remote_root: str | None,
    rclone_conf: Path | None,
    manifest_path: Path,
    image_dir: Path,
    device: torch.device,
    batch_size: int = 4,
    num_workers: int = 6,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]:
    mcache = cache_dir / exp_name
    mcache.mkdir(parents=True, exist_ok=True)
    val_p = mcache / "val_preds.npz"
    test_p = mcache / "test_preds.npz"
    amap_p = mcache / "test_amaps.npz"

    # Try pulling cached predictions from Drive first
    if not (val_p.exists() and test_p.exists() and amap_p.exists()) and remote_root:
        _rclone_copy(f"{remote_root}/runs/ensemble_cache/{exp_name}", str(mcache), rclone_conf)

    if val_p.exists() and test_p.exists() and amap_p.exists():
        print(f"[cache] Reusing cached predictions for {exp_name}", flush=True)
        vp = dict(np.load(val_p, allow_pickle=False))
        tp = dict(np.load(test_p, allow_pickle=False))
        am = np.load(amap_p, allow_pickle=False)["activation_maps"]
        return vp, tp, am

    # Pull best.pt and resolved_config.yaml if missing locally
    run_dir = runs_root / exp_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "best.pt"
    cfg_path = run_dir / "resolved_config.yaml"
    if not (ckpt_path.exists() and cfg_path.exists()) and remote_root:
        print(f"[pull] Fetching {exp_name}/best.pt & resolved_config.yaml from remote...", flush=True)
        _rclone_copy(
            f"{remote_root}/runs/{exp_name}",
            str(run_dir),
            rclone_conf,
            includes=["best.pt", "resolved_config.yaml"],
        )
    if not cfg_path.exists():
        fallback_cfg = Path(__file__).resolve().parents[1] / "configs" / f"{exp_name}.yaml"
        if fallback_cfg.exists():
            cfg_path = fallback_cfg

    assert ckpt_path.exists(), f"Missing checkpoint {ckpt_path}"
    assert cfg_path.exists(), f"Missing config {cfg_path}"

    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if cfg.get("backbone", {}).get("type") == "mammo_fm":
        _ensure_mammo_fm_weights(
            Path(cfg["backbone"].get("checkpoint_path", "pretrained/mammo_fm_clip.tar"))
        )

    t0 = time.time()
    print(f"[infer] Loading {exp_name} ({cfg['data']['img_h']}x{cfg['data']['img_w']})...", flush=True)
    model = build_model(cfg).to(device)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("model", ckpt.get("model_state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(sd, strict=True)

    dcfg = cfg["data"]
    img_size = (int(dcfg["img_h"]), int(dcfg["img_w"]))
    val_fold = int(dcfg.get("val_fold", 0))
    flip_mode = str(dcfg.get("flip_mode", "R"))

    val_ds = VinDr4ViewDataset(
        manifest_path=manifest_path,
        image_dir=image_dir,
        split="training",
        folds=[val_fold],
        img_size=img_size,
        is_train=False,
        flip_mode=flip_mode,
    )
    test_ds = VinDr4ViewDataset(
        manifest_path=manifest_path,
        image_dir=image_dir,
        split="test",
        folds=None,
        img_size=img_size,
        is_train=False,
        flip_mode=flip_mode,
    )
    eff_bs = min(batch_size, 2) if img_size[0] >= 1200 else batch_size
    val_loader = DataLoader(
        val_ds, batch_size=eff_bs, shuffle=False, num_workers=num_workers,
        pin_memory=(device.type == "cuda"), collate_fn=exam_collate_fn,
    )
    test_loader = DataLoader(
        test_ds, batch_size=eff_bs, shuffle=False, num_workers=num_workers,
        pin_memory=(device.type == "cuda"), collate_fn=exam_collate_fn,
    )

    use_amp, amp_dtype = _select_amp_dtype(device)
    val_preds, _ = _run_split_inference(model, val_loader, device, use_amp, amp_dtype, collect_amaps=False)
    test_preds, test_amaps = _run_split_inference(model, test_loader, device, use_amp, amp_dtype, collect_amaps=True)
    assert test_amaps is not None

    np.savez_compressed(val_p, **val_preds)
    np.savez_compressed(test_p, **test_preds)
    np.savez_compressed(amap_p, patient_ids=test_preds["patient_ids"], activation_maps=test_amaps)

    # Verify exact single-model metrics match
    tm = compute_all_metrics(
        test_preds["finding_probs"], test_preds["finding_targets"],
        test_preds["birads_probs"], test_preds["birads_targets"],
        test_preds["suspicious_probs"], test_preds["suspicious_targets"],
        test_preds["density_probs"], test_preds["density_targets"],
    )
    print(
        f"[infer] {exp_name} done in {time.time() - t0:.1f}s | "
        f"test primary={tm['primary_score']:.4f} core4={tm['auc_core4_mean']:.4f} "
        f"any={tm['auc_Any_Abnormality']:.4f} b4={tm['auc_breast_birads4']:.4f} "
        f"calc={tm['auc_Suspicious_Calcification']:.4f} mass={tm['auc_Mass']:.4f}",
        flush=True,
    )

    if remote_root:
        _rclone_copy(str(mcache), f"{remote_root}/runs/ensemble_cache/{exp_name}", rclone_conf)

    del model, ckpt
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return val_preds, test_preds, test_amaps


def _load_test_bbox_metadata(manifest_path: Path, flip_mode: str = "R") -> dict[str, Any]:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    orig_h = float(data.get("resized_height", 1520))
    orig_w = float(data.get("resized_width", 912))
    exams = [e for e in data["exams"] if e["has_all_4_views"] and e["split"] == "test"]

    pids, all_bboxes, all_iids, all_flipped = [], [], [], []
    for exam in exams:
        pids.append(exam["patient_id"])
        eb, ei, ef = [], [], []
        for vkey in VIEW_ORDER:
            vm = exam["views"][vkey]
            do_flip = (flip_mode == "R" and vm["laterality"] == "R")
            ei.append(vm["image_id"])
            ef.append(do_flip)
            vboxes = []
            for b in vm["bboxes"]:
                x1, y1 = b["xmin"] / orig_w, b["ymin"] / orig_h
                x2, y2 = b["xmax"] / orig_w, b["ymax"] / orig_h
                if do_flip:
                    x1, x2 = 1.0 - x2, 1.0 - x1
                vboxes.append({
                    "xmin": float(max(0.0, min(1.0, x1))),
                    "ymin": float(max(0.0, min(1.0, y1))),
                    "xmax": float(max(0.0, min(1.0, x2))),
                    "ymax": float(max(0.0, min(1.0, y2))),
                    "core_classes": b["core_classes"],
                })
            eb.append(vboxes)
        all_bboxes.append(eb)
        all_iids.append(ei)
        all_flipped.append(ef)
    return {
        "patient_ids": np.array(pids),
        "bboxes": all_bboxes,
        "image_ids": all_iids,
        "flipped": all_flipped,
    }


def _simplex_grid(n_models: int, step_int: int) -> list[np.ndarray]:
    """Generate convex weight vectors summing to 1 with granularity 1/step_int."""
    weights: list[np.ndarray] = []

    def _rec(rem: int, k: int, cur: list[int]) -> None:
        if k == 1:
            weights.append(np.array(cur + [rem], dtype=np.float32) / float(step_int))
            return
        for v in range(rem + 1):
            _rec(rem - v, k - 1, cur + [v])

    _rec(step_int, n_models, [])
    return weights


def _combine_predictions(
    preds_list: list[dict[str, np.ndarray]],
    weights: np.ndarray,
    space: str = "prob",  # "prob" | "logit"
) -> dict[str, np.ndarray]:
    ref = preds_list[0]
    if space == "prob":
        fp = sum(w * p["finding_probs"] for w, p in zip(weights, preds_list))
        bp = sum(w * p["birads_probs"] for w, p in zip(weights, preds_list))
        sp = sum(w * p["suspicious_probs"] for w, p in zip(weights, preds_list))
        dp = sum(w * p["density_probs"] for w, p in zip(weights, preds_list))
    elif space == "logit":
        fp = expit(sum(w * p["finding_logits"] for w, p in zip(weights, preds_list)))
        bp = softmax(sum(w * p["birads_logits"] for w, p in zip(weights, preds_list)), axis=-1)
        sp = expit(sum(w * p["suspicious_logits"] for w, p in zip(weights, preds_list)))
        dp = softmax(sum(w * p["density_logits"] for w, p in zip(weights, preds_list)), axis=-1)
    else:
        raise ValueError(space)
    return {
        "finding_probs": fp,
        "finding_targets": ref["finding_targets"],
        "birads_probs": bp,
        "birads_targets": ref["birads_targets"],
        "suspicious_probs": sp,
        "suspicious_targets": ref["suspicious_targets"],
        "density_probs": dp,
        "density_targets": ref["density_targets"],
    }


def _eval_pred_dict(pd: dict[str, np.ndarray]) -> dict[str, float]:
    return compute_all_metrics(
        pd["finding_probs"], pd["finding_targets"],
        pd["birads_probs"], pd["birads_targets"],
        pd["suspicious_probs"], pd["suspicious_targets"],
        pd["density_probs"], pd["density_targets"],
    )


def _normalize_amaps_batch(amaps: np.ndarray) -> np.ndarray:
    """Min-max normalize each (48, 28) spatial activation map to [0, 1]."""
    a = amaps.astype(np.float32)
    mn = a.min(axis=(-2, -1), keepdims=True)
    mx = a.max(axis=(-2, -1), keepdims=True)
    denom = np.where((mx - mn) > 1e-8, mx - mn, 1.0)
    return (a - mn) / denom


def _eval_ensemble_localization(
    amaps_list: list[np.ndarray],
    weights: np.ndarray,
    test_meta: dict[str, Any],
    render_dir: Path | None = None,
    image_dir: Path | None = None,
    finding_probs: np.ndarray | None = None,
    max_render: int = 12,
) -> dict[str, float]:
    ens_amap = sum(float(w) * _normalize_amaps_batch(a) for w, a in zip(weights, amaps_list))
    loc_accum = evaluate_batch_localization(ens_amap, test_meta["bboxes"], cross_view_attn=None)
    out: dict[str, float] = {}
    for k, vals in loc_accum.items():
        if vals:
            out[f"loc_{k}"] = float(np.mean(vals))
            out[f"loc_{k}_n"] = float(len(vals))

    if render_dir is not None and image_dir is not None and finding_probs is not None:
        render_dir.mkdir(parents=True, exist_ok=True)
        rendered = 0
        for i in range(len(test_meta["patient_ids"])):
            if rendered >= max_render:
                break
            if not any(len(v) > 0 for v in test_meta["bboxes"][i]):
                continue
            pid = str(test_meta["patient_ids"][i])
            out_png = render_dir / f"heatmap_{rendered:02d}_{pid[:8]}.png"
            render_exam_heatmap_panel(
                image_dir=image_dir,
                image_ids=test_meta["image_ids"][i],
                flipped=test_meta["flipped"][i],
                bboxes_canonical=test_meta["bboxes"][i],
                activation_maps=ens_amap[i],
                finding_probs=finding_probs[i],
                patient_id=pid,
                out_path=out_png,
                query_idx=4,
                query_name="Any_Abnormality",
            )
            rendered += 1
    return out


def _tune_global_weights(val_list: list[dict[str, np.ndarray]], space: str = "prob") -> tuple[np.ndarray, float]:
    n = len(val_list)
    step = 20 if n == 2 else (10 if n == 3 else 5)
    grid = _simplex_grid(n, step)
    best_w = np.ones(n, dtype=np.float32) / n
    best_s = -1.0
    for w in grid:
        m = _eval_pred_dict(_combine_predictions(val_list, w, space=space))
        if m["primary_score"] > best_s:
            best_s = m["primary_score"]
            best_w = w
    return best_w, best_s


def _tune_pertask_weights(
    val_list: list[dict[str, np.ndarray]],
    test_list: list[dict[str, np.ndarray]],
    space: str = "prob",
) -> tuple[dict[str, float], dict[str, list[float]]]:
    """Select simplex weights per head strictly on Val Fold 0 AUROC, then evaluate frozen on Test."""
    n = len(val_list)
    step = 20 if n == 2 else (10 if n == 3 else 5)
    grid = _simplex_grid(n, step)
    ref_v, ref_t = val_list[0], test_list[0]

    learned: dict[str, list[float]] = {}

    # 1. Findings (5 tasks)
    test_fp = np.zeros_like(ref_t["finding_probs"])
    for idx, cname in enumerate(CORE_TARGETS):
        vt = ref_v["finding_targets"][:, :, idx].reshape(-1)
        best_w, best_auc = np.ones(n) / n, -1.0
        for w in grid:
            if space == "prob":
                vp = sum(wi * p["finding_probs"][:, :, idx] for wi, p in zip(w, val_list)).reshape(-1)
            else:
                vp = expit(sum(wi * p["finding_logits"][:, :, idx] for wi, p in zip(w, val_list))).reshape(-1)
            auc = float(roc_auc_score(vt, vp))
            if auc > best_auc:
                best_auc, best_w = auc, w
        learned[cname] = [round(float(x), 3) for x in best_w]
        if space == "prob":
            test_fp[:, :, idx] = sum(wi * p["finding_probs"][:, :, idx] for wi, p in zip(best_w, test_list))
        else:
            test_fp[:, :, idx] = expit(sum(wi * p["finding_logits"][:, :, idx] for wi, p in zip(best_w, test_list)))

    # 2. Suspicious BI-RADS >= 4
    vt_s = ref_v["suspicious_targets"].reshape(-1)
    best_ws, best_auc = np.ones(n) / n, -1.0
    for w in grid:
        if space == "prob":
            vp = sum(wi * p["suspicious_probs"] for wi, p in zip(w, val_list)).reshape(-1)
        else:
            vp = expit(sum(wi * p["suspicious_logits"] for wi, p in zip(w, val_list))).reshape(-1)
        auc = float(roc_auc_score(vt_s, vp))
        if auc > best_auc:
            best_auc, best_ws = auc, w
    learned["breast_birads4"] = [round(float(x), 3) for x in best_ws]
    if space == "prob":
        test_sp = sum(wi * p["suspicious_probs"] for wi, p in zip(best_ws, test_list))
    else:
        test_sp = expit(sum(wi * p["suspicious_logits"] for wi, p in zip(best_ws, test_list)))

    # 3. 5-class BI-RADS
    vt_b = ref_v["birads_targets"].reshape(-1)
    best_wb, best_auc = np.ones(n) / n, -1.0
    for w in grid:
        if space == "prob":
            vp = sum(wi * p["birads_probs"] for wi, p in zip(w, val_list)).reshape(-1, 5)
        else:
            vp = softmax(sum(wi * p["birads_logits"] for wi, p in zip(w, val_list)), axis=-1).reshape(-1, 5)
        auc = float(roc_auc_score(vt_b, vp, multi_class="ovr", average="macro"))
        if auc > best_auc:
            best_auc, best_wb = auc, w
    learned["birads5"] = [round(float(x), 3) for x in best_wb]
    if space == "prob":
        test_bp = sum(wi * p["birads_probs"] for wi, p in zip(best_wb, test_list))
    else:
        test_bp = softmax(sum(wi * p["birads_logits"] for wi, p in zip(best_wb, test_list)), axis=-1)

    # 4. 4-class Density
    vt_d = ref_v["density_targets"].reshape(-1)
    best_wd, best_auc = np.ones(n) / n, -1.0
    for w in grid:
        if space == "prob":
            vp = sum(wi * p["density_probs"] for wi, p in zip(w, val_list)).reshape(-1, 4)
        else:
            vp = softmax(sum(wi * p["density_logits"] for wi, p in zip(w, val_list)), axis=-1).reshape(-1, 4)
        auc = float(roc_auc_score(vt_d, vp, multi_class="ovr", average="macro"))
        if auc > best_auc:
            best_auc, best_wd = auc, w
    learned["density"] = [round(float(x), 3) for x in best_wd]
    if space == "prob":
        test_dp = sum(wi * p["density_probs"] for wi, p in zip(best_wd, test_list))
    else:
        test_dp = softmax(sum(wi * p["density_logits"] for wi, p in zip(best_wd, test_list)), axis=-1)

    metrics = compute_all_metrics(
        test_fp, ref_t["finding_targets"],
        test_bp, ref_t["birads_targets"],
        test_sp, ref_t["suspicious_targets"],
        test_dp, ref_t["density_targets"],
    )
    return metrics, learned


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            "e1a_dinov3_frozen_geo",
            "e1c_dinov3_lora_geo",
            "e3b_mammofm_frozen_geo",
            "e3c_mammofm_ft_geo",
            "e4a_dinov3_lora_geo_1520",
        ],
    )
    parser.add_argument("--manifest", type=Path, default=Path("data/exam_manifest.json"))
    parser.add_argument("--image-dir", type=Path, default=Path("data/pngs"))
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    parser.add_argument("--cache-dir", type=Path, default=Path("runs/ensemble_cache"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/ensemble_eval"))
    parser.add_argument("--remote-root", type=str, default=None)
    parser.add_argument("--rclone-config", type=Path, default=None)
    parser.add_argument("--remote-sub", type=str, default="ensemble_eval")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    val_cache: dict[str, dict[str, np.ndarray]] = {}
    test_cache: dict[str, dict[str, np.ndarray]] = {}
    amap_cache: dict[str, np.ndarray] = {}

    for exp in args.models:
        vp, tp, am = _load_or_cache_model(
            exp_name=exp,
            runs_root=args.runs_root,
            cache_dir=args.cache_dir,
            remote_root=args.remote_root,
            rclone_conf=args.rclone_config,
            manifest_path=args.manifest,
            image_dir=args.image_dir,
            device=device,
        )
        val_cache[exp] = vp
        test_cache[exp] = tp
        amap_cache[exp] = am

    # Verify strict patient-order alignment across all models
    ref_exp = args.models[0]
    for exp in args.models[1:]:
        assert np.array_equal(val_cache[ref_exp]["patient_ids"], val_cache[exp]["patient_ids"]), f"Val PID mismatch: {exp}"
        assert np.array_equal(test_cache[ref_exp]["patient_ids"], test_cache[exp]["patient_ids"]), f"Test PID mismatch: {exp}"

    test_meta = _load_test_bbox_metadata(args.manifest, flip_mode="R")
    assert np.array_equal(test_meta["patient_ids"], test_cache[ref_exp]["patient_ids"]), "Test bbox PID mismatch!"

    # Candidate ensembles (automatically filtered to available models)
    candidate_ensembles: list[tuple[str, list[str], bool]] = [
        ("ens_e3b_e1c", ["e3b_mammofm_frozen_geo", "e1c_dinov3_lora_geo"], True),
        ("ens_e3b_e4a", ["e3b_mammofm_frozen_geo", "e4a_dinov3_lora_geo_1520"], True),
        ("ens_e3c_e4a", ["e3c_mammofm_ft_geo", "e4a_dinov3_lora_geo_1520"], True),
        ("ens_e3c_e1c", ["e3c_mammofm_ft_geo", "e1c_dinov3_lora_geo"], False),
        ("ens_e1c_e4a_multiscale_vit", ["e1c_dinov3_lora_geo", "e4a_dinov3_lora_geo_1520"], False),
        ("ens_e3b_e1c_e4a_triad", ["e3b_mammofm_frozen_geo", "e1c_dinov3_lora_geo", "e4a_dinov3_lora_geo_1520"], True),
        ("ens_e3b_e3c_e1c_e4a_quad", ["e3b_mammofm_frozen_geo", "e3c_mammofm_ft_geo", "e1c_dinov3_lora_geo", "e4a_dinov3_lora_geo_1520"], False),
        # ConvNeXt pairs & 3-Family ensembles (activated automatically when ConvNeXt runs are included)
        ("ens_e3b_e3a1_cnn_crossdomain", ["e3b_mammofm_frozen_geo", "e3a1_dinov3_convnext_frozen_geo"], False),
        ("ens_e3b_e3a2_cnn_crossdomain", ["e3b_mammofm_frozen_geo", "e3a2_dinov3_convnext_lora_geo"], True),
        ("ens_e1c_e3a2_dinov3_vit_convnext", ["e1c_dinov3_lora_geo", "e3a2_dinov3_convnext_lora_geo"], False),
        ("ens_3family_e3b_e1c_e3a2", ["e3b_mammofm_frozen_geo", "e1c_dinov3_lora_geo", "e3a2_dinov3_convnext_lora_geo"], True),
        ("ens_3family_e3b_e4a_e3a2", ["e3b_mammofm_frozen_geo", "e4a_dinov3_lora_geo_1520", "e3a2_dinov3_convnext_lora_geo"], False),
        ("ens_3family_all_best", ["e3b_mammofm_frozen_geo", "e3c_mammofm_ft_geo", "e1c_dinov3_lora_geo", "e4a_dinov3_lora_geo_1520", "e3a2_dinov3_convnext_lora_geo"], True),
    ]

    results: dict[str, Any] = {"models_loaded": args.models, "single_models": {}, "ensembles": {}}
    for exp in args.models:
        sm = _eval_pred_dict(test_cache[exp])
        sm_loc = _eval_ensemble_localization([amap_cache[exp]], np.array([1.0]), test_meta)
        sm.update(sm_loc)
        results["single_models"][exp] = sm

    md_lines = [
        "# Zero-Retraining Ensemble Evaluation (Official Blind Test Set, N=1,000)",
        "",
        "| Ensemble / Model | Strategy | Primary | Core4 AUC | AnyAbn (Spec@90%) | Mass | Calc (AP) | Asym | ArchDist | BI-RADS>=4 (Spec@90%) | bACC5 | PG | IoU@0.25 | Class-PG |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    def _fmt_row(name: str, strat: str, m: dict[str, float]) -> str:
        return (
            f"| {name} | {strat} | {m['primary_score']:.4f} | {m['auc_core4_mean']:.4f} | "
            f"{m['auc_Any_Abnormality']:.4f} ({100*m['spec90_Any_Abnormality']:.1f}%) | "
            f"{m['auc_Mass']:.4f} | {m['auc_Suspicious_Calcification']:.4f} ({m['ap_Suspicious_Calcification']:.3f}) | "
            f"{m['auc_Asymmetry_All']:.4f} | {m['auc_Architectural_Distortion']:.4f} | "
            f"{m['auc_breast_birads4']:.4f} ({100*m['spec90_breast_birads4']:.1f}%) | "
            f"{100*m['bacc_birads5']:.1f}% | {100*m.get('loc_pg_any', float('nan')):.1f}% | "
            f"{100*m.get('loc_iou25_any', float('nan')):.1f}% | {100*m.get('loc_pg_class_matched', float('nan')):.1f}% |"
        )

    for exp in args.models:
        md_lines.append(_fmt_row(exp, "single", results["single_models"][exp]))

    for ename, members, do_render in candidate_ensembles:
        if not all(m in test_cache for m in members):
            continue
        print(f"\n[ensemble] Evaluating {ename}: {members}", flush=True)
        v_list = [val_cache[m] for m in members]
        t_list = [test_cache[m] for m in members]
        a_list = [amap_cache[m] for m in members]
        eq_w = np.ones(len(members), dtype=np.float32) / len(members)

        # 1. Equal-weight probability average + ensembled spatial maps
        comb_prob = _combine_predictions(t_list, eq_w, space="prob")
        m_prob = _eval_pred_dict(comb_prob)
        loc_eq = _eval_ensemble_localization(
            a_list, eq_w, test_meta,
            render_dir=(args.output_dir / "heatmaps" / ename) if do_render else None,
            image_dir=args.image_dir,
            finding_probs=comb_prob["finding_probs"],
            max_render=12,
        )
        m_prob.update(loc_eq)

        # 2. Equal-weight logit average
        comb_logit = _combine_predictions(t_list, eq_w, space="logit")
        m_logit = _eval_pred_dict(comb_logit)
        m_logit.update(loc_eq)

        # 3. Val-tuned global weights (prob space)
        w_glob, val_glob_score = _tune_global_weights(v_list, space="prob")
        comb_glob = _combine_predictions(t_list, w_glob, space="prob")
        m_glob = _eval_pred_dict(comb_glob)
        loc_glob = _eval_ensemble_localization(a_list, w_glob, test_meta)
        m_glob.update(loc_glob)

        # 4. Val-tuned per-task weights (prob space)
        m_pt, pt_weights = _tune_pertask_weights(v_list, t_list, space="prob")
        m_pt.update(loc_glob)

        results["ensembles"][ename] = {
            "members": members,
            "prob_avg": m_prob,
            "logit_avg": m_logit,
            "val_global": {
                "weights": [round(float(x), 3) for x in w_glob],
                "val_primary_score": round(float(val_glob_score), 5),
                "test_metrics": m_glob,
            },
            "val_pertask": {
                "weights": pt_weights,
                "test_metrics": m_pt,
            },
        }

        md_lines.append(_fmt_row(ename, "prob_avg", m_prob))
        md_lines.append(_fmt_row(ename, "logit_avg", m_logit))
        md_lines.append(_fmt_row(ename, f"val_glob {results['ensembles'][ename]['val_global']['weights']}", m_glob))
        md_lines.append(_fmt_row(ename, "val_pertask", m_pt))

        print(
            f"  prob_avg  : Primary={m_prob['primary_score']:.4f} Core4={m_prob['auc_core4_mean']:.4f} "
            f"Any={m_prob['auc_Any_Abnormality']:.4f} B4={m_prob['auc_breast_birads4']:.4f} "
            f"Calc={m_prob['auc_Suspicious_Calcification']:.4f} Mass={m_prob['auc_Mass']:.4f} "
            f"PG={100*m_prob['loc_pg_any']:.1f}% IoU25={100*m_prob['loc_iou25_any']:.1f}% CPG={100*m_prob['loc_pg_class_matched']:.1f}%",
            flush=True,
        )
        print(
            f"  val_global: w={results['ensembles'][ename]['val_global']['weights']} "
            f"Primary={m_glob['primary_score']:.4f} Core4={m_glob['auc_core4_mean']:.4f} "
            f"Any={m_glob['auc_Any_Abnormality']:.4f} B4={m_glob['auc_breast_birads4']:.4f}",
            flush=True,
        )
        print(
            f"  val_ptask : Primary={m_pt['primary_score']:.4f} Core4={m_pt['auc_core4_mean']:.4f} "
            f"Any={m_pt['auc_Any_Abnormality']:.4f} B4={m_pt['auc_breast_birads4']:.4f} | w={pt_weights}",
            flush=True,
        )

    out_json = args.output_dir / "ensemble_results.json"
    out_md = args.output_dir / "ensemble_summary.md"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\n[DONE] Saved {out_json} and {out_md}", flush=True)

    if args.remote_root:
        _rclone_copy(str(args.output_dir), f"{args.remote_root}/runs/{args.remote_sub}", args.rclone_config)
        print(f"[rclone] Synced ensemble results -> {args.remote_root}/runs/{args.remote_sub}", flush=True)


if __name__ == "__main__":
    main()
