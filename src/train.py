"""Unified multi-view mammogram training, evaluation, explainability export, and rclone sync."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
import yaml

from src.data.dataset import (
    VinDr4ViewDataset,
    compute_exam_sample_weights,
    exam_collate_fn,
)
from src.data.manifest import CORE_TARGETS
from src.evaluation.explainability import (
    evaluate_batch_localization,
    render_exam_heatmap_panel,
)
from src.evaluation.metrics import compute_all_metrics
from src.losses.multitask_loss import MultiTaskMammoLoss
from src.models.full_model import MultiViewMammoModel, build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _sync_to_drive(local_dir: Path, remote_dir: str | None, rclone_conf: Path | None) -> None:
    if not remote_dir or not rclone_conf or not rclone_conf.exists():
        return
    try:
        subprocess.run(
            [
                "rclone",
                "copy",
                str(local_dir),
                remote_dir,
                "--config",
                str(rclone_conf),
                "--transfers",
                "4",
                "--exclude",
                "*.tmp",
                "--exclude",
                "wandb/**",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        print(f"[rclone] Synced {local_dir.name} -> {remote_dir}", flush=True)
    except subprocess.CalledProcessError as exc:
        print(f"[rclone][WARN] Sync failed: {exc.stderr.decode(errors='ignore')[:300]}", flush=True)


def _make_cosine_scheduler(
    optimizer: torch.optim.Optimizer, total_steps: int, warmup_steps: int
) -> torch.optim.lr_scheduler.LambdaLR:
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _ensure_mammo_fm_checkpoint(cfg: dict[str, Any]) -> None:
    """Auto-download upstream batmanLab/Mammo-FM CLIP weights from HuggingFace if missing."""
    bcfg = cfg.get("backbone", {})
    if bcfg.get("type") != "mammo_fm":
        return
    ckpt_str = bcfg.get("checkpoint_path")
    if not ckpt_str:
        return
    ckpt_path = Path(ckpt_str)
    if ckpt_path.exists():
        return
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[mammo-fm] Downloading batmanLab/Mammo-FM CLIP weights -> {ckpt_path}...", flush=True)
    from huggingface_hub import hf_hub_download

    dl = hf_hub_download(
        repo_id="batmanLab/Mammo-FM",
        filename="Mammo-FM_BatmanlabTrained_CLIP.tar",
        token=os.environ.get("HF_TOKEN"),
    )
    shutil.copy2(dl, ckpt_path)
    print(f"[mammo-fm] Saved {ckpt_path} ({ckpt_path.stat().st_size / 1e6:.1f} MB)", flush=True)


def _select_amp_dtype(device: torch.device) -> tuple[bool, torch.dtype, bool]:
    if device.type != "cuda":
        return False, torch.float32, False
    if torch.cuda.is_bf16_supported():
        return True, torch.bfloat16, False
    return True, torch.float16, True


@torch.no_grad()
def evaluate(
    model: MultiViewMammoModel,
    loader: DataLoader,
    criterion: MultiTaskMammoLoss,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    compute_explain: bool = True,
    render_dir: Path | None = None,
    image_dir: Path | None = None,
    max_render: int = 8,
) -> tuple[dict[str, float], dict[str, np.ndarray], list[Path]]:
    model.eval()
    all_find_probs, all_find_targs = [], []
    all_birads_probs, all_birads_targs = [], []
    all_susp_probs, all_susp_targs = [], []
    all_dens_probs, all_dens_targs = [], []
    all_patient_ids: list[str] = []
    loss_sum = 0.0
    n_batches = 0

    loc_accum: dict[str, list[float]] = {
        "pg_any": [],
        "ebpg_any": [],
        "iou10_any": [],
        "iou25_any": [],
        "pg_class_matched": [],
        "ebpg_class_matched": [],
        "cross_view_pg": [],
    }
    rendered_paths: list[Path] = []

    for batch in loader:
        images = batch["images"].to(device, non_blocking=True)
        batch_dev = {
            k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
            for k, v in batch.items()
        }

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(images, return_explain=compute_explain)
            loss, _ = criterion(out, batch_dev)

        loss_sum += float(loss.item())
        n_batches += 1

        f_probs = torch.sigmoid(out["finding_logits"].float()).cpu().numpy()
        b_probs = torch.softmax(out["birads_logits"].float(), dim=-1).cpu().numpy()
        s_probs = torch.sigmoid(out["suspicious_logit"].float()).cpu().numpy()
        d_probs = torch.softmax(out["density_logits"].float(), dim=-1).cpu().numpy()

        all_find_probs.append(f_probs)
        all_find_targs.append(batch["breast_targets"].numpy())
        all_birads_probs.append(b_probs)
        all_birads_targs.append(batch["breast_birads"].numpy())
        all_susp_probs.append(s_probs)
        all_susp_targs.append(batch["breast_suspicious"].numpy())
        all_dens_probs.append(d_probs)
        all_dens_targs.append(batch["breast_density"].numpy())
        all_patient_ids.extend(batch["patient_id"])

        if compute_explain and "activation_maps" in out:
            amaps = out["activation_maps"].float().cpu().numpy()
            cv_np = None
            if "cross_view_attn" in out:
                cv_np = {
                    k: v.float().cpu().numpy() for k, v in out["cross_view_attn"].items()
                }
            b_loc = evaluate_batch_localization(amaps, batch["bboxes"], cross_view_attn=cv_np)
            for k, vals in b_loc.items():
                loc_accum[k].extend(vals)

            if render_dir is not None and image_dir is not None and len(rendered_paths) < max_render:
                bsz = amaps.shape[0]
                for i in range(bsz):
                    if len(rendered_paths) >= max_render:
                        break
                    # Render abnormal exams with ground-truth boxes
                    has_box = any(len(v) > 0 for v in batch["bboxes"][i])
                    if not has_box:
                        continue
                    pid = batch["patient_id"][i]
                    out_png = render_dir / f"heatmap_{len(rendered_paths):02d}_{pid[:8]}.png"
                    render_exam_heatmap_panel(
                        image_dir=image_dir,
                        image_ids=batch["image_ids"][i],
                        flipped=batch["flipped"][i],
                        bboxes_canonical=batch["bboxes"][i],
                        activation_maps=amaps[i],
                        finding_probs=f_probs[i],
                        patient_id=pid,
                        out_path=out_png,
                        query_idx=4,
                        query_name="Any_Abnormality",
                    )
                    rendered_paths.append(out_png)

    fp = np.concatenate(all_find_probs, axis=0)
    ft = np.concatenate(all_find_targs, axis=0)
    bp = np.concatenate(all_birads_probs, axis=0)
    bt = np.concatenate(all_birads_targs, axis=0)
    sp = np.concatenate(all_susp_probs, axis=0)
    st = np.concatenate(all_susp_targs, axis=0)
    dp = np.concatenate(all_dens_probs, axis=0)
    dt = np.concatenate(all_dens_targs, axis=0)

    metrics = compute_all_metrics(fp, ft, bp, bt, sp, st, dp, dt)
    metrics["val_loss"] = loss_sum / max(1, n_batches)

    for k, vals in loc_accum.items():
        if vals:
            metrics[f"loc_{k}"] = float(np.mean(vals))
            metrics[f"loc_{k}_n"] = float(len(vals))

    preds = {
        "patient_ids": np.array(all_patient_ids),
        "finding_probs": fp,
        "finding_targets": ft,
        "birads_probs": bp,
        "birads_targets": bt,
        "suspicious_probs": sp,
        "suspicious_targets": st,
        "density_probs": dp,
        "density_targets": dt,
    }
    return metrics, preds, rendered_paths


def train_and_evaluate(
    cfg: dict[str, Any],
    manifest_path: Path,
    image_dir: Path,
    output_dir: Path,
    remote_dir: str | None = None,
    rclone_conf: Path | None = None,
    smoke_test: bool = False,
    eval_only: bool = False,
    resume_ckpt: Path | None = None,
    no_wandb: bool = False,
) -> dict[str, Any]:
    set_seed(int(cfg.get("seed", 42)))
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "resolved_config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp, amp_dtype, use_scaler = _select_amp_dtype(device)
    print(f"[device] {device} | amp={use_amp} ({amp_dtype}) | scaler={use_scaler}", flush=True)

    dcfg = cfg["data"]
    img_size = (int(dcfg["img_h"]), int(dcfg["img_w"]))
    val_fold = int(dcfg.get("val_fold", 0))
    train_folds = [f for f in (0, 1, 2, 3) if f != val_fold]
    flip_mode = str(dcfg.get("flip_mode", "auto"))

    max_tr = 32 if smoke_test else None
    max_va = 24 if smoke_test else None

    train_ds = VinDr4ViewDataset(
        manifest_path=manifest_path,
        image_dir=image_dir,
        split="training",
        folds=train_folds,
        img_size=img_size,
        is_train=True,
        flip_mode=flip_mode,
        max_samples=max_tr,
    )
    val_ds = VinDr4ViewDataset(
        manifest_path=manifest_path,
        image_dir=image_dir,
        split="training",
        folds=[val_fold],
        img_size=img_size,
        is_train=False,
        flip_mode=flip_mode,
        max_samples=max_va,
    )
    test_ds = VinDr4ViewDataset(
        manifest_path=manifest_path,
        image_dir=image_dir,
        split="test",
        folds=None,
        img_size=img_size,
        is_train=False,
        flip_mode=flip_mode,
        max_samples=max_va,
    )

    tcfg = cfg["train"]
    batch_size = int(tcfg.get("batch_size", 4))
    grad_accum = int(tcfg.get("grad_accum", 4))
    num_workers = int(tcfg.get("num_workers", 4))

    if bool(tcfg.get("balanced_sampling", True)) and not smoke_test:
        sample_weights = compute_exam_sample_weights(train_ds)
        sampler = WeightedRandomSampler(
            weights=sample_weights, num_samples=len(train_ds), replacement=True
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(num_workers > 0),
            collate_fn=exam_collate_fn,
            drop_last=True,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(num_workers > 0),
            collate_fn=exam_collate_fn,
            drop_last=not smoke_test,
        )

    val_loader = DataLoader(
        val_ds,
        batch_size=max(1, batch_size),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
        collate_fn=exam_collate_fn,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=max(1, batch_size),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
        collate_fn=exam_collate_fn,
    )

    print(
        f"[data] Train={len(train_ds)} exams | Val(fold {val_fold})={len(val_ds)} | Test={len(test_ds)}",
        flush=True,
    )

    _ensure_mammo_fm_checkpoint(cfg)
    model = build_model(cfg).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[model] {cfg['exp_name']} | total={total_params/1e6:.2f}M | trainable={trainable_params/1e6:.2f}M",
        flush=True,
    )

    lcfg = cfg.get("loss", {})
    criterion = MultiTaskMammoLoss(
        w_findings=float(lcfg.get("w_findings", 2.0)),
        w_suspicious=float(lcfg.get("w_suspicious", 1.0)),
        w_birads=float(lcfg.get("w_birads", 0.5)),
        w_density=float(lcfg.get("w_density", 0.2)),
        w_asym=float(lcfg.get("w_asym", 0.05)),
        asl_gamma_neg=float(lcfg.get("asl_gamma_neg", 3.0)),
        asl_clip=float(lcfg.get("asl_clip", 0.05)),
    ).to(device)

    wandb_run = None
    if not no_wandb and not smoke_test and os.environ.get("WANDB_API_KEY"):
        try:
            import wandb

            wandb_run = wandb.init(
                project=cfg.get("wandb_project", "mammo-501-vindr"),
                name=cfg["exp_name"],
                config=cfg,
                dir=str(output_dir),
                resume="allow",
            )
        except Exception as exc:
            print(f"[wandb][WARN] Failed to init W&B: {exc}", flush=True)

    # Stepped training schedule
    stage1_epochs = 1 if smoke_test else int(tcfg.get("stage1_epochs", 5))
    stage2_epochs = 1 if smoke_test else int(tcfg.get("stage2_epochs", 10))
    is_frozen_backbone = cfg["backbone"].get("peft_mode", "frozen") == "frozen"
    if is_frozen_backbone:
        stage2_epochs = 0
    total_epochs = stage1_epochs + stage2_epochs

    head_lr = float(tcfg.get("head_lr", 3e-4))
    stage2_head_lr = float(tcfg.get("stage2_head_lr", 1e-4))
    backbone_lr = float(tcfg.get("backbone_lr", 5e-5))
    weight_decay = float(tcfg.get("weight_decay", 1e-2))
    patience = int(tcfg.get("patience", 5))

    start_epoch = 0
    best_score = -1.0
    best_ckpt = output_dir / "best.pt"
    last_ckpt = output_dir / "last.pt"

    if resume_ckpt is None and last_ckpt.exists() and not smoke_test:
        resume_ckpt = last_ckpt

    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    def _build_stage_opt(stage: int, n_epochs_in_stage: int):
        model.set_stage(stage)
        tr_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[stage {stage}] Trainable params: {tr_p/1e6:.2f}M", flush=True)
        if stage == 1:
            groups = model.parameter_groups(backbone_lr=0.0, head_lr=head_lr, weight_decay=weight_decay)
        else:
            groups = model.parameter_groups(
                backbone_lr=backbone_lr, head_lr=stage2_head_lr, weight_decay=weight_decay
            )
        opt = torch.optim.AdamW(groups)
        steps_per_ep = max(1, math.ceil(len(train_loader) / grad_accum))
        tot_steps = max(1, steps_per_ep * n_epochs_in_stage)
        warm_steps = max(1, int(0.1 * tot_steps))
        sched = _make_cosine_scheduler(opt, tot_steps, warm_steps)
        return opt, sched

    if resume_ckpt is not None and resume_ckpt.exists():
        print(f"[resume] Loading checkpoint from {resume_ckpt}", flush=True)
        ckpt = torch.load(resume_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        if not eval_only:
            start_epoch = int(ckpt.get("epoch", -1)) + 1
            best_score = float(ckpt.get("best_score", -1.0))

    metrics_log_path = output_dir / "metrics.jsonl"
    no_improve = 0

    if not eval_only:
        cur_stage = 1 if start_epoch < stage1_epochs else 2
        rem_stage_epochs = (
            stage1_epochs if cur_stage == 1 else max(1, stage2_epochs)
        )
        optimizer, scheduler = _build_stage_opt(cur_stage, rem_stage_epochs)

        for epoch in range(start_epoch, total_epochs):
            # Switch Stage 1 -> Stage 2 cleanly
            target_stage = 1 if epoch < stage1_epochs else 2
            if target_stage != cur_stage:
                cur_stage = target_stage
                # Reload best Stage 1 weights before unfreezing PEFT to avoid degraded start
                if best_ckpt.exists() and not smoke_test:
                    print("[stage 2] Reloading best Stage 1 checkpoint before enabling PEFT...", flush=True)
                    model.load_state_dict(torch.load(best_ckpt, map_location="cpu", weights_only=False)["model"])
                optimizer, scheduler = _build_stage_opt(cur_stage, max(1, stage2_epochs))
                no_improve = 0

            model.train()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            t_ep = time.time()
            optimizer.zero_grad(set_to_none=True)
            running_losses: dict[str, float] = {}
            steps_done = 0

            for step_idx, batch in enumerate(train_loader):
                images = batch["images"].to(device, non_blocking=True)
                batch_dev = {
                    k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
                    for k, v in batch.items()
                }
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    out = model(images, return_explain=False)
                    loss, ldict = criterion(out, batch_dev)
                    loss_scaled = loss / grad_accum

                if not torch.isfinite(loss_scaled):
                    raise RuntimeError(f"Non-finite loss at epoch {epoch} step {step_idx}: {ldict}")

                if use_scaler:
                    scaler.scale(loss_scaled).backward()
                else:
                    loss_scaled.backward()

                for k, v in ldict.items():
                    running_losses[k] = running_losses.get(k, 0.0) + v
                steps_done += 1

                if (step_idx + 1) % grad_accum == 0 or (step_idx + 1) == len(train_loader):
                    if use_scaler:
                        scaler.unscale_(optimizer)
                        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()

            avg_tr = {f"train_{k}": v / max(1, steps_done) for k, v in running_losses.items()}
            peak_gb = (
                torch.cuda.max_memory_allocated(device) / (1024**3)
                if device.type == "cuda"
                else 0.0
            )

            # Evaluate on validation fold
            val_metrics, _, _ = evaluate(
                model,
                val_loader,
                criterion,
                device,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                compute_explain=True,
            )

            elapsed = time.time() - t_ep
            row = {
                "epoch": epoch,
                "stage": cur_stage,
                "elapsed_sec": round(elapsed, 1),
                "peak_vram_gb": round(peak_gb, 2),
                **avg_tr,
                **{f"val_{k}": v for k, v in val_metrics.items()},
            }
            with metrics_log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")

            pscore = val_metrics["primary_score"]
            print(
                f"[ep {epoch:02d}/{total_epochs-1:02d} S{cur_stage}] "
                f"time={elapsed:.1f}s vram={peak_gb:.2f}GB | "
                f"tr_loss={avg_tr['train_loss_total']:.4f} val_loss={val_metrics['val_loss']:.4f} | "
                f"primary={pscore:.4f} core4_auc={val_metrics['auc_core4_mean']:.4f} "
                f"any_auc={val_metrics['auc_Any_Abnormality']:.4f} b4_auc={val_metrics['auc_breast_birads4']:.4f} "
                f"dens_auc={val_metrics['auc_density_macro']:.4f} "
                f"PG={val_metrics.get('loc_pg_any', float('nan')):.3f} EBPG={val_metrics.get('loc_ebpg_any', float('nan')):.3f}",
                flush=True,
            )

            if wandb_run is not None:
                wandb_run.log(row, step=epoch)

            # Save last checkpoint
            ckpt_payload = {
                "epoch": epoch,
                "stage": cur_stage,
                "best_score": max(best_score, pscore),
                "model": model.state_dict(),
                "config": cfg,
            }
            torch.save(ckpt_payload, last_ckpt)

            if pscore > best_score:
                best_score = pscore
                no_improve = 0
                torch.save(ckpt_payload, best_ckpt)
                print(f"  -> New best primary_score={best_score:.4f} saved to best.pt", flush=True)
            else:
                no_improve += 1

            _sync_to_drive(output_dir, remote_dir, rclone_conf)

            # Early stopping only within final stage
            if not smoke_test and cur_stage == (1 if is_frozen_backbone else 2) and no_improve >= patience:
                print(f"[early-stop] No improvement for {patience} epochs. Stopping.", flush=True)
                break

    # Final evaluation on locked official TEST set using best.pt
    if best_ckpt.exists():
        print("[test] Loading best.pt for final official test evaluation...", flush=True)
        model.load_state_dict(torch.load(best_ckpt, map_location="cpu", weights_only=False)["model"])

    heatmap_dir = output_dir / "test_heatmaps"
    test_metrics, test_preds, rendered = evaluate(
        model,
        test_loader,
        criterion,
        device,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        compute_explain=True,
        render_dir=heatmap_dir,
        image_dir=image_dir,
        max_render=12 if not smoke_test else 2,
    )

    test_summary = {
        "exp_name": cfg["exp_name"],
        "best_val_primary_score": best_score,
        "total_params_m": round(total_params / 1e6, 2),
        "trainable_params_m": round(trainable_params / 1e6, 2),
        "test_metrics": test_metrics,
    }
    with (output_dir / "test_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(test_summary, f, indent=2)
    np.savez_compressed(output_dir / "test_predictions.npz", **test_preds)

    print("[TEST RESULTS]\n" + json.dumps(test_summary, indent=2), flush=True)

    if wandb_run is not None:
        import wandb

        wandb_run.log({f"test_{k}": v for k, v in test_metrics.items()})
        if rendered:
            wandb_run.log(
                {"test_heatmaps": [wandb.Image(str(p), caption=p.name) for p in rendered[:8]]}
            )
        wandb_run.finish()

    _sync_to_drive(output_dir, remote_dir, rclone_conf)
    return test_summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--remote-dir", type=str, default=None)
    parser.add_argument("--rclone-config", type=Path, default=None)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    train_and_evaluate(
        cfg=cfg,
        manifest_path=args.manifest,
        image_dir=args.image_dir,
        output_dir=args.output_dir,
        remote_dir=args.remote_dir,
        rclone_conf=args.rclone_config,
        smoke_test=args.smoke_test,
        eval_only=args.eval_only,
        resume_ckpt=args.resume,
        no_wandb=args.no_wandb,
    )


if __name__ == "__main__":
    main()
