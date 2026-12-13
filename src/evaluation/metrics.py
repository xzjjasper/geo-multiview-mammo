"""Classification evaluation metrics for multi-task VinDr-Mammo benchmarking."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    roc_auc_score,
    roc_curve,
)

from src.data.manifest import CORE_TARGETS


def _safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def _safe_ap(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(average_precision_score(y_true, y_score))


def specificity_at_sensitivity(
    y_true: np.ndarray, y_score: np.ndarray, target_sens: float = 0.90
) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y_true, y_score)
    idx = np.where(tpr >= target_sens)[0]
    if len(idx) == 0:
        return 0.0
    return float(1.0 - fpr[idx[0]])


def compute_all_metrics(
    finding_probs: np.ndarray,  # (N_exams, 2, 5)
    finding_targets: np.ndarray,  # (N_exams, 2, 5)
    birads_probs: np.ndarray,  # (N_exams, 2, 5)
    birads_targets: np.ndarray,  # (N_exams, 2) in 0..4
    suspicious_probs: np.ndarray,  # (N_exams, 2)
    suspicious_targets: np.ndarray,  # (N_exams, 2)
    density_probs: np.ndarray,  # (N_exams, 2, 4)
    density_targets: np.ndarray,  # (N_exams, 2) in 0..3
) -> dict[str, float]:
    """Compute breast-level and exam-level AUROC, PR-AUC, bACC, QWK, Spec@90%Sens."""
    metrics: dict[str, float] = {}

    f_prob_flat = finding_probs.reshape(-1, len(CORE_TARGETS))
    f_targ_flat = finding_targets.reshape(-1, len(CORE_TARGETS))

    core4_aucs, core4_aps = [], []
    for idx, name in enumerate(CORE_TARGETS):
        auc = _safe_auc(f_targ_flat[:, idx], f_prob_flat[:, idx])
        ap = _safe_ap(f_targ_flat[:, idx], f_prob_flat[:, idx])
        metrics[f"auc_{name}"] = auc
        metrics[f"ap_{name}"] = ap
        if idx < 4 and not np.isnan(auc):
            core4_aucs.append(auc)
        if idx < 4 and not np.isnan(ap):
            core4_aps.append(ap)

    metrics["auc_core4_mean"] = float(np.mean(core4_aucs)) if core4_aucs else float("nan")
    metrics["ap_core4_mean"] = float(np.mean(core4_aps)) if core4_aps else float("nan")
    metrics["spec90_Any_Abnormality"] = specificity_at_sensitivity(
        f_targ_flat[:, 4], f_prob_flat[:, 4], 0.90
    )

    # Breast-level Suspicious (BI-RADS >= 4)
    s_prob_flat = suspicious_probs.reshape(-1)
    s_targ_flat = suspicious_targets.reshape(-1)
    metrics["auc_breast_birads4"] = _safe_auc(s_targ_flat, s_prob_flat)
    metrics["ap_breast_birads4"] = _safe_ap(s_targ_flat, s_prob_flat)
    metrics["spec90_breast_birads4"] = specificity_at_sensitivity(s_targ_flat, s_prob_flat, 0.90)

    # Patient-level Suspicious (max over L/R)
    p_prob = suspicious_probs.max(axis=1)
    p_targ = suspicious_targets.max(axis=1)
    metrics["auc_patient_birads4"] = _safe_auc(p_targ, p_prob)
    metrics["ap_patient_birads4"] = _safe_ap(p_targ, p_prob)

    # 5-class BI-RADS
    b_prob_flat = birads_probs.reshape(-1, 5)
    b_targ_flat = birads_targets.reshape(-1)
    b_pred_flat = b_prob_flat.argmax(axis=1)
    try:
        metrics["auc_birads5_macro"] = float(
            roc_auc_score(b_targ_flat, b_prob_flat, multi_class="ovr", average="macro")
        )
    except ValueError:
        metrics["auc_birads5_macro"] = float("nan")
    metrics["bacc_birads5"] = float(balanced_accuracy_score(b_targ_flat, b_pred_flat))
    metrics["qwk_birads5"] = float(
        cohen_kappa_score(b_targ_flat, b_pred_flat, weights="quadratic")
    )

    # 4-class Density (sanity probe + auxiliary)
    d_prob_flat = density_probs.reshape(-1, 4)
    d_targ_flat = density_targets.reshape(-1)
    d_pred_flat = d_prob_flat.argmax(axis=1)
    try:
        metrics["auc_density_macro"] = float(
            roc_auc_score(d_targ_flat, d_prob_flat, multi_class="ovr", average="macro")
        )
    except ValueError:
        metrics["auc_density_macro"] = float("nan")
    metrics["bacc_density"] = float(balanced_accuracy_score(d_targ_flat, d_pred_flat))

    # Composite primary selection metric (for Early Stopping & checkpointing)
    # Balances 4 core abnormalities, overall Any_Abnormality, and high-risk BI-RADS>=4
    parts = [
        metrics["auc_core4_mean"],
        metrics["auc_Any_Abnormality"],
        metrics["auc_breast_birads4"],
    ]
    valid_parts = [p for p in parts if not np.isnan(p)]
    metrics["primary_score"] = float(np.mean(valid_parts)) if valid_parts else 0.0
    return metrics
