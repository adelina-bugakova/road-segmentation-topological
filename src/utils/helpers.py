"""
Служебные утилиты для обучения, оценки и сохранения артефактов.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

try:
    from .metric_cldice import clDice
except ImportError:
    def clDice(pred, gt):
        return 0.0


def ensure_dir(path: Path | str) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def save_model(model: torch.nn.Module, savepath: str | Path, model_name: str) -> Path:
    output_dir = ensure_dir(savepath)
    model_path = output_dir / model_name
    torch.save(model.state_dict(), model_path)
    return model_path


def save_losses(
    train_losses: Sequence[float],
    val_losses: Sequence[float],
    metrics_history: Sequence[Dict[str, float]],
    savepath: str | Path,
) -> Path:
    output_dir = ensure_dir(savepath)
    csv_path = output_dir / "training_metrics.csv"

    metric_keys = list(metrics_history[0].keys()) if metrics_history else []
    header = ["epoch", "train_loss", "val_loss"] + metric_keys

    with csv_path.open("w", encoding="utf-8") as handle:
        handle.write(",".join(header) + "\n")
        for idx, (train_l, val_l) in enumerate(zip(train_losses, val_losses), start=1):
            row = [str(idx), str(train_l), str(val_l)]
            if idx - 1 < len(metrics_history):
                row.extend(str(metrics_history[idx - 1].get(k, 0.0)) for k in metric_keys)
            handle.write(",".join(row) + "\n")

    return csv_path


def compute_IoU(predictions: np.ndarray, targets: np.ndarray) -> float:
    preds = predictions.astype(bool)
    labels = targets.astype(bool)
    intersection = np.logical_and(preds, labels).sum()
    union = np.logical_or(preds, labels).sum()
    return float(intersection / union) if union > 0 else 0.0


def compute_metrics(
    predictions: List[np.ndarray],
    targets: List[np.ndarray],
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Вычисляет полный набор метрик.
    Использует быструю NumPy-реализацию ClDice для избежания зависаний.
    """
    if not predictions or not targets:
        return {
            "accuracy": 0.0, "precision": 0.0, "recall": 0.0,
            "f1": 0.0, "iou": 0.0, "f1_recall": 0.0, "cldice": 0.0,
        }

    all_preds_flat = []
    all_targets_flat = []
    cldice_scores = []

    for pred_img, target_img in zip(predictions, targets):
        p_arr = np.asarray(pred_img)
        t_arr = np.asarray(target_img)

        # Бинаризация
        p_bin = (p_arr > threshold).astype(np.uint8) if p_arr.dtype != np.bool_ else p_arr.astype(np.uint8)
        t_bin = (t_arr > 0.5).astype(np.uint8) if t_arr.dtype != np.bool_ else t_arr.astype(np.uint8)

        # Accumulate for pixel-wise
        all_preds_flat.append(p_bin.flatten())
        all_targets_flat.append(t_bin.flatten())

        # Calculate Fast ClDice (NumPy based)
        if t_bin.sum() > 0 and p_bin.sum() > 0:
            try:
                # clDice ожидает 2D bool/int массивы [H, W]
                score = clDice(p_bin.astype(bool), t_bin.astype(bool))
                cldice_scores.append(score)
            except Exception:
                pass

    preds_final = np.concatenate(all_preds_flat)
    targets_final = np.concatenate(all_targets_flat)

    acc = accuracy_score(targets_final, preds_final)
    prec = precision_score(targets_final, preds_final, zero_division=0)
    rec = recall_score(targets_final, preds_final, zero_division=0)
    f1 = f1_score(targets_final, preds_final, zero_division=0)
    iou = compute_IoU(preds_final, targets_final)
    f1_recall = f1 * rec

    avg_cldice = np.mean(cldice_scores) if cldice_scores else 0.0

    return {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "iou": float(iou),
        "f1_recall": float(f1_recall),
        "cldice": float(avg_cldice),
    }