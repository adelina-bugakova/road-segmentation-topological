r"""
Универсальный скрипт обучения моделей сегментации дорог.
Поддерживает все архитектуры, функции потерь и методы регуляризации.

Пример простого запуска:
    python -m scripts.train
      --model_name FPN_ResNet18
      --loss_name bce_tversky_cldice
      --learning_rate 1e-4
      --batch_size 16
      --epochs 20
      --patience 5
      --train_images C:\Users\User\Desktop\road-segmentation\dataset\OSM_train_big\images
      --train_masks C:\Users\User\Desktop\road-segmentation\dataset\OSM_train_big\groundtruth
      --val_images C:\Users\User\Desktop\road-segmentation\dataset\OSM_val\images
      --val_masks C:\Users\User\Desktop\road-segmentation\dataset\OSM_val\groundtruth

Пример с регуляризацией:
    python -m scripts.train
      --model_name FPN_ResNet18
      --loss_name bce_tversky_cldice
      --learning_rate 1e-4
      --batch_size 16
      --epochs 20
      --patience 5
      --train_images C:\Users\User\Desktop\road-segmentation\dataset\OSM_train_big\images
      --train_masks C:\Users\User\Desktop\road-segmentation\dataset\OSM_train_big\groundtruth
      --val_images C:\Users\User\Desktop\road-segmentation\dataset\OSM_val\images
      --val_masks C:\Users\User\Desktop\road-segmentation\dataset\OSM_val\groundtruth
      --freeze_encoder
      --decoder_dropout 0.2
      --weight_decay 1e-5
      --label_smoothing 0.05
"""

from __future__ import annotations

import argparse
import time
import random
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.datasets import TrainDataset
from src.models import (
    DLinkNet34, LinkNet34, Losses, NL_LinkNet_EGaussian,
    SegNet, UNet, FPN_ResNet34, FPN_ResNet18
)
from src.utils.helpers import compute_metrics, save_losses, save_model


THRESHOLD = 0.25
DEFAULT_MODELS_DIR = Path("models")
DEFAULT_PLOTS_DIR = Path("plots")

MODEL_REGISTRY = {
    "NL_LinkNet_EGaussian": NL_LinkNet_EGaussian,
    "LinkNet34": LinkNet34,
    "DLinkNet34": DLinkNet34,
    "UNet": UNet,
    "SegNet": SegNet,
    "FPN_ResNet34": FPN_ResNet34,
    "FPN_ResNet18": FPN_ResNet18
}


def set_seed(seed: int = 1):
    """Фиксирует сид для всех компонентов для воспроизводимости."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed) # Для GPU


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def plot_training_curves(
    train_losses: List[float],
    val_losses: List[float],
    output_dir: Path,
    model_name: str,
) -> Path:
    """Сохраняет график кривых обучения."""
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_path = output_dir / f"{model_name}_loss_curve.png"

    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label="Training Loss")
    plt.plot(val_losses, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Training vs Validation Loss · {model_name}")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    plt.close()
    return plot_path


def train_model(
    model_name: str,
    train_images: Path,
    train_masks: Path,
    val_images: Path,
    val_masks: Path,
    batch_size: int,
    epochs: int,
    learning_rate: float,
    patience: int,
    loss_name: str,
    models_dir: Path,
    freeze_encoder: bool = False,
    decoder_dropout: float = 0.0,
    weight_decay: float = 0.0,
    label_smoothing: float = 0.0,
    pos_weight: float | None = None,
) -> Tuple[torch.nn.Module, Dict[str, List[float]], Path]:
    """Основной цикл обучения."""
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Неизвестная модель '{model_name}'. Доступны: {list(MODEL_REGISTRY)}")

    device = get_device()
    print(f"Device: {device}")

    models_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_name = f"{model_name}_{loss_name}_lr{learning_rate}_ep{epochs}_bs{batch_size}.pt"
    checkpoint_path = models_dir / checkpoint_name

    target_size = (512, 512) if model_name == "SegNet" else (416, 416)

    train_dataset = TrainDataset(
        images_dir=str(train_images),
        groundtruth_dir=str(train_masks),
        target_size=target_size,
        threshold=THRESHOLD,
    )
    val_dataset = TrainDataset(
        images_dir=str(val_images),
        groundtruth_dir=str(val_masks),
        target_size=target_size,
        threshold=THRESHOLD,
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    ModelClass = MODEL_REGISTRY[model_name]
    sigmoid_bool = loss_name == "squared_dice"

    model = ModelClass(
        num_classes=1,
        sigmoid_bool=sigmoid_bool,
        freeze_encoder=freeze_encoder,
        decoder_dropout=decoder_dropout
    ).to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(
        trainable_params,
        lr=learning_rate,
        betas=(0.9, 0.999),
        weight_decay=weight_decay
    )

    scheduler = lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=patience, verbose=True
    )

    pos_weight_tensor = torch.tensor([pos_weight], device=device) if pos_weight else None
    loss_fn = Losses(
        beta=0.3,
        bce_label_smoothing=label_smoothing,
        bce_pos_weight=pos_weight_tensor
    )

    # История: списки лоссов и список словарей полных метрик по эпохам
    history = {
        "train_losses": [],
        "val_losses": [],
        "val_metrics_history": [],
    }

    best_f1_x_recall = 0.0
    patience_counter = 0

    for epoch in range(epochs):
        print("-" * 20 + f" Epoch {epoch + 1}/{epochs} " + "-" * 20)
        since = time.time()

        # ================= TRAINING =================
        model.train()
        running_loss = 0.0
        total_samples = 0

        for inputs, labels in tqdm(train_loader, desc="Training", leave=False):
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(inputs)
            loss = loss_fn(labels, outputs, loss_name)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            total_samples += inputs.size(0)

        train_epoch_loss = running_loss / max(total_samples, 1)
        history["train_losses"].append(train_epoch_loss)
        print(f"Train Loss: {train_epoch_loss:.4f}")

        # ================= VALIDATION =================
        model.eval()
        val_loss = 0.0
        val_samples = 0

        # Списки для 2D масок (для ClDice)
        val_preds_2d_list: List[np.ndarray] = []
        val_targets_2d_list: List[np.ndarray] = []

        for inputs, labels in tqdm(val_loader, desc="Validation", leave=False):
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.no_grad():
                outputs = model(inputs)
                loss = loss_fn(labels, outputs, loss_name)
                if not sigmoid_bool:
                    outputs = torch.sigmoid(outputs)

            val_loss += loss.item() * inputs.size(0)
            val_samples += inputs.size(0)

            preds_binary = (outputs > THRESHOLD).float()

            # Извлекаем маски из батча [B, 1, H, W] -> список [H, W]
            preds_np = preds_binary.squeeze(1).cpu().numpy()
            targets_np = labels.squeeze(1).cpu().numpy()

            for i in range(preds_np.shape[0]):
                val_preds_2d_list.append(preds_np[i])
                val_targets_2d_list.append(targets_np[i])

        val_epoch_loss = val_loss / max(val_samples, 1)
        history["val_losses"].append(val_epoch_loss)

        # Вызов обновленной функции метрик (возвращает dict со всеми ключами)
        metrics = compute_metrics(val_preds_2d_list, val_targets_2d_list, threshold=THRESHOLD)

        # Сохраняем весь словарь метрик в историю
        history["val_metrics_history"].append(metrics)

        print(f"Val Loss: {val_epoch_loss:.4f}")
        print(f"Prec: {metrics['precision']:.4f} | Rec: {metrics['recall']:.4f} | F1: {metrics['f1']:.4f}")
        print(f"F1×Recall: {metrics['f1_recall']:.4f} | ClDice: {metrics['cldice']:.4f}")
        print(f"IoU: {metrics['iou']:.4f} | Acc: {metrics['accuracy']:.4f}")

        # ================= EARLY STOPPING LOGIC =================

        current_f1_x_recall = metrics["f1_recall"]

        if current_f1_x_recall > best_f1_x_recall:
            best_f1_x_recall = current_f1_x_recall
            patience_counter = 0
            checkpoint_path = save_model(model, models_dir, checkpoint_name)
            print(f"New best model saved! (F1×R = {best_f1_x_recall:.4f})")
        else:
            patience_counter += 1
            print(f"No improvement for {patience_counter} epoch(s).")

        if patience_counter >= patience:
            print("Early stopping triggered.")
            break

        scheduler.step(current_f1_x_recall)

        elapsed = time.time() - since
        print(f"Duration: {elapsed // 60:.0f}m {elapsed % 60:.0f}s\n")

    metrics_dir = models_dir / checkpoint_name.replace(".pt", "_metrics")

    # Передаем полный список метрик по эпохам
    save_losses(
        train_losses=history["train_losses"],
        val_losses=history["val_losses"],
        metrics_history=history["val_metrics_history"],
        savepath=metrics_dir
    )

    if not checkpoint_path.exists():
        checkpoint_path = save_model(model, models_dir, checkpoint_name)

    return model, history, checkpoint_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Обучение модели сегментации дорог")

    parser.add_argument("--model_name", type=str, required=True, choices=list(MODEL_REGISTRY))
    parser.add_argument("--loss_name", type=str, default="bce_tversky_cldice",
                        choices=["bce", "squared_dice", "tversky", "bce_tversky",
                                 "bce_cldice", "bce_tversky_cldice", "focal_cldice", "focal_tversky_cldice"])
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--patience", type=int, default=5)

    parser.add_argument("--train_images", type=Path, required=True)
    parser.add_argument("--train_masks", type=Path, required=True)
    parser.add_argument("--val_images", type=Path, required=True)
    parser.add_argument("--val_masks", type=Path, required=True)
    parser.add_argument("--models_dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--plots_dir", type=Path, default=DEFAULT_PLOTS_DIR)

    parser.add_argument("--freeze_encoder", action="store_true", help="Заморозить энкодер")
    parser.add_argument("--decoder_dropout", type=float, default=0.0, help="Dropout в декодере")
    parser.add_argument("--weight_decay", type=float, default=0.0, help="L2 регуляризация")
    parser.add_argument("--label_smoothing", type=float, default=0.0, help="Label smoothing для BCE")
    parser.add_argument("--pos_weight", type=float, default=None, help="Вес класса дороги в BCE")

    parser.add_argument("--seed", type=int, default=1, help="Seed for reproducibility")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    model, history, checkpoint_path = train_model(
        model_name=args.model_name,
        train_images=args.train_images,
        train_masks=args.train_masks,
        val_images=args.val_images,
        val_masks=args.val_masks,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        patience=args.patience,
        loss_name=args.loss_name,
        models_dir=args.models_dir,
        freeze_encoder=args.freeze_encoder,
        decoder_dropout=args.decoder_dropout,
        weight_decay=args.weight_decay,
        label_smoothing=args.label_smoothing,
        pos_weight=args.pos_weight,
    )

    plot_path = plot_training_curves(
        history["train_losses"], history["val_losses"], args.plots_dir, args.model_name
    )

    print(f"\nTraining complete. Best checkpoint: {checkpoint_path}")
    print(f"Loss curve: {plot_path}")


if __name__ == "__main__":
    main()