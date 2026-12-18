r"""
Оценка метрик на валидационной выборке.
Строго соответствует пайплайну train.py. Поддерживает одиночные модели и ансамбль.

Пример запуска (одиночная модель):
    python -m scripts.visualization_and_metrics.metrics_on_val
      --checkpoint C:\Users\User\Desktop\road-segmentation\road-segmentation-main\models\_best\FPN_ResNet34_bce_tversky_cldice_ru_dataset_lr0.0003_ep20_bs8.pt
      --model_name FPN_ResNet34
      --val_images C:\Users\User\Desktop\road-segmentation\dataset\OSMRU_val\images
      --val_masks C:\Users\User\Desktop\road-segmentation\dataset\OSMRU_val\groundtruth

Пример запуска (ансамбль с постпроцессингом):
    python -m scripts.visualization_and_metrics.metrics_on_val
      --checkpoint_ru C:\Users\User\Desktop\road-segmentation\road-segmentation-main\models\_best\FPN_ResNet34_bce_tversky_cldice_ru_dataset_lr0.0003_ep20_bs8.pt
      --checkpoint_foreign C:\Users\User\Desktop\road-segmentation\road-segmentation-main\models\_best\FPN_ResNet34_bce_tversky_cldice_big_dataset_lr0.0003_ep20_bs8.pt
      --model_name FPN_ResNet34
      --val_images C:\Users\User\Desktop\road-segmentation\dataset\OSMRU_val\images
      --val_masks C:\Users\User\Desktop\road-segmentation\dataset\OSMRU_val\groundtruth
      --tta
      --postprocess
      --pp_use_top_hat
      --pp_top_hat_kernel 30
      --pp_top_hat_preserve_threshold 0.65
      --pp_threshold_high 0.4
      --pp_threshold_low 0.25
      --pp_fill_iterations 20
      --pp_fill_kernel 7
      --pp_dilation_kernel 11
      --pp_erosion_kernel 7
      --pp_smooth_kernel 21
      --pp_smooth_threshold 0.6
      --pp_remove_small_components
      --pp_min_area 350
"""

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from tqdm import tqdm

from src.data.datasets import TrainDataset
from src.models import (
    DLinkNet34, LinkNet34, NL_LinkNet_EGaussian,
    SegNet, UNet, FPN_ResNet34, FPN_ResNet18 # Добавил ResNet18 для совместимости с registry
)
from src.utils.helpers import compute_metrics

try:
    from src.postprocess import postprocess_road_mask
except ImportError:
    postprocess_road_mask = None

MODEL_REGISTRY = {
    "NL_LinkNet_EGaussian": NL_LinkNet_EGaussian,
    "LinkNet34": LinkNet34,
    "DLinkNet34": DLinkNet34,
    "UNet": UNet,
    "SegNet": SegNet,
    "FPN_ResNet34": FPN_ResNet34,
    "FPN_ResNet18": FPN_ResNet18
}


def predict_with_tta(model: torch.nn.Module, image_tensor: torch.Tensor) -> np.ndarray:
    """Test-Time Augmentation через 4 поворота."""
    probs = []
    for k in range(4):
        rot = torch.rot90(image_tensor, k, [2, 3])
        pred = torch.sigmoid(model(rot))
        probs.append(torch.rot90(pred, -k, [2, 3]).squeeze().cpu().numpy())
    return np.mean(probs, axis=0)


def ensemble_predict(
    model_r: torch.nn.Module,
    model_f: torch.nn.Module,
    image_tensor: torch.Tensor,
    alpha: float = 0.2,
    use_tta: bool = True,
) -> np.ndarray:
    """Ансамбль двух моделей с формулой max * (min/max)^alpha."""
    def get_probs(model):
        if use_tta:
            return predict_with_tta(model, image_tensor)
        else:
            return torch.sigmoid(model(image_tensor)).squeeze().cpu().numpy()

    prob_r = get_probs(model_r)
    prob_f = get_probs(model_f)

    prob_max = np.maximum(prob_r, prob_f)
    prob_min = np.minimum(prob_r, prob_f)
    ratio = prob_min / (prob_max + 1e-7)
    return prob_max * (ratio ** alpha)


def load_model(
    model_name: str,
    checkpoint: Path,
    device: torch.device,
) -> torch.nn.Module:
    """Загружает модель с корректной инициализацией."""
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Неизвестная модель '{model_name}'")

    ModelClass = MODEL_REGISTRY[model_name]
    model = ModelClass(num_classes=1, sigmoid_bool=False).to(device)
    state_dict = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    return model.eval()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Оценка метрик на валидации")

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint", type=Path, help="Чекпоинт одиночной модели")
    group.add_argument("--checkpoint_ru", type=Path, help="Чекпоинт RU модели (ансамбль)")

    parser.add_argument("--checkpoint_foreign", type=Path, default=None, help="Чекпоинт Foreign модели")
    parser.add_argument("--model_name", type=str, required=True, choices=list(MODEL_REGISTRY.keys()))
    parser.add_argument("--ensemble_alpha", type=float, default=0.2, help="Параметр ансамбля")

    parser.add_argument("--val_images", type=Path, required=True)
    parser.add_argument("--val_masks", type=Path, required=True)
    parser.add_argument("--tta", action="store_true", help="Test-Time Augmentation")
    parser.add_argument("--threshold", type=float, default=0.25, help="Порог бинаризации без постпроцессинга")

    parser.add_argument("--postprocess", action="store_true", help="Применить постпроцессинг")

    # Параметры постпроцессинга
    if postprocess_road_mask:
        parser.add_argument("--pp_method", type=str, default="morphological_hysteresis")
        parser.add_argument("--pp_use_top_hat", action="store_true")
        parser.add_argument("--pp_top_hat_kernel", type=int, default=19)
        parser.add_argument("--pp_top_hat_preserve_threshold", type=float, default=0.65)
        parser.add_argument("--pp_threshold_high", type=float, default=0.6)
        parser.add_argument("--pp_threshold_low", type=float, default=0.2)
        parser.add_argument("--pp_fill_iterations", type=int, default=5)
        parser.add_argument("--pp_fill_kernel", type=int, default=7)
        parser.add_argument("--pp_dilation_kernel", type=int, default=13)
        parser.add_argument("--pp_erosion_kernel", type=int, default=7)
        parser.add_argument("--pp_smooth_kernel", type=int, default=5)
        parser.add_argument("--pp_smooth_threshold", type=float, default=0.5)
        parser.add_argument("--pp_remove_small_components", action="store_true")
        parser.add_argument("--pp_min_area", type=int, default=250)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    target_size = (512, 512) if args.model_name == "SegNet" else (416, 416)
    print(f"Device: {device} | Target Size: {target_size}")

    is_ensemble = args.checkpoint_ru is not None

    if is_ensemble:
        if args.checkpoint_foreign is None:
            raise ValueError("Для ансамбля укажите --checkpoint_foreign")
        model_r = load_model(args.model_name, args.checkpoint_ru, device)
        model_f = load_model(args.model_name, args.checkpoint_foreign, device)
        print("Режим: АНСАМБЛЬ")
    else:
        model = load_model(args.model_name, args.checkpoint, device)
        print("Режим: ОДИНОЧНАЯ МОДЕЛЬ")

    val_dataset = TrainDataset(
        images_dir=str(args.val_images),
        groundtruth_dir=str(args.val_masks),
        target_size=target_size,
        threshold=args.threshold,
    )

    # Собираем списки 2D масок для передачи в compute_metrics
    all_preds_2d: List[np.ndarray] = []
    all_gts_2d: List[np.ndarray] = []

    pp_kwargs = {}
    if args.postprocess and postprocess_road_mask:
        pp_kwargs = {k.replace("pp_", ""): v for k, v in vars(args).items() if k.startswith("pp_")}

    print(f"Обработка {len(val_dataset)} изображений...")
    for idx in tqdm(range(len(val_dataset)), desc="Evaluating"):
        x, gt_mask = val_dataset[idx]
        x = x.unsqueeze(0).to(device)

        with torch.no_grad():
            if is_ensemble:
                probabilities = ensemble_predict(
                    model_r, model_f, x,
                    alpha=args.ensemble_alpha,
                    use_tta=args.tta
                )
            else:
                if args.tta:
                    probabilities = predict_with_tta(model, x)
                else:
                    probabilities = torch.sigmoid(model(x)).squeeze().cpu().numpy()

        # Бинаризация предсказания
        if args.postprocess and postprocess_road_mask:
            pred_mask = postprocess_road_mask(probability_map=probabilities, **pp_kwargs)
        else:
            pred_mask = (probabilities > args.threshold).astype(np.uint8) * 255

        # Подготовка GT
        gt_np = gt_mask.numpy().squeeze()
        gt_binary = (gt_np > 0.5).astype(np.uint8) * 255

        # Приведение к единому типу uint8 для стабильности скелетонизации
        pred_binary = pred_mask.astype(np.uint8)

        # Сохраняем 2D маски в списки
        all_preds_2d.append(pred_binary)
        all_gts_2d.append(gt_binary)

    # Вызываем compute_metrics один раз со всеми данными
    # Функция сама сделает flatten для F1/IoU и использует 2D структуру для ClDice
    final_metrics = compute_metrics(all_preds_2d, all_gts_2d, threshold=0.5)

    mode_str = "АНСАМБЛЬ+PP" if (is_ensemble and args.postprocess) else \
               "АНСАМБЛЬ" if is_ensemble else \
               "МОДЕЛЬ+PP" if args.postprocess else "МОДЕЛЬ (RAW)"

    print("\n" + "=" * 60)
    print(f"РЕЗУЛЬТАТЫ: {mode_str} | Threshold={args.threshold}")
    print("=" * 60)
    print(f"{'Метрика':<20} {'Значение':>10}")
    print("-" * 32)
    for name, value in final_metrics.items():
        print(f"{name:<20} {value:>10.4f}")
    print("=" * 60)
    print(f"Количество валидных изображений: {len(all_preds_2d)}")


if __name__ == "__main__":
    main()