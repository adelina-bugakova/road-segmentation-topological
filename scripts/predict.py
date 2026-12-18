r"""
Универсальный скрипт инференса для сегментации дорог.
Поддерживает одиночные модели, ансамбли, TTA и полный пайплайн постпроцессинга.

Примеры запуска:

Одиночная модель без постпроцессинга:
    python -m scripts.predict
      --model_name FPN_ResNet18
      --checkpoint models/FPN_ResNet18_bce_tversky_cldice_lr0.0001_ep20_bs16.pt
      --test_set C:/Users/User/Desktop/road-segmentation/dataset/test_set_images
      --output_masks predictions/test_masks
      --threshold 0.25

Одиночная модель с TTA и постобработкой:
    python -m scripts.predict
      --model_name FPN_ResNet34
      --checkpoint models/_best/FPN_ResNet34_bce_tversky_cldice_big_dataset_lr0.0003_ep20_bs8.pt
      --test_set C:/Users/User/Desktop/road-segmentation/dataset/test_set_images
      --output_masks predictions/test_masks
      --target_size 608 608
      --tta
      --save_raw
      --save_probabilities
      --postprocess
      --pp_use_top_hat
      --pp_top_hat_kernel 30
      --pp_method morphological_hysteresis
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

Ансамбль двух моделей с TTA и постобработкой:
    python -m scripts.predict
      --model_r models/_best/FPN_ResNet34_bce_tversky_cldice_big_dataset_lr0.0003_ep20_bs8.pt
      --model_f models/_best/FPN_ResNet34_bce_tversky_cldice_ru_dataset_lr0.0003_ep20_bs8.pt
      --model_name FPN_ResNet34
      --test_set C:/Users/User/Desktop/road-segmentation/dataset/test_set_images
      --output_masks predictions/test_masks
      --target_size 608 608
      --alpha 0.05
      --tta
      --save_raw
      --save_probabilities
      --postprocess
      --pp_use_top_hat
      --pp_top_hat_kernel 30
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

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from src.data.datasets import TestDataset
from src.models import (
    DLinkNet34, LinkNet34, NL_LinkNet_EGaussian,
    SegNet, UNet, FPN_ResNet34, FPN_ResNet18
)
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

DEFAULT_TARGET_SIZE = (416, 416)


def natural_sort_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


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
    """Загружает модель с корректной инициализацией (без sigmoid на выходе)."""
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Неизвестная модель '{model_name}'. Доступны: {list(MODEL_REGISTRY)}")

    ModelClass = MODEL_REGISTRY[model_name]
    model = ModelClass(num_classes=1, sigmoid_bool=False).to(device)
    state_dict = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    return model.eval()


def run_inference(
    test_set: Path,
    output_dir: Path,
    device: torch.device,
    target_size: tuple[int, int],
    threshold: float,
    save_raw: bool,
    save_probabilities: bool,
    postprocess: bool,
    pp_kwargs: dict,
    # Параметры одиночной модели
    model: Optional[torch.nn.Module] = None,
    use_tta_single: bool = False,
    # Параметры ансамбля
    model_r: Optional[torch.nn.Module] = None,
    model_f: Optional[torch.nn.Module] = None,
    alpha: float = 0.2,
    use_tta_ensemble: bool = False,
) -> None:
    """Основной цикл инференса."""
    is_ensemble = model_r is not None and model_f is not None

    # Создаем датасет
    # Примечание: TestDataset может возвращать пути как строки или Path объекты.
    # Мы будем обрабатывать их безопасно ниже.
    test_dataset = TestDataset(str(test_set), transform=None)

    output_dir.mkdir(parents=True, exist_ok=True)

    # Очищаем старые результаты
    for f in output_dir.iterdir():
        if f.suffix in (".png", ".npy"):
            f.unlink()

    print(f"Режим: {'АНСАМБЛЬ' if is_ensemble else 'ОДИНОЧНАЯ МОДЕЛЬ'}")
    print(f"TTA: {'вкл' if (use_tta_single or use_tta_ensemble) else 'выкл'}")
    print(f"Постпроцессинг: {'вкл' if postprocess else 'выкл'}")
    print(f"Изображений: {len(test_dataset)}\n")

    for idx in tqdm(range(len(test_dataset)), desc="Predicting"):
        # Получаем путь к папке/файлу из датасета
        raw_folder_path = test_dataset.image_folders[idx]

        # КРИТИЧЕСКОЕ ИСПРАВЛЕНИЕ:
        # Убеждаемся, что работаем с объектом Path, даже если датасет вернул строку
        folder_path = Path(raw_folder_path)

        # Находим файлы изображений в этой директории
        # Используем glob для поиска картинок
        image_extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
        image_files = [
            f for f in folder_path.iterdir()
            if f.is_file() and f.suffix.lower() in image_extensions
        ]

        # Если в папке нет файлов или их больше одного (неожиданно), пропускаем или берем первый
        if not image_files:
            continue

        # Берем первое найденное изображение
        img_path = image_files[0]

        try:
            # Загрузка и ресайз изображения
            img = Image.open(img_path).convert("RGB").resize(target_size, Image.LANCZOS)

            # Конвертация в тензор PyTorch
            x = torch.tensor(np.array(img)).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            x = x.to(device)

            # Предсказание
            with torch.no_grad():
                if is_ensemble:
                    probabilities = ensemble_predict(
                        model_r, model_f, x, alpha=alpha, use_tta=use_tta_ensemble
                    )
                else:
                    if use_tta_single:
                        probabilities = predict_with_tta(model, x)
                    else:
                        probabilities = torch.sigmoid(model(x)).squeeze().cpu().numpy()

            # Имя файла для сохранения
            stem = img_path.stem
            out_stem = f"{idx + 1:04d}_{stem}"

            # Сохранение карты вероятностей
            if save_probabilities:
                np.save(output_dir / f"{out_stem}_prob.npy", probabilities)

            # Сохранение сырой маски
            if save_raw:
                raw_mask = (probabilities > threshold).astype(np.uint8) * 255
                cv2.imwrite(str(output_dir / f"{out_stem}_raw.png"), raw_mask)

            # Постпроцессинг
            if postprocess and postprocess_road_mask is not None:
                processed_mask = postprocess_road_mask(
                    probability_map=probabilities,
                    **pp_kwargs
                )
                cv2.imwrite(str(output_dir / f"{out_stem}_processed.png"), processed_mask)

            # Если ничего не сохраняли — сохраняем сырую маску как дефолт
            if not save_raw and not postprocess and not save_probabilities:
                raw_mask = (probabilities > threshold).astype(np.uint8) * 255
                cv2.imwrite(str(output_dir / f"{out_stem}.png"), raw_mask)

        except Exception as e:
            print(f"\nОшибка при обработке {img_path}: {e}")
            continue


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Инференс моделей сегментации дорог")

    # Выбор режима: одиночная модель или ансамбль
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint", type=Path, help="Чекпоинт одиночной модели")
    group.add_argument("--model_r", type=Path, help="Чекпоинт Russian модели (ансамбль)")

    parser.add_argument("--model_f", type=Path, default=None, help="Чекпоинт Foreign модели (ансамбль)")
    parser.add_argument("--model_name", type=str, required=True, choices=list(MODEL_REGISTRY))
    parser.add_argument("--alpha", type=float, default=0.2, help="Параметр ансамбля")

    # Данные и вывод
    parser.add_argument("--test_set", type=Path, required=True, help="Папка с тестовыми изображениями")
    parser.add_argument("--output_masks", type=Path, required=True, help="Папка для результатов")
    parser.add_argument("--target_size", type=int, nargs=2, default=[416, 416], metavar=("W", "H"))

    # Инференс
    parser.add_argument("--threshold", type=float, default=0.25, help="Порог бинаризации для сырой маски")
    parser.add_argument("--tta", action="store_true", help="Test-Time Augmentation (4 поворота)")

    # Сохранение
    parser.add_argument("--save_raw", action="store_true", help="Сохранить сырую маску (_raw.png)")
    parser.add_argument("--save_probabilities", action="store_true", help="Сохранить карту вероятностей (_prob.npy)")
    parser.add_argument("--postprocess", action="store_true", help="Применить постпроцессинг (_processed.png)")

    # Параметры постпроцессинга
    parser.add_argument("--pp_method", type=str, default="morphological_hysteresis",
                        choices=["morphological_hysteresis", "simple", "otsu"])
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
    print(f"Device: {device}\n")

    # Сборка kwargs для постпроцессинга
    pp_kwargs = {
        "method": args.pp_method,
        "use_top_hat": args.pp_use_top_hat,
        "top_hat_kernel": args.pp_top_hat_kernel,
        "top_hat_preserve_threshold": args.pp_top_hat_preserve_threshold,
        "threshold_high": args.pp_threshold_high,
        "threshold_low": args.pp_threshold_low,
        "fill_iterations": args.pp_fill_iterations,
        "fill_kernel": args.pp_fill_kernel,
        "dilation_kernel": args.pp_dilation_kernel,
        "erosion_kernel": args.pp_erosion_kernel,
        "smooth_kernel": args.pp_smooth_kernel,
        "smooth_threshold": args.pp_smooth_threshold,
        "remove_small_components": args.pp_remove_small_components,
        "min_area": args.pp_min_area,
    }

    target_size = tuple(args.target_size)

    if args.checkpoint:
        # Режим одиночной модели
        model = load_model(args.model_name, args.checkpoint, device)
        run_inference(
            test_set=args.test_set,
            output_dir=args.output_masks,
            device=device,
            target_size=target_size,
            threshold=args.threshold,
            save_raw=args.save_raw,
            save_probabilities=args.save_probabilities,
            postprocess=args.postprocess,
            pp_kwargs=pp_kwargs,
            model=model,
            use_tta_single=args.tta,
        )
    else:
        # Режим ансамбля
        if args.model_f is None:
            raise ValueError("Для ансамбля укажите --model_f")
        model_r = load_model(args.model_name, args.model_r, device)
        model_f = load_model(args.model_name, args.model_f, device)
        run_inference(
            test_set=args.test_set,
            output_dir=args.output_masks,
            device=device,
            target_size=target_size,
            threshold=args.threshold,
            save_raw=args.save_raw,
            save_probabilities=args.save_probabilities,
            postprocess=args.postprocess,
            pp_kwargs=pp_kwargs,
            model_r=model_r,
            model_f=model_f,
            alpha=args.alpha,
            use_tta_ensemble=args.tta,
        )

    print(f"\nРезультаты сохранены в: {args.output_masks}")


if __name__ == "__main__":
    main()