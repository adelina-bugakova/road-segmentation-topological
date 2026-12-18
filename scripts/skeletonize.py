r"""
Скелетонизация масок дорог. Для каждого входа выводит:
1. Тонкий односпиксельный скелет (_skeleton.png)
2. Толстый скелет с учётом ширины (_thick.png)
3. Оверлей на исходное изображение (_overlay.png), если указан --image_dir

Пример запуска:
    python -m scripts.skeletonize
      --input_dir predictions\test_masks
      --output_dir predictions\skeletons
      --suffix _processed
      --image_dir C:\Users\User\Desktop\road-segmentation\dataset\test_set_images
      --width_factor 0.95
      --smooth_kernel 21
"""

import argparse
import re
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np
from tqdm import tqdm

from src.utils.skeleton import skeleton_with_width

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def find_files(input_dir: Path, suffix_filter: str = "") -> list[Path]:
    """Рекурсивно находит файлы изображений."""
    files = []
    for p in input_dir.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if suffix_filter and not p.stem.endswith(suffix_filter):
            continue
        files.append(p)
    return sorted(files)


def load_mask(path: Path) -> np.ndarray:
    """Загружает бинарную маску из PNG."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Не удалось загрузить: {path}")
    return img


def save_mask(mask: np.ndarray, path: Path) -> None:
    """Сохраняет маску, создавая директории при необходимости."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), mask)


def overlay_on_image(
    image: np.ndarray,
    skeleton: np.ndarray,
    thick: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Накладывает тонкий (красный) и толстый (синий) скелет на RGB-изображение."""
    result = image.copy()

    thick_pixels = thick > 0
    if thick_pixels.any():
        result[thick_pixels, 0] = (image[thick_pixels, 0] * (1 - alpha)).astype(np.uint8)
        result[thick_pixels, 1] = (image[thick_pixels, 1] * (1 - alpha)).astype(np.uint8)
        result[thick_pixels, 2] = (
            image[thick_pixels, 2] * (1 - alpha) + 255 * alpha
        ).astype(np.uint8)

    skel_pixels = skeleton > 0
    if skel_pixels.any():
        result[skel_pixels, 0] = 255
        result[skel_pixels, 1] = 0
        result[skel_pixels, 2] = 0

    return result


def extract_number(stem: str) -> Optional[int]:
    """Извлекает первое числовое значение из имени файла."""
    match = re.search(r"(\d+)", stem)
    return int(match.group(1)) if match else None


def build_image_map(image_dir: Path) -> Dict[int, Path]:
    """Строит маппинг {число_в_имени: путь} для быстрого поиска пар."""
    image_map: Dict[int, Path] = {}
    if not image_dir or not image_dir.exists():
        return image_map
    for img_path in image_dir.rglob("*"):
        if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTENSIONS:
            num = extract_number(img_path.stem)
            if num is not None:
                image_map[num] = img_path
    return image_map


def process_single(
    input_path: Path,
    output_path: Path,
    width_factor: float,
    smooth_kernel: int,
    image_path: Optional[Path] = None,
    overlay_alpha: float = 0.5,
) -> None:
    """Генерирует тонкий скелет, толстый скелет и опционально оверлей."""
    mask = load_mask(input_path)

    # Всегда генерируем оба скелета
    thin, thick = skeleton_with_width(
        mask, width_factor=width_factor, smooth_kernel=smooth_kernel
    )

    base_name = output_path.stem
    out_dir = output_path.parent

    save_mask(thin, out_dir / f"{base_name}_skeleton.png")
    save_mask(thick, out_dir / f"{base_name}_thick.png")

    # Оверлей только если найдено парное изображение
    if image_path and image_path.exists():
        img = cv2.imread(str(image_path))
        if img is not None:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            if img_rgb.shape[:2] != mask.shape[:2]:
                img_rgb = cv2.resize(img_rgb, (mask.shape[1], mask.shape[0]))
            overlay = overlay_on_image(img_rgb, thin, thick, overlay_alpha)
            save_mask(
                cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR),
                out_dir / f"{base_name}_overlay.png",
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Скелетонизация масок дорог")

    parser.add_argument("--input_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--suffix", type=str, default="",
                        help="Фильтр по суффиксу входных файлов (например, _processed)")

    # Параметры качества скелета
    parser.add_argument("--width_factor", type=float, default=0.95,
                        help="Доля ширины дороги для толстого скелета (0.0–1.0)")
    parser.add_argument("--smooth_kernel", type=int, default=21,
                        help="Окно гауссова сглаживания ширины (нечётное)")

    # Параметры оверлея
    parser.add_argument("--image_dir", type=Path, default=None,
                        help="Папка с исходными изображениями для наложения")
    parser.add_argument("--overlay_alpha", type=float, default=0.5,
                        help="Прозрачность наложения (0.0–1.0)")

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print(f"Вход: {args.input_dir}")
    print(f"Выход: {args.output_dir}")

    files = find_files(args.input_dir, suffix_filter=args.suffix)
    print(f"Найдено файлов: {len(files)}")

    if not files:
        print("Файлы не найдены. Проверьте --input_dir и --suffix.")
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    image_map = build_image_map(args.image_dir) if args.image_dir else {}

    errors = 0
    for input_path in tqdm(files, desc="Skeletonizing"):
        mask_num = extract_number(input_path.stem)
        image_path = image_map.get(mask_num) if mask_num is not None else None

        try:
            rel_path = input_path.relative_to(args.input_dir)
        except ValueError:
            rel_path = Path(input_path.name)

        output_path = args.output_dir / rel_path

        try:
            process_single(
                input_path=input_path,
                output_path=output_path,
                width_factor=args.width_factor,
                smooth_kernel=args.smooth_kernel,
                image_path=image_path,
                overlay_alpha=args.overlay_alpha,
            )
        except Exception as e:
            print(f"\nОшибка при обработке {input_path}: {e}")
            errors += 1

    print(f"\nГотово! Результаты: {args.output_dir}")
    if errors > 0:
        print(f"Ошибок: {errors}")


if __name__ == "__main__":
    main()