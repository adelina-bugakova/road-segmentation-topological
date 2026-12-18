r"""
Утилиты визуализации для создания оверлеев масок поверх изображений.
Поддерживает пакетную обработку папок.

Примеры запуска:

Одиночный оверлей:
    python -m scripts.visualization_and_metrics.overlay_and_side_by_side
      --image "C:\Users\User\Desktop\road-segmentation\other_datasets\my\yelets\images\000003.png"
      --mask "C:\Users\User\Desktop\road-segmentation\other_datasets\my\yelets\groundtruth\000003.png"
      --output_dir "C:\Users\User\Desktop\road-segmentation\other_datasets\my\debug"
      --alpha 0.6

Пакетные оверлеи (все файлы из папок):
    python -m scripts.visualization_and_metrics.overlay_and_side_by_side
      --images_dir "C:\Users\User\Desktop\road-segmentation\other_datasets\my\yelets\images"
      --masks_dir "C:\Users\User\Desktop\road-segmentation\other_datasets\my\yelets\groundtruth"
      --output_dir "C:\Users\User\Desktop\road-segmentation\other_datasets\my\debug"
      --alpha 0.6
"""

import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image
from tqdm import tqdm


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def save_overlay(
    image: np.ndarray,
    mask: np.ndarray,
    output_dir: Path,
    filename_stem: str,
    alpha: float = 0.6,
) -> None:
    """
    Сохраняет снимок с полупрозрачной красной заливкой поверх маски дороги.

    Args:
        image: Исходное изображение (H, W, 3), uint8.
        mask: Бинарная маска дороги (H, W), значения 0 или 1.
        output_dir: Директория для сохранения оверлея.
        filename_stem: Имя файла без расширения для результата.
        alpha: Прозрачность красной заливки (0.0 - 1.0).
    """
    overlay = image.copy()
    if overlay.ndim == 2:
        overlay = np.stack([overlay] * 3, axis=-1)
    if overlay.shape[2] == 4:
        overlay = overlay[:, :, :3]

    m = mask.astype(bool)
    # Затемняем фон под маской
    overlay[m] = (overlay[m] * (1.0 - alpha)).astype(np.uint8)
    # Добавляем красный канал
    overlay[m, 0] = np.clip(
        overlay[m, 0].astype(int) + int(255 * alpha), 0, 255
    ).astype(np.uint8)

    debug_dir = output_dir / "debug_overlays"
    debug_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(overlay).save(debug_dir / f"{filename_stem}_overlay.png")


def find_image_pairs(
    images_dir: Path,
    masks_dir: Path,
    suffix_filter: str = "",
) -> List[Tuple[Path, Path]]:
    """
    Находит пары (изображение, маска) в двух директориях по совпадению имени файла.

    Args:
        images_dir: Папка с исходными изображениями.
        masks_dir: Папка с масками.
        suffix_filter: Суффикс для фильтрации масок (например, '_processed').

    Returns:
        Список кортежей (path_to_image, path_to_mask).
    """
    pairs = []
    img_files = sorted([p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])

    for img_path in img_files:
        stem = img_path.stem

        candidates = [
            masks_dir / f"{stem}.png",
            masks_dir / f"{stem}{suffix_filter}.png",
            masks_dir / f"{stem}{suffix_filter}.jpg",
        ]

        mask_path = None
        for cand in candidates:
            if cand.exists():
                mask_path = cand
                break

        if mask_path:
            pairs.append((img_path, mask_path))

    return pairs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Создание оверлеев масок на изображениях")

    # Вариант 1: Одиночные файлы
    parser.add_argument("--image", type=Path, default=None, help="Путь к исходному изображению (одиночный режим)")
    parser.add_argument("--mask", type=Path, default=None, help="Путь к бинарной маске (одиночный режим)")

    # Вариант 2: Папки (пакетный режим)
    parser.add_argument("--images_dir", type=Path, default=None, help="Папка с исходными изображениями (пакетный режим)")
    parser.add_argument("--masks_dir", type=Path, default=None, help="Папка с масками (пакетный режим)")
    parser.add_argument("--suffix", type=str, default="", help="Суффикс для поиска масок (например, _processed)")

    # Общие параметры
    parser.add_argument("--output_dir", type=Path, required=True, help="Директория для сохранения результатов")
    parser.add_argument("--alpha", type=float, default=0.6, help="Прозрачность заливки (0.0-1.0)")

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    is_batch = args.images_dir is not None and args.masks_dir is not None
    is_single = args.image is not None and args.mask is not None

    if not is_batch and not is_single:
        raise ValueError("Укажите либо (--image и --mask), либо (--images_dir и --masks_dir).")

    if is_single:
        image = np.array(Image.open(args.image).convert("RGB"))
        mask = np.array(Image.open(args.mask).convert("L"))
        mask = (mask > 127).astype(np.uint8)

        stem = args.image.stem

        save_overlay(image, mask, args.output_dir, stem, args.alpha)
        print(f"Оверлей сохранен: {args.output_dir / 'debug_overlays' / f'{stem}_overlay.png'}")

    elif is_batch:
        pairs = find_image_pairs(args.images_dir, args.masks_dir, suffix_filter=args.suffix)
        print(f"Найдено пар для обработки: {len(pairs)}")

        if not pairs:
            print("Файлы не найдены. Проверьте пути и суффиксы.")
            return

        for img_path, mask_path in tqdm(pairs, desc="Creating overlays"):
            try:
                image = np.array(Image.open(img_path).convert("RGB"))
                mask = np.array(Image.open(mask_path).convert("L"))
                mask = (mask > 127).astype(np.uint8)

                if image.shape[:2] != mask.shape[:2]:
                    from PIL import ImageOps
                    mask_img = Image.fromarray(mask * 255).resize(image.shape[:2][::-1], Image.NEAREST)
                    mask = np.array(mask_img.convert("L")) > 127

                save_overlay(image, mask, args.output_dir, img_path.stem, args.alpha)
            except Exception as e:
                print(f"\nОшибка при обработке {img_path.name}: {e}")

        print(f"\nГотово! Результаты в: {args.output_dir / 'debug_overlays'}")


if __name__ == "__main__":
    main()