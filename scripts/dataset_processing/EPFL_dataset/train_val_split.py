r"""
Утилита для разделения исходного датасета на обучающую и валидационную выборки.

Пример запуска:
    python -m scripts.dataset_processing.EPFL_dataset.train_val_split \
      --source_images "C:/Users/User/Desktop/road-segmentation/dataset/training/images" \
      --source_masks "C:/Users/User/Desktop/road-segmentation/dataset/training/groundtruth" \
      --output_dir "C:/Users/User/Desktop/road-segmentation/dataset/split" \
      --val_ratio 0.2 \
      --seed 1
"""

import argparse
import os
import random
import shutil


def split_dataset(
    source_images: str,
    source_masks: str,
    output_dir: str,
    val_ratio: float = 0.2,
    seed: int = 1,
) -> None:
    """
    Разделяет датасет на train/val и копирует файлы в соответствующие папки.

    Args:
        source_images: Путь к исходной папке с изображениями.
        source_masks: Путь к исходной папке с масками.
        output_dir: Корневая папка для выходных выборок (создаст подпапки train/images и т.д.).
        val_ratio: Доля изображений для валидации (0.0 - 1.0).
        seed: Seed для генератора случайных чисел (воспроизводимость).
    """
    # Создаем структуру выходных директорий
    dirs = {
        "train_images": os.path.join(output_dir, "train", "images"),
        "train_masks": os.path.join(output_dir, "train", "groundtruth"),
        "val_images": os.path.join(output_dir, "val", "images"),
        "val_masks": os.path.join(output_dir, "val", "groundtruth"),
    }
    for path in dirs.values():
        os.makedirs(path, exist_ok=True)

    # Получаем отсортированный список изображений
    image_files = sorted([f for f in os.listdir(source_images) if f.lower().endswith(".png")])
    print(f"Найдено изображений: {len(image_files)}")

    if not image_files:
        raise FileNotFoundError(f"Не найдено PNG-файлов в {source_images}")

    # Перемешивание с фиксированным seed
    rng = random.Random(seed)
    rng.shuffle(image_files)

    # Разделение
    val_count = max(1, int(len(image_files) * val_ratio))
    val_files = image_files[:val_count]
    train_files = image_files[val_count:]

    print(f"Train: {len(train_files)} | Val: {len(val_files)}")

    # Копирование файлов
    def copy_pair(files: list[str], img_dst: str, mask_dst: str, label: str) -> None:
        for filename in files:
            shutil.copy2(os.path.join(source_images, filename), os.path.join(img_dst, filename))
            shutil.copy2(os.path.join(source_masks, filename), os.path.join(mask_dst, filename))
        print(f"{label}: скопировано {len(files)} пар.")

    copy_pair(train_files, dirs["train_images"], dirs["train_masks"], "Train")
    copy_pair(val_files, dirs["val_images"], dirs["val_masks"], "Val")

    # Вывод списка валидационных файлов для справки
    print("\nВалидационные файлы:")
    for f in val_files:
        print(f"  - {f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Разделение датасета на train/val")
    parser.add_argument("--source_images", type=str, required=True, help="Путь к исходным изображениям")
    parser.add_argument("--source_masks", type=str, required=True, help="Путь к исходным маскам")
    parser.add_argument("--output_dir", type=str, default="dataset/split", help="Корневая папка для выхода")
    parser.add_argument("--val_ratio", type=float, default=0.2, help="Доля валидации (0.0-1.0)")
    parser.add_argument("--seed", type=int, default=1, help="Seed для воспроизводимости")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    split_dataset(
        source_images=args.source_images,
        source_masks=args.source_masks,
        output_dir=args.output_dir,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )