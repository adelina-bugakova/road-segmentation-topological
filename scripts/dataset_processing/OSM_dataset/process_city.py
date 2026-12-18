r"""
Обработка изображений города из датасета CITY-OSM.
Извлекает дороги по синему цвету в масках, создает бинарные метки и ресайзит пары (изображение, маска).

Пример запуска:
    python -m scripts.dataset_processing.OSM_dataset.process_city \
      --input_dir "C:/Users/User/Desktop/road-segmentation/other_datasets/zurich" \
      --output_dir "C:/Users/User/Desktop/road-segmentation/dataset/city_osm_processed/zurich" \
      --target_size 400 400
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


def process_city(
    input_dir: str,
    output_dir: str,
    target_size: tuple[int, int] = (400, 400),
) -> None:
    """
    Обрабатывает все изображения в папке города, извлекая дороги по цветовому признаку.

    Args:
        input_dir: Путь к папке с исходными файлами *_image.png и *_groundtruth.png.
        output_dir: Путь к выходной директории (будут созданы подпапки images/ и groundtruth/).
        target_size: Целевой размер (width, height) для ресайза изображений и масок.
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)

    # Создание выходных директорий
    images_out = output_path / "images"
    groundtruth_out = output_path / "groundtruth"
    images_out.mkdir(parents=True, exist_ok=True)
    groundtruth_out.mkdir(parents=True, exist_ok=True)

    # Поиск файлов изображений
    image_files = sorted(input_path.glob("*_image.png"))
    print(f"[{input_path.name}] Найдено {len(image_files)} изображений")

    if not image_files:
        print(f"[{input_path.name}] Файлы не найдены, завершение.")
        return

    processed_count = 0
    for img_path in tqdm(image_files, desc=input_path.name):
        base_name = img_path.stem.replace("_image", "")
        groundtruth_path = input_path / f"{base_name}_labels.png"

        if not groundtruth_path.exists():
            continue

        # Загрузка
        image = cv2.imread(str(img_path))
        groundtruth = cv2.imread(str(groundtruth_path))

        if image is None or groundtruth is None:
            continue

        # Извлечение дорог по синему цвету в HSV
        groundtruth_hsv = cv2.cvtColor(groundtruth, cv2.COLOR_BGR2HSV)
        lower_blue = np.array([100, 50, 50])
        upper_blue = np.array([130, 255, 255])
        road_mask = cv2.inRange(groundtruth_hsv, lower_blue, upper_blue)

        # Ресайз
        image_resized = cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)
        mask_resized = cv2.resize(road_mask, target_size, interpolation=cv2.INTER_NEAREST)

        # Сохранение
        output_name = f"{base_name}.png"
        cv2.imwrite(str(images_out / output_name), image_resized)
        cv2.imwrite(str(groundtruth_out / output_name), mask_resized)
        processed_count += 1

    print(f"[{input_path.name}] Завершено. Обработано {processed_count}/{len(image_files)} пар.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Обработка города из CITY-OSM")
    parser.add_argument("--input_dir", type=str, required=True, help="Путь к папке с исходными данными города")
    parser.add_argument("--output_dir", type=str, required=True, help="Путь к выходной директории")
    parser.add_argument("--target_size", type=int, nargs=2, default=[400, 400], metavar=("W", "H"), help="Целевой размер (ширина высота)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    process_city(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        target_size=tuple(args.target_size),
    )