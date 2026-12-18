r"""
Офлайн-аугментация изображений с поворотами, отражениями, шумом и цветокоррекцией.
Использует центральный кроп при повороте для сохранения исходного размера и отсутствия артефактов.

Пример запуска:
    python -m scripts.augmentations.random_augmentation
      --input_images "C:\Users\User\Desktop\road-segmentation\other_datasets\my\aug_shadows\images"
      --input_masks "C:\Users\User\Desktop\road-segmentation\other_datasets\my\aug_shadows\groundtruth"
      --output_dir "C:\Users\User\Desktop\road-segmentation\other_datasets\my\aug_rnd"
      --n_augs 2
      --noise_std 0.08
      --brightness_range 0.8 1.2
      --contrast_range 0.8 1.2
      --max_output_images 20
      --seed 1
"""

import argparse
import os
import random
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision.transforms import InterpolationMode


def apply_color_transform(
    image_tensor: torch.Tensor,
    brightness_range: Tuple[float, float] = (0.8, 1.2),
    contrast_range: Tuple[float, float] = (0.8, 1.2),
) -> torch.Tensor:
    """Случайно изменяет яркость и контраст изображения."""
    b_factor = brightness_range[0] + (brightness_range[1] - brightness_range[0]) * torch.rand(1).item()
    c_factor = contrast_range[0] + (contrast_range[1] - contrast_range[0]) * torch.rand(1).item()

    image_tensor = TF.adjust_brightness(image_tensor, b_factor)
    image_tensor = TF.adjust_contrast(image_tensor, c_factor)
    return image_tensor


def add_gaussian_noise(img_tensor: torch.Tensor, std: float = 0.08) -> torch.Tensor:
    """Добавляет гауссовский шум к тензору изображения."""
    noise = torch.randn_like(img_tensor) * std
    return img_tensor + noise


def generate_augmented_pairs(
    images: List[Image.Image],
    masks: List[Image.Image],
    num_augs: int,
    noise_std: float,
    brightness_range: Tuple[float, float],
    contrast_range: Tuple[float, float],
) -> Tuple[List[Image.Image], List[Image.Image]]:
    """
    Генерирует аугментированные пары (изображение, маска).

    Использует поворот с expand=False для сохранения размера кадра.
    Маски обрабатываются методом NEAREST для сохранения четкости границ.
    """
    aug_images = []
    aug_masks = []

    for img, mask in zip(images, masks):
        # Конвертируем в тензоры один раз на оригинал
        img_t_orig = TF.to_tensor(img)
        mask_t_orig = TF.to_tensor(mask)

        for _ in range(num_augs):
            # Поворот
            angle = torch.randint(0, 360, (1,)).item()

            # Bilinear для фото, Nearest для масок
            img_t = TF.rotate(img_t_orig, angle, interpolation=InterpolationMode.BILINEAR, expand=False, fill=0)
            mask_t = TF.rotate(mask_t_orig, angle, interpolation=InterpolationMode.NEAREST, expand=False, fill=0)

            # Отражения
            if torch.rand(1).item() > 0.5:
                img_t = TF.hflip(img_t)
                mask_t = TF.hflip(mask_t)
            if torch.rand(1).item() > 0.5:
                img_t = TF.vflip(img_t)
                mask_t = TF.vflip(mask_t)

            # Шум и цвет только для изображения
            img_t = add_gaussian_noise(img_t, std=noise_std)
            img_t = apply_color_transform(img_t, brightness_range, contrast_range)

            # Конвертация обратно в PIL
            aug_img = TF.to_pil_image(img_t.clamp(0, 1))

            # Бинаризация маски для устранения артефактов округления
            mask_np = mask_t.numpy().squeeze()
            mask_bin = (mask_np > 0.5).astype(np.uint8) * 255
            aug_mask = Image.fromarray(mask_bin, mode='L')

            aug_images.append(aug_img)
            aug_masks.append(aug_mask)

    return aug_images, aug_masks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Офлайн-аугментация изображений")
    parser.add_argument("--input_images", type=Path, required=True, help="Папка с исходными изображениями")
    parser.add_argument("--input_masks", type=Path, required=True, help="Папка с исходными масками")
    parser.add_argument("--output_dir", type=Path, required=True, help="Корневая папка для выхода")
    parser.add_argument("--n_augs", type=int, default=5, help="Количество аугментаций на изображение")
    parser.add_argument("--noise_std", type=float, default=0.08, help="Стандартное отклонение шума")
    parser.add_argument("--brightness_range", type=float, nargs=2, default=[0.8, 1.2], metavar=("MIN", "MAX"), help="Диапазон яркости")
    parser.add_argument("--contrast_range", type=float, nargs=2, default=[0.8, 1.2], metavar=("MIN", "MAX"), help="Диапазон контраста")
    parser.add_argument("--seed", type=int, default=42, help="Seed для воспроизводимости")
    parser.add_argument("--max_output_images", type=int, default=None, help="Максимальное общее количество выходных изображений")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    out_imgs = args.output_dir / "images"
    out_masks = args.output_dir / "groundtruth"
    out_imgs.mkdir(parents=True, exist_ok=True)
    out_masks.mkdir(parents=True, exist_ok=True)

    image_files = sorted(os.listdir(args.input_images))
    mask_files = sorted(os.listdir(args.input_masks))

    if len(image_files) != len(mask_files):
        raise ValueError(f"Несовпадение файлов: {len(image_files)} изображений и {len(mask_files)} масок")

    print(f"Загрузка {len(image_files)} пар...")

    rng = random.Random(args.seed)
    indices = list(range(len(image_files)))
    rng.shuffle(indices)

    shuffled_image_files = [image_files[i] for i in indices]
    shuffled_mask_files = [mask_files[i] for i in indices]

    if args.max_output_images is not None:
        allowed_sources_count = args.max_output_images // args.n_augs
        selected_image_files = shuffled_image_files[:allowed_sources_count]
        selected_mask_files = shuffled_mask_files[:allowed_sources_count]

        expected_output = len(selected_image_files) * args.n_augs
        print(f"Лимит установлен: {args.max_output_images} выходных изображений.")
        print(f"Будет обработано источников: {len(selected_image_files)} (по {args.n_augs} аугментаций каждый)")
        print(f"Ожидаемый вывод: {expected_output} пар")

        if len(selected_image_files) == 0:
            print("Недостаточно ресурсов для удовлетворения лимита.")
            return

        image_files = selected_image_files
        mask_files = selected_mask_files

    images = [Image.open(args.input_images / f).convert("RGB") for f in image_files]
    masks = [Image.open(args.input_masks / f).convert("L") for f in mask_files]

    aug_images, aug_masks = generate_augmented_pairs(
        images=images,
        masks=masks,
        num_augs=args.n_augs,
        noise_std=args.noise_std,
        brightness_range=tuple(args.brightness_range),
        contrast_range=tuple(args.contrast_range),
    )

    if args.max_output_images is not None:
        limit = min(args.max_output_images, len(aug_images))
        aug_images = aug_images[:limit]
        aug_masks = aug_masks[:limit]
        print(f"Финальная обрезка до лимита: сохранено {limit} пар")

    print(f"Сохранение {len(aug_images)} аугментированных пар...")
    for idx, (aug_img, aug_mask) in enumerate(zip(aug_images, aug_masks)):
        name = f"aug_{idx:06d}.png"
        aug_img.save(out_imgs / name)
        aug_mask.save(out_masks / name)

    print("Аугментация завершена.")


if __name__ == "__main__":
    main()