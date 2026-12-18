"""
Модули загрузки данных для обучения и тестирования моделей сегментации дорог.
"""

import os
import re
from typing import Callable, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class TrainDataset(Dataset):
    """
    Базовый датасет для обучения и валидации.

    Загружает пары (изображение, маска), приводит к целевому размеру
    и нормализует значения. Маски бинаризуются по порогу.

    Args:
        images_dir: Путь к директории с изображениями.
        groundtruth_dir: Путь к директории с GT-масками.
        target_size: Целевой размер (width, height).
        transform: Опциональная трансформация (зарезервировано).
        threshold: Порог бинаризации маски.
    """

    def __init__(
            self,
            images_dir: str,
            groundtruth_dir: str,
            target_size: Tuple[int, int] = (416, 416),
            transform: Optional[Callable] = None,
            threshold: float = 0.25,
    ) -> None:
        self.images_dir = images_dir
        self.groundtruth_dir = groundtruth_dir
        self.target_size = target_size
        self.transform = transform
        self.threshold = threshold

        self.image_files = sorted(os.listdir(images_dir))
        self.groundtruth_files = sorted(os.listdir(groundtruth_dir))

        if len(self.image_files) != len(self.groundtruth_files):
            raise ValueError(
                f"Несовпадение файлов: {len(self.image_files)} img vs "
                f"{len(self.groundtruth_files)} masks."
            )

    def __len__(self) -> int:
        return len(self.image_files)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path = os.path.join(self.images_dir, self.image_files[idx])
        gt_path = os.path.join(self.groundtruth_dir, self.groundtruth_files[idx])

        image = Image.open(img_path).convert("RGB")
        groundtruth = Image.open(gt_path).convert("L")

        image = image.resize(self.target_size, Image.Resampling.LANCZOS)
        groundtruth = groundtruth.resize(self.target_size, Image.Resampling.LANCZOS)

        image_np = np.array(image, dtype=np.float32) / 255.0

        gt_np = np.array(groundtruth, dtype=np.float32) / 255.0
        gt_np = (gt_np > self.threshold).astype(np.float32)
        gt_np = np.expand_dims(gt_np, axis=-1)

        image_tensor = torch.from_numpy(image_np.transpose((2, 0, 1)))
        gt_tensor = torch.from_numpy(gt_np.transpose((2, 0, 1)))

        return image_tensor, gt_tensor


class TestDataset(Dataset):
    """Датасет для инференса на тестовой выборке."""

    def __init__(
            self,
            images_dir: str,
            transform: Optional[Callable] = None,
    ) -> None:
        self.images_dir = images_dir
        self.transform = transform

        def natural_sort_key(s: str):
            return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]

        self.image_folders = sorted(
            [os.path.join(images_dir, f) for f in os.listdir(images_dir) if os.path.isdir(os.path.join(images_dir, f))],
            key=natural_sort_key,
        )

    def __len__(self) -> int:
        return len(self.image_folders)

    def __getitem__(self, idx: int) -> torch.Tensor:
        folder_path = self.image_folders[idx]
        image_files = [f for f in os.listdir(folder_path) if f.lower().endswith((".png", ".jpg", ".jpeg"))]

        if len(image_files) != 1:
            raise ValueError(f"Expected 1 image, found {len(image_files)} in {folder_path}")

        img_path = os.path.join(folder_path, image_files[0])
        image = Image.open(img_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image