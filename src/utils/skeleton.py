"""
Алгоритм скелетонизации и топологической обработки масок дорог.
Единственная функция — построение скелета с адаптивной шириной через medial_axis.
"""

from typing import Tuple

import cv2
import numpy as np
from skimage.morphology import medial_axis


def skeleton_with_width(
    mask: np.ndarray,
    width_factor: float = 0.5,
    smooth_kernel: int = 15,
    debug: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Скелет с адаптивной толщиной, усреднённой по гауссовому окну.

    Использует medial_axis для получения карты расстояний до границы маски,
    затем сглаживает её и строит толстый скелет как область, где расстояние
    превышает порог, зависящий от width_factor.

    Args:
        mask: Исходная бинарная маска дороги (uint8, 0 или 255).
        width_factor: Доля максимальной ширины для толстого скелета (0.0–1.0).
            0.0 → тонкий скелет, 1.0 → вся маска.
        smooth_kernel: Размер окна гауссова сглаживания ширины (нечётное).
        debug: Выводить ли отладочную статистику.

    Returns:
        Кортеж (thin_skeleton, thick_skeleton), оба uint8 [H, W], 0 или 255.
    """
    binary = np.asarray(mask > 0, dtype=bool)
    skel_bool, distance = medial_axis(binary, return_distance=True)
    thin_skeleton = (skel_bool.astype(np.uint8) * 255)

    if debug:
        print(f"   Skeleton pixels: {np.sum(skel_bool)}")
        print(f"   Distance raw: [{distance.min():.1f}, {distance.max():.1f}]")

    # Сглаживание расстояния только внутри маски
    if smooth_kernel > 1:
        if smooth_kernel % 2 == 0:
            smooth_kernel += 1

        dist_masked = distance * binary.astype(np.float32)
        dist_smooth = cv2.GaussianBlur(dist_masked, (smooth_kernel, smooth_kernel), 0)
        mask_smooth = cv2.GaussianBlur(binary.astype(np.float32), (smooth_kernel, smooth_kernel), 0)
        mask_smooth = np.maximum(mask_smooth, 1e-5)
        distance_smoothed = dist_smooth / mask_smooth
    else:
        distance_smoothed = distance

    if debug:
        print(f"   Distance smoothed: [{distance_smoothed.min():.1f}, {distance_smoothed.max():.1f}]")

    threshold = distance_smoothed.max() * (1.0 - width_factor)
    thick_bool = distance_smoothed >= threshold
    thick_skeleton = (thick_bool.astype(np.uint8) * 255)
    thick_skeleton = cv2.bitwise_and(thick_skeleton, mask)

    if debug:
        n_thick = np.sum(thick_skeleton > 0)
        n_thin = max(np.sum(thin_skeleton > 0), 1)
        print(f"   Thick skeleton pixels: {n_thick}")
        print(f"   Ratio thick/thin: {n_thick / n_thin:.2f}x")

    return thin_skeleton, thick_skeleton