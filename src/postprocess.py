"""
Постпроцессинг масок дорог: морфологический гистерезис, Top-Hat Transform,
асимметричная морфология и сглаживание для улучшения связности дорожной сети.
"""

from typing import Optional

import cv2
import numpy as np


def morphological_hysteresis(
    probabilities: np.ndarray,
    threshold_high: float = 0.6,
    threshold_low: float = 0.2,
    fill_iterations: int = 5,
    fill_kernel: int = 7,
) -> np.ndarray:
    """
    Заполняет разрывы между strong-пикселями через итеративное расширение
    с ограничением weak-маской. Адаптация алгоритма гистерезиса Канни.

    Args:
        probabilities: Карта вероятностей [H, W] в диапазоне [0, 1].
        threshold_high: Порог уверенных пикселей дороги.
        threshold_low: Порог возможных пикселей дороги.
        fill_iterations: Количество итераций дилатации.
        fill_kernel: Размер ядра для дилатации.

    Returns:
        Бинарная маска uint8 [H, W] со значениями 0 или 255.
    """
    strong = (probabilities > threshold_high).astype(np.uint8) * 255
    weak = (probabilities > threshold_low).astype(np.uint8) * 255

    result = strong.copy()
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (fill_kernel, fill_kernel))

    for _ in range(fill_iterations):
        result = cv2.dilate(result, kernel, iterations=1)
        result = cv2.bitwise_and(result, weak)

    return result


def top_hat_transform(
    probabilities: np.ndarray,
    kernel_size: int = 19,
    preserve_threshold: float = 0.65,
) -> np.ndarray:
    """
    Выделяет тонкие детали через Top-Hat Transform с сохранением широких
    уверенных областей.

    Args:
        probabilities: Карта вероятностей [H, W] в диапазоне [0, 1].
        kernel_size: Размер эллиптического ядра (должно быть нечётным).
        preserve_threshold: Пиксели выше этого порога сохраняются всегда.

    Returns:
        Преобразованная карта вероятностей float32 [H, W] в диапазоне [0, 1].
    """
    prob_uint8 = (probabilities * 255).astype(np.uint8)

    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

    top_hat = cv2.morphologyEx(prob_uint8, cv2.MORPH_TOPHAT, kernel)
    top_hat_float = top_hat.astype(np.float32) / 255.0

    strong_mask = (probabilities > preserve_threshold).astype(np.float32)
    result = np.maximum(top_hat_float, strong_mask)

    result = np.clip(result, 0, 1)
    if result.max() > 0:
        result = result / result.max()

    return result


def postprocess_road_mask(
    probability_map: Optional[np.ndarray] = None,
    binary_mask: Optional[np.ndarray] = None,
    method: str = "morphological_hysteresis",
    use_top_hat: bool = False,
    top_hat_kernel: int = 19,
    top_hat_preserve_threshold: float = 0.65,
    threshold: float = 0.3,
    threshold_high: float = 0.6,
    threshold_low: float = 0.2,
    fill_iterations: int = 5,
    fill_kernel: int = 7,
    closing_kernel: int = 15,
    dilation_kernel: int = 13,
    erosion_kernel: int = 7,
    smooth_kernel: int = 5,
    smooth_threshold: float = 0.5,
    remove_small_components: bool = False,
    min_area: int = 250,
) -> np.ndarray:
    """
    Полный пайплайн постпроцессинга для масок дорог.

    Последовательность операций:
    1. Top-Hat Transform (опционально) — усиление тонких дорог.
    2. Бинаризация через выбранный метод (hysteresis / simple / otsu).
    3. Асимметричная морфология (dilation + erosion) — склеивание разрывов.
    4. Гауссово размытие + re-binarization — сглаживание границ.
    5. Удаление мелких компонентов (опционально) — фильтрация шума.

    Args:
        probability_map: Карта вероятностей [H, W] в диапазоне [0, 1].
        binary_mask: Готовая бинарная маска uint8 (используется если probability_map=None).
        method: Метод бинаризации ('morphological_hysteresis', 'simple', 'otsu').
        use_top_hat: Применить Top-Hat Transform перед бинаризацией.
        top_hat_kernel: Размер ядра Top-Hat.
        top_hat_preserve_threshold: Порог сохранения широких областей.
        threshold: Порог для методов simple/otsu.
        threshold_high: Верхний порог гистерезиса.
        threshold_low: Нижний порог гистерезиса.
        fill_iterations: Итерации заполнения разрывов.
        fill_kernel: Ядро заполнения.
        closing_kernel: Ядро closing для simple/otsu.
        dilation_kernel: Ядро дилатации.
        erosion_kernel: Ядро эрозии.
        smooth_kernel: Ядро гауссова размытия.
        smooth_threshold: Порог финальной бинаризации после размытия.
        remove_small_components: Удалять ли мелкие связные компоненты.
        min_area: Минимальная площадь компонента для сохранения.

    Returns:
        Обработанная бинарная маска uint8 [H, W] со значениями 0 или 255.
    """
    # Шаг 0: Top-Hat Transform
    if probability_map is not None and use_top_hat:
        probability_map = top_hat_transform(
            probability_map, top_hat_kernel, top_hat_preserve_threshold
        )
        probability_map = np.clip(probability_map, 0, 1)
        if probability_map.max() > 0:
            probability_map = probability_map / probability_map.max()

    # Шаг 1: Бинаризация
    if probability_map is not None:
        if method == "morphological_hysteresis":
            mask = morphological_hysteresis(
                probability_map, threshold_high, threshold_low,
                fill_iterations, fill_kernel
            )
        elif method == "simple":
            mask = (probability_map > threshold).astype(np.uint8) * 255
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (closing_kernel, closing_kernel))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        elif method == "otsu":
            prob_uint8 = (probability_map * 255).astype(np.uint8)
            _, mask = cv2.threshold(prob_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (closing_kernel, closing_kernel))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        else:
            raise ValueError(f"Неизвестный метод: '{method}'. Доступны: morphological_hysteresis, simple, otsu")
    else:
        if binary_mask is None:
            raise ValueError("Укажите probability_map или binary_mask")
        mask = binary_mask.copy()

    # Шаг 2: Дилатация (склеивание разрывов)
    dilation_struct = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilation_kernel, dilation_kernel))
    mask = cv2.dilate(mask, dilation_struct, iterations=1)

    # Шаг 3: Эрозия (отсечение лишнего расширения)
    erosion_struct = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erosion_kernel, erosion_kernel))
    mask = cv2.erode(mask, erosion_struct, iterations=1)

    # Шаг 4: Сглаживание + финальная бинаризация
    mask_float = mask.astype(np.float32) / 255.0
    blurred = cv2.GaussianBlur(mask_float, (smooth_kernel, smooth_kernel), 0)
    result = (blurred > smooth_threshold).astype(np.uint8) * 255

    # Шаг 5: Удаление мелких компонентов
    if remove_small_components:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(result, connectivity=8)
        cleaned = np.zeros_like(result)
        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] >= min_area:
                cleaned[labels == i] = 255
        result = cleaned

    return result