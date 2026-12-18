r"""
Пошаговая визуализация пайплайна постпроцессинга для диагностики разрывов и артефактов.
Сохраняет результат каждого этапа отдельно и сводное изображение всех 9 шагов.

Пример запуска:
    python -m scripts.visualization_and_metrics.postprocessing_visualization
      --prob_file predictions/test_masks/0053_test_53_prob.npy
      --image_file C:\Users\User\Desktop\road-segmentation\dataset\test_set_images\test_53\test_53.png
      --output_dir predictions/test_masks/debug
      --use_top_hat
      --top_hat_kernel 30
      --top_hat_preserve_threshold 0.65
      --threshold_high 0.4
      --threshold_low 0.25
      --fill_iterations 20
      --fill_kernel 7
      --dilation_kernel 11
      --erosion_kernel 7
      --smooth_kernel 21
      --smooth_threshold 0.6
      --min_area 350
"""

import argparse
from pathlib import Path
from typing import Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np

from src.postprocess import morphological_hysteresis, top_hat_transform


def save_prob_map(probabilities: np.ndarray, path: Path, title: str) -> None:
    """Сохраняет карту вероятностей как тепловую карту."""
    plt.figure(figsize=(10, 10))
    plt.imshow(probabilities, cmap="hot", vmin=0, vmax=1)
    plt.colorbar()
    plt.title(title, fontsize=14)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_mask(mask: np.ndarray, path: Path, title: str) -> None:
    """Сохраняет бинарную маску как grayscale-изображение."""
    plt.figure(figsize=(10, 10))
    plt.imshow(mask, cmap="gray")
    plt.title(title, fontsize=14)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def overlay_mask_on_image(
    image: np.ndarray, mask: np.ndarray, alpha: float = 0.7
) -> np.ndarray:
    """Накладывает маску красным цветом на исходное RGB-изображение."""
    result = image.copy()
    road_pixels = mask > 0
    if not road_pixels.any():
        return result
    result[road_pixels, 0] = (
        image[road_pixels, 0] * (1 - alpha) + 255 * alpha
    ).astype(np.uint8)
    result[road_pixels, 1] = (image[road_pixels, 1] * (1 - alpha)).astype(np.uint8)
    result[road_pixels, 2] = (image[road_pixels, 2] * (1 - alpha)).astype(np.uint8)
    return result


def debug_postprocess(
    prob_file: Path,
    image_file: Path,
    output_dir: Path,
    use_top_hat: bool,
    top_hat_kernel: int,
    top_hat_preserve_threshold: float,
    threshold_high: float,
    threshold_low: float,
    fill_iterations: int,
    fill_kernel: int,
    dilation_kernel: int,
    erosion_kernel: int,
    smooth_kernel: int,
    smooth_threshold: float,
    min_area: int,
) -> None:
    """Выполняет постпроцессинг по 9 шагам и сохраняет визуализацию каждого этапа."""

    # Загрузка данных
    probabilities = np.load(prob_file)
    print(f"Карта вероятностей: {probabilities.shape}, "
          f"range=[{probabilities.min():.4f}, {probabilities.max():.4f}]")

    image = cv2.imread(str(image_file))
    if image is None:
        raise FileNotFoundError(f"Не удалось загрузить изображение: {image_file}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    print(f"Изображение: {image.shape}")

    # Масштабирование карты вероятностей под размер изображения
    if probabilities.shape != image.shape[:2]:
        print(f"Ресайз маски {probabilities.shape} -> {image.shape[:2]}")
        probabilities = cv2.resize(
            probabilities,
            (image.shape[1], image.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    # === ШАГ 1: Исходная карта вероятностей ===
    save_prob_map(probabilities, output_dir / "step1_raw_prob.png",
                  "Step 1: Raw Probability Map")
    print("Step 1 saved: raw probability map")

    # === ШАГ 2 и 3: Top-Hat и комбинирование с strong-маской ===
    top_hat_float: Optional[np.ndarray] = None
    combined_raw: Optional[np.ndarray] = None
    working_prob = probabilities

    if use_top_hat:
        working_prob = top_hat_transform(
            probabilities,
            kernel_size=top_hat_kernel,
            preserve_threshold=top_hat_preserve_threshold,
        )

        # Чистый Top-Hat без наложения strong-маски
        prob_uint8 = (probabilities * 255).astype(np.uint8)
        kernel_th = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (top_hat_kernel, top_hat_kernel)
        )
        top_hat_only = cv2.morphologyEx(prob_uint8, cv2.MORPH_TOPHAT, kernel_th)
        top_hat_float = top_hat_only.astype(np.float32) / 255.0

        save_prob_map(top_hat_float, output_dir / "step2_after_tophat.png",
                      f"Step 2: After Top-Hat ONLY (kernel={top_hat_kernel})")
        print(f"Step 2 saved: Top-Hat only, "
              f"range=[{top_hat_float.min():.4f}, {top_hat_float.max():.4f}]")

        # Комбинирование до финальной нормализации
        strong_preserved = (probabilities > top_hat_preserve_threshold).astype(np.float32)
        combined_raw = np.maximum(top_hat_float, strong_preserved)

        save_prob_map(combined_raw, output_dir / "step3_combined_with_strong.png",
                      f"Step 3: Combined with Strong Mask "
                      f"(thr={top_hat_preserve_threshold}) [BEFORE NORM]")
        print("Step 3 saved: combined with strong areas (raw)")
    else:
        print("Top-Hat отключен, пропускаем шаги 2-3")

    # === ШАГ 4: Морфологический гистерезис ===
    mask_hysteresis = morphological_hysteresis(
        working_prob,
        threshold_high=threshold_high,
        threshold_low=threshold_low,
        fill_iterations=fill_iterations,
        fill_kernel=fill_kernel,
    )
    save_mask(mask_hysteresis, output_dir / "step4_hysteresis.png",
              f"Step 4: Morphological Hysteresis "
              f"(high={threshold_high}, low={threshold_low}, iter={fill_iterations})")
    print(f"Step 4 saved: hysteresis, pixels={np.sum(mask_hysteresis > 0)}")

    # === ШАГ 5: Дилатация ===
    dil_struct = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (dilation_kernel, dilation_kernel)
    )
    mask_dilated = cv2.dilate(mask_hysteresis, dil_struct, iterations=1)
    save_mask(mask_dilated, output_dir / "step5_dilated.png",
              f"Step 5: Dilation (kernel={dilation_kernel})")
    print(f"Step 5 saved: dilation, pixels={np.sum(mask_dilated > 0)}")

    # === ШАГ 6: Эрозия ===
    ero_struct = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (erosion_kernel, erosion_kernel)
    )
    mask_eroded = cv2.erode(mask_dilated, ero_struct, iterations=1)
    save_mask(mask_eroded, output_dir / "step6_eroded.png",
              f"Step 6: Erosion (kernel={erosion_kernel})")
    print(f"Step 6 saved: erosion, pixels={np.sum(mask_eroded > 0)}")

    # === ШАГ 7: Гауссово размытие (grayscale) ===
    mask_float = mask_eroded.astype(np.float32) / 255.0
    blurred = cv2.GaussianBlur(mask_float, (smooth_kernel, smooth_kernel), 0)
    save_mask(blurred, output_dir / "step7_blurred.png",
              f"Step 7: Gaussian Blur (kernel={smooth_kernel})")
    print(f"Step 7 saved: gaussian blur, "
          f"range=[{blurred.min():.4f}, {blurred.max():.4f}]")

    # === ШАГ 8: Re-binarization ===
    mask_thresholded = (blurred > smooth_threshold).astype(np.uint8) * 255
    save_mask(mask_thresholded, output_dir / "step8_thresholded.png",
              f"Step 8: Re-thresholding (thr={smooth_threshold})")
    print(f"Step 8 saved: re-binarization, "
          f"pixels={np.sum(mask_thresholded > 0)}")

    # === ШАГ 9: Удаление мелких компонентов ===
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask_thresholded, connectivity=8
    )
    result = np.zeros_like(mask_thresholded)
    removed_count = 0
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= min_area:
            result[labels == i] = 255
        else:
            removed_count += 1
    save_mask(result, output_dir / "step9_final_cleaned.png",
              f"Step 9: Final (min_area={min_area})")
    print(f"Step 9 saved: small components removed ({removed_count} removed), "
          f"final pixels={np.sum(result > 0)}")

    # === Финальный оверлей ===
    overlay_final = overlay_mask_on_image(image, result, alpha=0.7)
    cv2.imwrite(
        str(output_dir / "final_overlay.png"),
        cv2.cvtColor(overlay_final, cv2.COLOR_RGB2BGR),
    )
    print("Saved: final overlay")

    # === Сводное изображение всех этапов ===
    fallback_prob = probabilities
    fig, axes = plt.subplots(3, 3, figsize=(24, 16))

    steps_to_plot: list[Tuple[int, int, np.ndarray, str, str]] = [
        (0, 0, fallback_prob, "Step 1: Raw Prob", "hot"),
        (0, 1, top_hat_float if use_top_hat else fallback_prob,
         "Step 2: Top-Hat Only", "hot"),
        (0, 2, combined_raw if use_top_hat else fallback_prob,
         "Step 3: Combined w/ Strong", "hot"),
        (1, 0, mask_hysteresis, "Step 4: Hysteresis", "gray"),
        (1, 1, mask_dilated, "Step 5: Dilation", "gray"),
        (1, 2, mask_eroded, "Step 6: Erosion", "gray"),
        (2, 0, blurred, "Step 7: Gaussian Blur", "gray"),
        (2, 1, mask_thresholded, "Step 8: Threshold", "gray"),
        (2, 2, result, "Step 9: Final Cleaned", "gray"),
    ]

    for r, c, data, title, cmap in steps_to_plot:
        axes[r, c].imshow(data, cmap=cmap)
        axes[r, c].set_title(title, fontsize=18, fontweight="bold")
        axes[r, c].axis("off")

    plt.suptitle("Postprocessing Pipeline", fontsize=24, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_dir / "all_steps_summary.png", dpi=150)
    plt.close()
    print("\nSummary image saved: all_steps_summary.png")

    # === Таблица анализа связности ===
    print("\n" + "=" * 70)
    print("АНАЛИЗ ИЗМЕНЕНИЯ СВЯЗНОСТИ ПО ШАГАМ")
    print("=" * 70)
    steps_data = [
        ("Hysteresis", mask_hysteresis),
        ("Dilated", mask_dilated),
        ("Eroded", mask_eroded),
        ("Thresholded", mask_thresholded),
        ("Final", result),
    ]
    print(f"{'Этап':<15} {'Компонентов':>12} {'Пикселей':>12}")
    print("-" * 40)
    for name, mask in steps_data:
        n_comp, _, _, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        total_px = np.sum(mask > 0)
        print(f"{name:<15} {n_comp - 1:>12} {total_px:>12}")
    print("=" * 70)
    print("Резкий рост компонентов = появление разрывов на этом шаге.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Пошаговая визуализация постпроцессинга")
    parser.add_argument("--prob_file", type=Path, required=True,
                        help="Путь к карте вероятностей (.npy)")
    parser.add_argument("--image_file", type=Path, required=True,
                        help="Путь к исходному RGB-изображению")
    parser.add_argument("--output_dir", type=Path, required=True,
                        help="Директория для сохранения результатов")

    parser.add_argument("--use_top_hat", action="store_true",
                        help="Применить Top-Hat Transform")
    parser.add_argument("--top_hat_kernel", type=int, default=19,
                        help="Размер ядра Top-Hat")
    parser.add_argument("--top_hat_preserve_threshold", type=float, default=0.65,
                        help="Порог сохранения широких уверенных областей")

    parser.add_argument("--threshold_high", type=float, default=0.6,
                        help="Верхний порог гистерезиса")
    parser.add_argument("--threshold_low", type=float, default=0.2,
                        help="Нижний порог гистерезиса")
    parser.add_argument("--fill_iterations", type=int, default=5,
                        help="Количество итераций заполнения разрывов")
    parser.add_argument("--fill_kernel", type=int, default=7,
                        help="Ядро заполнения разрывов")

    parser.add_argument("--dilation_kernel", type=int, default=13,
                        help="Ядро дилатации")
    parser.add_argument("--erosion_kernel", type=int, default=7,
                        help="Ядро эрозии")
    parser.add_argument("--smooth_kernel", type=int, default=5,
                        help="Ядро гауссова размытия")
    parser.add_argument("--smooth_threshold", type=float, default=0.5,
                        help="Порог финальной бинаризации")
    parser.add_argument("--min_area", type=int, default=250,
                        help="Минимальная площадь компонента")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    debug_postprocess(
        prob_file=args.prob_file,
        image_file=args.image_file,
        output_dir=args.output_dir,
        use_top_hat=args.use_top_hat,
        top_hat_kernel=args.top_hat_kernel,
        top_hat_preserve_threshold=args.top_hat_preserve_threshold,
        threshold_high=args.threshold_high,
        threshold_low=args.threshold_low,
        fill_iterations=args.fill_iterations,
        fill_kernel=args.fill_kernel,
        dilation_kernel=args.dilation_kernel,
        erosion_kernel=args.erosion_kernel,
        smooth_kernel=args.smooth_kernel,
        smooth_threshold=args.smooth_threshold,
        min_area=args.min_area,
    )
    print(f"\nВсе этапы сохранены в: {args.output_dir}")


if __name__ == "__main__":
    main()