r"""
Устаревшие методы препроцессинга спутниковых снимков для сегментации дорог.
Содержит реализацию Gamma, CLAHE, Retinex, Illumination Subtraction,
Homomorphic Filtering и Ratio of Gaussians.

Примеры запуска:

Illumination Subtraction (источник "свечения"):
python -m scripts.preprocessing.legacy_preprocess
  --input_dir "C:\Users\User\Desktop\road-segmentation\other_datasets\my\yelets\images"
  --output_dir "C:\Users\User\Desktop\road-segmentation\other_datasets\my\_preprocessed"
  --method illumination_subtraction
"""

import argparse
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
from tqdm import tqdm


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def gamma_correction(image: np.ndarray, gamma: float = 1.5) -> np.ndarray:
    """Коррекция гаммы для усиления теней или освещения."""
    img_norm = image.astype(np.float32) / 255.0
    img_corrected = np.power(img_norm, 1.0 / gamma)
    return (img_corrected * 255).astype(np.uint8)


def clahe_enhancement(
    image: np.ndarray,
    clip_limit: float = 3.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Адаптивное выравнивание гистограммы (CLAHE) в пространстве LAB."""
    img_lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    img_lab[:, :, 0] = clahe.apply(img_lab[:, :, 0])
    return cv2.cvtColor(img_lab, cv2.COLOR_LAB2RGB)


def single_scale_retinex(image: np.ndarray, sigma: float = 80.0) -> np.ndarray:
    """
    Single Scale Retinex через логарифмическое вычитание.
    Оптимизировано через даунскейл для избежания зависаний при большом sigma.
    """
    img_float = image.astype(np.float32)
    h, w = img_float.shape[:2]

    # Адаптивный масштаб для скорости
    scale_factor = max(1.0, sigma / 20.0)
    new_w, new_h = int(w / scale_factor), int(h / scale_factor)

    if new_w < 1 or new_h < 1:
        return image.copy()

    img_small = cv2.resize(img_float, (new_w, new_h), interpolation=cv2.INTER_AREA)
    small_sigma = sigma / scale_factor
    ksize = int(small_sigma * 6) | 1
    ksize = min(ksize, min(new_w, new_h))

    illumination_small = cv2.GaussianBlur(img_small, (ksize, ksize), small_sigma)
    illumination_full = cv2.resize(illumination_small, (w, h), interpolation=cv2.INTER_LINEAR)

    retinex = np.log(img_float + 1.0) - np.log(illumination_full + 1.0)

    retinex_min = retinex.min()
    retinex_max = retinex.max()
    retinex_norm = (retinex - retinex_min) / (retinex_max - retinex_min + 1e-7)

    return (retinex_norm * 255).astype(np.uint8)


def illumination_subtraction(image: np.ndarray, blur_size: int = 41) -> np.ndarray:
    """
    Вычитание освещения из канала яркости (L) в пространстве LAB.
    Сохраняет цветовую информацию (A, B каналы).

    Примечание: Этот метод часто вызывал эффект "свечения" (halo effect)
    вокруг объектов с резкими перепадами яркости.
    """
    img_lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = img_lab[:, :, 0]

    if blur_size % 2 == 0:
        blur_size += 1

    illumination = cv2.GaussianBlur(L, (blur_size, blur_size), 0)

    # Вычитаем освещение, добавляем среднюю яркость (128)
    L_corrected = L - illumination + 128.0
    L_corrected = np.clip(L_corrected, 0, 255)

    img_lab[:, :, 0] = L_corrected

    return cv2.cvtColor(img_lab.astype(np.uint8), cv2.COLOR_LAB2RGB)


def homomorphic_filter(
    image: np.ndarray,
    gamma_low: float = 0.3,
    gamma_high: float = 1.5,
    cutoff: int = 30,
    order: int = 2,
) -> np.ndarray:
    """
    Homomorphic filtering для удаления теней.
    Работает в частотной области на канале яркости, сохраняя цвет в LAB.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) + 1.0

    # Переход в частотную область
    img_log = np.log(gray)
    img_fft_shift = np.fft.fftshift(np.fft.fft2(img_log))

    # Создание фильтра Баттерворта
    rows, cols = gray.shape
    crow, ccol = rows // 2, cols // 2
    u = np.arange(-crow, rows - crow)
    v = np.arange(-ccol, cols - ccol)
    U, V = np.meshgrid(u, v)
    D = np.sqrt(U**2 + V**2)

    H = (gamma_high - gamma_low) * (1 / (1 + (cutoff / (D + 1e-7))**(2 * order))) + gamma_low

    # Применение фильтра
    img_filtered = np.fft.ifft2(np.fft.ifftshift(img_fft_shift * H))
    img_result = np.exp(np.real(img_filtered)) - 1.0

    # Нормализация
    img_result = cv2.normalize(img_result, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # Замена канала L в оригинальном изображении
    img_lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)
    img_lab[:, :, 0] = img_result.astype(np.float32)

    return cv2.cvtColor(img_lab.astype(np.uint8), cv2.COLOR_LAB2RGB)


def ratio_of_gaussians(
    image: np.ndarray,
    sigma_small: float = 1.0,
    sigma_large: float = 50.0,
) -> np.ndarray:
    """
    Ratio of Gaussians через оценку карты освещения в пространстве LAB.
    Предотвращает искажение цветов и чрезмерное размытие структур.
    """
    img_lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)
    L_channel = img_lab[:, :, 0]
    eps = 1e-6

    # Гауссианы только к каналу яркости
    blur_small = cv2.GaussianBlur(L_channel, (0, 0), sigma_small)
    blur_large = cv2.GaussianBlur(L_channel, (0, 0), sigma_large)

    # Отношение локального и глобального освещения
    ratio_map = blur_small / (blur_large + eps)
    log_ratio = np.log(ratio_map + eps)

    # Линейная нормализация в [0, 255]
    norm_min = log_ratio.min()
    norm_max = log_ratio.max()
    if norm_max > norm_min:
        normalized_L = (log_ratio - norm_min) / (norm_max - norm_min) * 255.0
    else:
        normalized_L = np.full_like(log_ratio, 128.0)

    img_lab[:, :, 0] = normalized_L

    return cv2.cvtColor(img_lab.astype(np.uint8), cv2.COLOR_LAB2RGB)


def preprocess_image(image: np.ndarray, method: str, **kwargs) -> np.ndarray:
    """Диспетчер методов препроцессинга."""
    dispatch_map = {
        "gamma": lambda img, kw: gamma_correction(img, gamma=kw.get("gamma", 1.5)),
        "clahe": lambda img, kw: clahe_enhancement(
            img,
            clip_limit=kw.get("clip_limit", 3.0),
            tile_grid_size=kw.get("tile_grid_size", (8, 8)),
        ),
        "retinex": lambda img, kw: single_scale_retinex(img, sigma=kw.get("sigma", 80.0)),
        "illumination_subtraction": lambda img, kw: illumination_subtraction(
            img, blur_size=kw.get("blur_size", 41)
        ),
        "homomorphic": lambda img, kw: homomorphic_filter(
            img,
            gamma_low=kw.get("gamma_low", 0.3),
            gamma_high=kw.get("gamma_high", 1.5),
            cutoff=kw.get("cutoff", 30),
            order=kw.get("order", 2),
        ),
        "ratio_gaussians": lambda img, kw: ratio_of_gaussians(
            img,
            sigma_small=kw.get("sigma_small", 1.0),
            sigma_large=kw.get("sigma_large", 50.0),
        ),
    }

    if method not in dispatch_map:
        raise ValueError(f"Неизвестный метод: '{method}'. Доступны: {list(dispatch_map.keys())}")

    return dispatch_map[method](image, kwargs)


def find_images(directory: Path) -> list[Path]:
    """Находит все изображения в директории (без рекурсии)."""
    return sorted([
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Устаревший препроцессинг снимков")
    parser.add_argument("--input_dir", type=Path, required=True, help="Папка с исходными изображениями")
    parser.add_argument("--output_dir", type=Path, required=True, help="Папка для обработанных изображений")
    parser.add_argument(
        "--method",
        type=str,
        default="illumination_subtraction",
        choices=[
            "gamma",
            "clahe",
            "retinex",
            "illumination_subtraction",
            "homomorphic",
            "ratio_gaussians",
        ],
        help="Метод обработки",
    )

    # Параметры Gamma
    parser.add_argument("--gamma", type=float, default=1.5, help="Коэффициент гамма")

    # Параметры CLAHE
    parser.add_argument("--clip_limit", type=float, default=3.0, help="Ограничение контраста CLAHE")
    parser.add_argument("--grid_size", type=int, nargs=2, default=[8, 8], metavar=("W", "H"), help="Размер сетки CLAHE")

    # Параметры Retinex
    parser.add_argument("--sigma", type=float, default=80.0, help="Sigma гауссова размытия для Retinex")

    # Параметры Illumination Subtraction
    parser.add_argument("--blur_size", type=int, default=41, help="Размер ядра размытия для Illumination Subtraction")

    # Параметры Homomorphic
    parser.add_argument("--gamma_low", type=float, default=0.3, help="Подавление низких частот (homomorphic)")
    parser.add_argument("--gamma_high", type=float, default=1.5, help="Усиление высоких частот (homomorphic)")
    parser.add_argument("--cutoff", type=int, default=30, help="Частота среза (homomorphic)")
    parser.add_argument("--order", type=int, default=2, help="Порядок фильтра Баттерворта (homomorphic)")

    # Параметры Ratio of Gaussians
    parser.add_argument("--sigma_small", type=float, default=1.0, help="Малая сигма (ratio_gaussians)")
    parser.add_argument("--sigma_large", type=float, default=50.0, help="Большая сигма (ratio_gaussians)")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    images = find_images(args.input_dir)

    if not images:
        print(f"Изображения не найдены в {args.input_dir}")
        return

    print(f"Найдено {len(images)} изображений. Метод: {args.method}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    processed = 0
    for img_path in tqdm(images, desc="Preprocessing"):
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"Warning: Не удалось прочитать {img_path.name}")
            continue

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Сборка kwargs из аргументов CLI
        kwargs: Dict[str, any] = {}
        if args.method == "gamma":
            kwargs["gamma"] = args.gamma
        elif args.method == "clahe":
            kwargs["clip_limit"] = args.clip_limit
            kwargs["tile_grid_size"] = tuple(args.grid_size)
        elif args.method == "retinex":
            kwargs["sigma"] = args.sigma
        elif args.method == "illumination_subtraction":
            kwargs["blur_size"] = args.blur_size
        elif args.method == "homomorphic":
            kwargs.update({
                "gamma_low": args.gamma_low,
                "gamma_high": args.gamma_high,
                "cutoff": args.cutoff,
                "order": args.order,
            })
        elif args.method == "ratio_gaussians":
            kwargs.update({
                "sigma_small": args.sigma_small,
                "sigma_large": args.sigma_large,
            })

        result = preprocess_image(img_rgb, method=args.method, **kwargs)

        out_path = args.output_dir / img_path.name
        cv2.imwrite(str(out_path), cv2.cvtColor(result, cv2.COLOR_RGB2BGR))
        processed += 1

    print(f"Обработано {processed}/{len(images)} изображений -> {args.output_dir}")


if __name__ == "__main__":
    main()