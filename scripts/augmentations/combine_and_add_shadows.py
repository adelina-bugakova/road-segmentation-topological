r"""
Добавление синтетических теней (блобов) к изображениям для расширения датасета.
Генерирует детерминированные карты затемнения и применяет их к исходным парам (изображение, маска).

Пример запуска:
    python -m scripts.augmentations.combine_and_add_shadows -
      --sources "Yelets:C:\Users\User\Desktop\road-segmentation\other_datasets\my\yelets\images,C:\Users\User\Desktop\road-segmentation\other_datasets\my\yelets\groundtruth"
        "SpB:C:\Users\User\Desktop\road-segmentation\other_datasets\my\saint_petersburg\train\images,C:\Users\User\Desktop\road-segmentation\other_datasets\my\saint_petersburg\train\masks"
      --output_dir "C:\Users\User\Desktop\road-segmentation\other_datasets\my\aug_shadows"
      --max_output_images 20
      --n_augs 2
      --max_blobs 6
      --blur_range 3 5
      --darkness_range 0.35 0.65
      --irregularity_range 0.75 1.0
      --radius_frac_range 0.05 0.15
      --seed 1
"""

import argparse
import math
import random
from pathlib import Path
from typing import List, Tuple, Dict, Any

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image, ImageDraw, ImageFilter


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def parse_sources(sources_str: str) -> List[Dict[str, Path]]:
    """
    Парсит строку источников формата 'name:img_dir,gt_dir'.
    Корректно обрабатывает Windows-пути с буквами дисков (C:\...).
    Разделение происходит только по первому двоеточию.
    """
    result = []
    for src in sources_str.split():
        colon_idx = src.find(":")
        if colon_idx == -1:
            raise ValueError(f"Неверный формат источника '{src}'. Ожидается name:img_dir,gt_dir")

        name = src[:colon_idx]
        paths_part = src[colon_idx + 1:]

        path_parts = paths_part.split(",")
        if len(path_parts) != 2:
            raise ValueError(
                f"Ожидалось ровно два пути через запятую после двоеточия в '{src}'. "
                f"Найдено {len(path_parts)} частей."
            )

        img_dir, gt_dir = path_parts
        result.append({
            "name": name.strip(),
            "image_dir": Path(img_dir.strip()),
            "gt_dir": Path(gt_dir.strip()),
        })
    return result


def generate_shadow_map(
    size: Tuple[int, int],
    n_blobs: int,
    blur: float,
    max_darkness: float,
    rng: random.Random,
    irregularity_range: Tuple[float, float],
    radius_frac_range: Tuple[float, float],
) -> np.ndarray:
    """
    Генерирует карту затемнения [H, W] в диапазоне [0, max_darkness].

    Args:
        size: Размер изображения (width, height).
        n_blobs: Количество теневых пятен.
        blur: Радиус размытия краёв теней.
        max_darkness: Максимальная степень затемнения (0..1).
        rng: Экземпляр генератора случайных чисел.
        irregularity_range: Диапазон искажения формы пятна (1.0 = ровный эллипс).
        radius_frac_range: Диапазон радиуса пятна как доля от размера изображения.
    """
    w, h = size
    canvas = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(canvas)

    for _ in range(n_blobs):
        cx = rng.uniform(0, w)
        cy = rng.uniform(0, h)
        rx = rng.uniform(w * radius_frac_range[0], w * radius_frac_range[1])
        ry = rng.uniform(h * radius_frac_range[0], h * radius_frac_range[1])
        level = int(255 * rng.uniform(0.5, 1.0))

        n_pts = rng.randint(8, 16)
        offset = rng.uniform(0, 2 * math.pi)
        pts = []
        for i in range(n_pts):
            ang = offset + 2 * math.pi * i / n_pts
            jitter = rng.uniform(*irregularity_range)
            pts.append((cx + rx * jitter * math.cos(ang), cy + ry * jitter * math.sin(ang)))
        draw.polygon(pts, fill=level)

    safe_blur = min(int(blur), max(2, min(w, h) // 8))
    if safe_blur > 0:
        canvas = canvas.filter(ImageFilter.GaussianBlur(safe_blur))

    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    return arr * max_darkness


def apply_shadows(img_tensor: torch.Tensor, shadow_arr: np.ndarray) -> torch.Tensor:
    """Применяет карту затемнения к тензору изображения [3, H, W]."""
    factor = torch.from_numpy(1.0 - shadow_arr).unsqueeze(0)
    return (img_tensor * factor).clamp(0, 1)


def find_pairs(image_dir: Path, gt_dir: Path) -> List[Tuple[Path, Path]]:
    """Находит пары (изображение, маска) в указанных директориях."""
    if not image_dir.exists() or not gt_dir.exists():
        print(f"  [warn] Пропуск {image_dir} — директория не найдена")
        return []

    pairs = []
    for img_path in sorted(image_dir.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
            continue

        mask = gt_dir / img_path.name
        if not mask.exists():
            for ext in IMAGE_EXTS:
                cand = gt_dir / (img_path.stem + ext)
                if cand.exists():
                    mask = cand
                    break

        if not mask.exists():
            print(f"  [warn] Нет маски для {img_path.name}")
            continue
        pairs.append((img_path, mask))
    return pairs


def collect_all(sources: List[Dict[str, Path]]) -> List[Dict[str, Any]]:
    """Собирает все пары из всех источников."""
    all_pairs = []
    for src in sources:
        found = find_pairs(src["image_dir"], src["gt_dir"])
        print(f"  [{src['name']}] Найдено {len(found)} пар")
        for i, (img, mask) in enumerate(found):
            all_pairs.append({
                "source": src["name"],
                "src_idx": i,
                "img": img,
                "mask": mask,
            })
    return all_pairs


def save_augmented(
    pairs: List[Dict[str, Any]],
    out_images: Path,
    out_gt: Path,
    num_augs: int,
    params_cache: Dict[Tuple[str, int], list],
    seed: int,
    max_blobs: int,
    blur_range: Tuple[float, float],
    darkness_range: Tuple[float, float],
    irregularity_range: Tuple[float, float],
    radius_frac_range: Tuple[float, float],
) -> None:
    """Сохраняет аугментированные пары в целевые директории."""
    out_images.mkdir(parents=True, exist_ok=True)
    out_gt.mkdir(parents=True, exist_ok=True)

    total = len(pairs) * num_augs
    done = 0

    for i, p in enumerate(pairs, start=1):
        img = Image.open(p["img"]).convert("RGB")
        mask = Image.open(p["mask"])

        key = (p["source"], p["src_idx"])
        if key not in params_cache:
            rng = random.Random(f"{seed}:{key[0]}:{key[1]}")
            params_cache[key] = []
            for _ in range(num_augs):
                params_cache[key].append({
                    "n_blobs": rng.randint(0, max_blobs),
                    "blur": rng.uniform(*blur_range),
                    "max_darkness": rng.uniform(*darkness_range),
                    "seed": rng.randint(0, 2**31 - 1),
                })

        for a in range(num_augs):
            pr = params_cache[key][a]
            shadow_rng = random.Random(pr["seed"])
            shadow = generate_shadow_map(
                img.size,
                pr["n_blobs"],
                pr["blur"],
                pr["max_darkness"],
                shadow_rng,
                irregularity_range=irregularity_range,
                radius_frac_range=radius_frac_range,
            )

            t = TF.to_tensor(img)
            t = apply_shadows(t, shadow)
            aug_img = TF.to_pil_image(t)

            name = f"{p['source']}_{p['src_idx']:06d}_a{a}.png"
            aug_img.save(out_images / name)
            mask.save(out_gt / name)
            done += 1

        if i % 100 == 0:
            print(f"    Обработано {i}/{len(pairs)} изображений → {done}/{total} пар")

    print(f"    Готово: сохранено {done} пар")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Добавление синтетических теней к датасету")
    parser.add_argument("--sources", type=str, required=True, nargs="+",
                        help="Источники в формате name:img_dir,gt_dir")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Корневая директория для выхода")
    parser.add_argument("--max_output_images", type=int, default=None,
                        help="Максимальное общее количество выходных изображений (включая оригиналы и аугментации). " \
                             "Если None — обрабатываются все источники.")
    parser.add_argument("--n_augs", type=int, default=2,
                        help="Количество аугментаций на изображение")
    parser.add_argument("--seed", type=int, default=1,
                        help="Seed для воспроизводимости")
    parser.add_argument("--max_blobs", type=int, default=6,
                        help="Максимальное количество теневых пятен")
    parser.add_argument("--blur_range", type=float, nargs=2, default=[5.0, 15.0], metavar=("MIN", "MAX"),
                        help="Диапазон размытия теней (px)")
    parser.add_argument("--darkness_range", type=float, nargs=2, default=[0.35, 0.65], metavar=("MIN", "MAX"),
                        help="Диапазон интенсивности затемнения (0-1)")
    parser.add_argument("--irregularity_range", type=float, nargs=2, default=[0.75, 1.0], metavar=("MIN", "MAX"),
                        help="Диапазон искажения формы пятен (1.0 = ровный эллипс)")
    parser.add_argument("--radius_frac_range", type=float, nargs=2, default=[0.05, 0.15], metavar=("MIN", "MAX"),
                        help="Диапазон радиуса пятен как доля от размера изображения")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sources = parse_sources(" ".join(args.sources))

    print("Источники:")
    all_pairs = collect_all(sources)
    print(f"Всего пар: {len(all_pairs)}")
    if not all_pairs:
        print("Нет данных для обработки.")
        return

    rng = random.Random(args.seed)
    rng.shuffle(all_pairs)

    # С ограничением общего числа сохраненных файлов
    if args.max_output_images is not None:
        # Сколько уникальных источников мы можем позволить себе обработать?
        allowed_sources_count = args.max_output_images // args.n_augs

        if allowed_sources_count == 0 and args.max_output_images > 0:
            # Если лимит меньше, чем один набор аугментаций
            allowed_sources_count = 1

        # Обрезаем список пар до необходимого количества
        all_pairs = all_pairs[:allowed_sources_count]
        print(f"Лимит установлен: {args.max_output_images} выходных изображений.")
        print(f"Будет обработано источников: {len(all_pairs)} (по {args.n_augs} аугментаций каждый)")

        if len(all_pairs) == 0:
            print("Недостаточно ресурсов для удовлетворения лимита с текущим n_augs.")
            return

    params_cache: Dict[Tuple[str, int], list] = {}
    output_path = Path(args.output_dir)

    total_expected = len(all_pairs) * args.n_augs
    print(f"\nОбработка: {len(all_pairs)} × {args.n_augs} = {total_expected} пар")

    save_augmented(
        pairs=all_pairs,
        out_images=output_path / "images",
        out_gt=output_path / "groundtruth",
        num_augs=args.n_augs,
        params_cache=params_cache,
        seed=args.seed,
        max_blobs=args.max_blobs,
        blur_range=tuple(args.blur_range),
        darkness_range=tuple(args.darkness_range),
        irregularity_range=tuple(args.irregularity_range),
        radius_frac_range=tuple(args.radius_frac_range),
    )


if __name__ == "__main__":
    main()