r"""
Построение датасета из одного российского города/региона на основе локальных PBF-файлов OSM и снимков Esri.
Извлекает дороги по тегам highway, оценивает их ширину через эвристики и растеризует пары (снимок, маска).

Поддерживает три режима определения области:
1. circle (по умолчанию): Искусственный круг радиусом R км вокруг центра города.
2. polygon: Реальная граница населенного пункта (город/поселок).
3. admin: Административная граница региона (область, край, республика) или района.

Примеры запуска:

# Режим Circle (быстрый старт для небольшого участка):
python -m scripts.dataset_processing.OSM_RU_dataset.build_ru_dataset
  --city "Yelets, Russia"
  --pbf_path "C:/Users/User/Desktop/road-segmentation/other_datasets/central-fed-district-261205.osm.pbf"
  --output_root "C:/Users/User/Desktop/road-segmentation/other_datasets/my"
  --area_mode circle
  --radius_km 5
  --tile_size 400
  --mpp 0.5
  --max_images 10
  --seed 1

# Режим Admin (вся область):
python -m  scripts.dataset_processing.OSM_RU_dataset.build_ru_dataset
  --city "Ivanovo, Russia"
  --pbf_path "C:/Users/User/Desktop/road-segmentation/other_datasets/central-fed-district-261205.osm.pbf"
  --output_root "C:\Users\User\Desktop\road-segmentation\other_datasets\my"
  --area_mode admin
  --admin_level 4
  --tile_size 400
  --mpp 0.5
  --max_images 200
  --seed 1

"""

import argparse
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from PIL import Image
from pyrosm import OSM
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from shapely.geometry import MultiPolygon, Point, Polygon, box, shape

# Настройки внешних библиотек
try:
    import contextily as ctx
except ImportError:
    ctx = None

try:
    import osmnx as ox
    ox.settings.use_cache = True
    ox.settings.requests_timeout = 45
    ox.settings.log_console = False
except ImportError:
    pass

# ============================================================
# КОНФИГУРАЦИЯ ПО УМОЛЧАНИЮ
# ============================================================

DEFAULT_RADIUS_KM = {
    "Moscow, Russia":           25,
    "Saint Petersburg, Russia": 18,
    "Voronezh, Russia":         14,
    "Lipetsk, Russia":          10,
}
DEFAULT_FALLBACK_RADIUS_KM = 10.0

DEFAULT_TILE_SIZE = 400
DEFAULT_MPP = 0.5
DEFAULT_MAX_IMAGES = 100
DEFAULT_SEED = 1

EXCLUDE_HIGHWAY = {
    "footway", "cycleway", "steps", "pedestrian",
    "path", "track", "bridleway", "corridor",
}

LANE_WIDTH_M = 3.75
ROAD_WIDTH_SCALE = 1.2
WIDTH_FLOOR_PX = 6
WIDTH_CEIL_PX = 50

_TYPE_WIDTH_RU = {
    "motorway": 20.0, "motorway_link": 8.0,
    "trunk": 14.0, "trunk_link": 7.0,
    "primary": 11.0, "primary_link": 6.0,
    "secondary": 10.0, "secondary_link": 6.0,
    "tertiary": 8.0, "tertiary_link": 5.0,
    "unclassified": 7.0, "residential": 7.0,
    "living_street": 5.0, "service": 4.0,
}


# ============================================================
# ГЕОКОДИНГ И ЗАГРУЗКА ОБЛАСТИ
# ============================================================

def get_city_geometry(
    city_name: str,
    radius_km: float,
    mode: str = "circle",
    admin_level: int = 4
) -> gpd.GeoDataFrame:
    """
    Получает геометрию области для одного города.

    Args:
        city_name: Название города (формат "City, Country").
        radius_km: Радиус для режима circle.
        mode: Режим определения области ('circle', 'polygon' [город], 'admin' [область/район]).
        admin_level: Уровень административного деления для режима 'admin'.
                     4 - Регион (Область, Край, Республика).
                     6 - Местный район (Городской округ, Муниципальный район).

    Returns:
        GeoDataFrame с одной геометрией в EPSG:4326.
    """
    base_url = "https://nominatim.openstreetmap.org/search"
    headers = {"User-Agent": "road-dataset-builder/1.0"}

    # Разбиваем "City, Country" на части
    parts = city_name.split(",")
    city_part = parts[0].strip()
    country_part = parts[1].strip() if len(parts) > 1 else "Russia"

    print(f"  Ищем область '{city_part}' ({mode}, level={admin_level})...")

    params_base = {
        "format": "geojson",
        "limit": 1,
        "addressdetails": 1,
        "polygon_geojson": 1, # Запрашиваем полигон
    }

    if mode == "admin":
        # Стратегия поиска административной границы
        params_admin = {
            **params_base,
            "q": f"{city_part}, {country_part}",
            "featuretype": "administrative",
        }

        r = requests.get(base_url, params=params_admin, headers=headers, timeout=30)
        data = r.json()

        if not data.get("features"):
            raise ValueError(f"Nominatim не нашел административную границу для '{city_name}'.")

        feat = data["features"][0]
        geom_json = feat["geometry"]

        try:
            geom = shape(geom_json)
        except Exception as e:
            raise ValueError(f"Не удалось распарсить геометрию области: {e}")

        if geom.geom_type not in ("Polygon", "MultiPolygon"):
             raise ValueError(f"Ожидался полигон области, получен тип {geom.geom_type}.")

        gdf = gpd.GeoDataFrame(geometry=[geom], crs="EPSG:4326")

        # Оценка площади для логов
        area_sq_deg = gdf.area.iloc[0]
        lat_center = geom.centroid.y
        approx_area_km2 = area_sq_deg * 111 * 111 * abs(math.cos(math.radians(lat_center)))

        print(f"  Найдена административная граница: площадь ~{approx_area_km2:.0f} кв.км")
        return gdf

    elif mode == "polygon":
        # Логика поиска полигона самого города
        params_poly = {
            **params_base,
            "q": f"{city_part}, {country_part}",
            "featuretype": "city",
        }
        r = requests.get(base_url, params=params_poly, headers=headers, timeout=30)
        data = r.json()
        if not data.get("features"):
            # Fallback без featuretype
            del params_poly["featuretype"]
            r = requests.get(base_url, params=params_poly, headers=headers, timeout=30)
            data = r.json()

        if not data.get("features"):
            raise ValueError(f"Nominatim не вернул полигон города для '{city_name}'.")

        feat = data["features"][0]
        geom = shape(feat["geometry"])

        if geom.geom_type not in ("Polygon", "MultiPolygon"):
             print(f"  Предупреждение: Nominatim вернул тип {geom.geom_type}, переключаюсь на circle.")
             mode = "circle"
        else:
            gdf = gpd.GeoDataFrame(geometry=[geom], crs="EPSG:4326")
            print(f"  Найден полигон города.")
            return gdf

    # Fallback to Circle (или если mode == 'circle')
    strategies = [
        {"city": city_part, "country": country_part, "format": "jsonv2", "limit": 5},
        {"q": f"{city_part}, {country_part}", "countrycodes": "ru", "format": "jsonv2", "limit": 10},
        {"q": city_name, "format": "jsonv2", "limit": 20},
    ]

    lat, lon = None, None
    for strategy_params in strategies:
        try:
            r = requests.get(base_url, params=strategy_params, headers=headers, timeout=30)
            if r.status_code != 200:
                continue
            results = r.json()
        except Exception:
            continue

        if not results:
            continue

        for x in results:
            cls = (x.get("class") or "").lower()
            typ = (x.get("type") or "").lower()
            add_type = (x.get("addresstype") or "").lower()

            valid_types = ("city", "town", "village", "hamlet", "suburb")
            is_valid_place = (cls == "place" and typ in valid_types) or (add_type in valid_types)

            if is_valid_place:
                lat = float(x["lat"])
                lon = float(x["lon"])
                display_name = x.get("display_name", city_part)[:100]
                print(f"  Найден центр для круга: {display_name} ({lat:.4f}, {lon:.4f})")
                break

        if lat is not None:
            break

    if lat is None:
        raise ValueError(f"Не удалось найти координаты центра для '{city_name}'.")

    deg_radius = radius_km / 111.0
    geom_circle = Point(lon, lat).buffer(deg_radius)
    gdf = gpd.GeoDataFrame(geometry=[geom_circle], crs="EPSG:4326")
    print(f"  Создан круг R={radius_km} км (~{deg_radius:.4f}°)")
    return gdf


def load_osm_from_pbf(pbf_path: str, polygon_bounds: Tuple[float, float, float, float]) -> OSM:
    """Загружает OSM-объект из локального PBF-файла."""
    return OSM(pbf_path, bounding_box=polygon_bounds)


def download_highways(osm: OSM, city_name: str) -> gpd.GeoDataFrame:
    """Извлекает дороги из OSM-объекта и фильтрует по типу."""
    roads = osm.get_data_by_custom_criteria(
        custom_filter={"highway": True},
        filter_type="keep",
        keep_nodes=False,
        keep_ways=True,
        keep_relations=False,
    )

    if roads is None or roads.empty:
        print(f"[{city_name}] Дороги не найдены в PBF.")
        return gpd.GeoDataFrame(columns=["geometry"], crs="EPSG:4326")

    roads = roads[roads.geometry.type.isin(["LineString", "MultiLineString"])].copy()

    def is_road(hw):
        if isinstance(hw, list):
            hw = hw[0] if hw else ""
        return str(hw).lower() not in EXCLUDE_HIGHWAY

    roads = roads[roads["highway"].apply(is_road)].to_crs(epsg=3857)
    print(f"[{city_name}] Извлечено дорожных линий: {len(roads)}")
    return roads


# ============================================================
# ОЦЕНКА ШИРИНЫ ДОРОГ
# ============================================================

def _to_positive_float(x) -> Optional[float]:
    """Приводит значение к float > 0 или возвращает None."""
    if x is None:
        return None
    try:
        if pd.isna(x):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(x, (list, tuple)):
        if not x:
            return None
        x = x[0]
    try:
        v = float(str(x).replace("m", "").replace(",", ".").strip())
    except (ValueError, TypeError):
        return None
    return v if math.isfinite(v) and v > 0 else None


def get_direct_width(row) -> Optional[float]:
    """Приоритет 1: прямые теги ширины."""
    for tag in ("width", "est_width", "width:carriageway"):
        v = _to_positive_float(row.get(tag))
        if v is not None:
            return v

    lanes_val = row.get("width:lanes")
    if lanes_val is not None:
        s = str(lanes_val).replace(",", ".")
        parts = [p.strip() for p in s.replace(";", "|").split("|") if p.strip()]
        total = sum(float(p) for p in parts if _to_positive_float(p) is not None)
        if total > 0:
            return total
    return None


def get_width_from_lanes(row) -> Optional[float]:
    """Приоритет 2: расчёт по полосам."""
    fwd = _to_positive_float(row.get("lanes:forward"))
    bwd = _to_positive_float(row.get("lanes:backward"))
    if fwd is not None or bwd is not None:
        total = (fwd or 0) + (bwd or 0)
        if total > 0:
            return total * LANE_WIDTH_M

    lanes = _to_positive_float(row.get("lanes"))
    if lanes is not None:
        return lanes * LANE_WIDTH_M
    return None


def get_width_from_stats(row) -> Optional[float]:
    """Приоритет 3: osm_guesstimator (если установлен)."""
    try:
        import osm_guesstimator
    except ImportError:
        return None

    hw = row.get("highway")
    if isinstance(hw, list):
        hw = hw[0] if hw else ""
    hw = str(hw).strip()
    if not hw:
        return None

    tags = {"highway": hw}
    for key in ("lanes", "width"):
        val = row.get(key)
        if pd.notna(val):
            tags[key] = str(val).strip()

    try:
        w = osm_guesstimator.estimatewaywidth({"type": "way", "tags": tags})
        if w is not None and math.isfinite(w) and w > 0:
            return float(w)
    except Exception:
        pass
    return None


def get_width_from_type(row) -> float:
    """Приоритет 4: эвристика по типу дороги."""
    hw = row.get("highway")
    if isinstance(hw, list):
        hw = hw[0] if hw else ""
    hw = str(hw).lower()

    if hw in _TYPE_WIDTH_RU:
        return _TYPE_WIDTH_RU[hw]
    for key, val in _TYPE_WIDTH_RU.items():
        if key in hw:
            return val
    return 4.0


def estimate_road_width_m(row) -> float:
    """Оценивает ширину дороги в метрах по приоритетной цепочке."""
    for func in [get_direct_width, get_width_from_lanes, get_width_from_stats]:
        w = func(row)
        if w is not None:
            return w * ROAD_WIDTH_SCALE
    return get_width_from_type(row) * ROAD_WIDTH_SCALE


# ============================================================
# РАСТЕРИЗАЦИЯ И СНИМКИ
# ============================================================

def roads_to_gt_mask(
        roads: gpd.GeoDataFrame,
        bounds: Tuple[float, float, float, float],
        out_shape: Tuple[int, int],
        transform,
) -> np.ndarray:
    """Растеризует дороги в бинарную маску с учётом оценённой ширины."""
    height, width = out_shape
    minx, miny, maxx, maxy = bounds
    bbox_geom = box(minx, miny, maxx, maxy)

    clipped = roads[roads.intersects(bbox_geom)]
    if clipped.empty:
        return np.zeros((height, width), dtype=np.uint8)

    shapes = []
    for _, row in clipped.iterrows():
        try:
            width_m = estimate_road_width_m(row)
        except Exception:
            width_m = 7.0

        if not math.isfinite(width_m) or width_m <= 0:
            width_m = 7.0

        width_px = width_m / DEFAULT_MPP
        width_px = max(WIDTH_FLOOR_PX, min(WIDTH_CEIL_PX, width_px))
        width_m = width_px * DEFAULT_MPP

        try:
            buffered = row.geometry.buffer(width_m / 2.0)
        except Exception:
            continue
        if not buffered.is_empty:
            from shapely.geometry import mapping
            shapes.append((mapping(buffered), 1))

    if not shapes:
        return np.zeros((height, width), dtype=np.uint8)

    return rasterize(shapes, out_shape=(height, width), transform=transform, fill=0, default_value=1, dtype=np.uint8)


def get_satellite_image(bounds: Tuple[float, float, float, float], size: int) -> Optional[np.ndarray]:
    """Загружает спутниковый снимок Esri и ресемплирует на точную сетку."""
    if ctx is None:
        print("  contextily не установлен, пропуск загрузки снимка.")
        return None

    minx, miny, maxx, maxy = bounds
    from pyproj import Transformer
    t = Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True)
    cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
    _, lat = t.transform(cx, cy)

    target_mpp = (maxx - minx) / size
    zoom = int(math.ceil(math.log2(156543.03 * math.cos(math.radians(lat)) / target_mpp)))
    zoom = max(1, min(zoom, 20))

    try:
        img, img_extent = ctx.bounds2img(minx, miny, maxx, maxy, zoom=zoom, source=ctx.providers.Esri.WorldImagery,
                                         ll=False)
    except Exception as e:
        print(f"  Ошибка загрузки снимка: {e}")
        return None

    if img is None or img.size == 0 or img.shape[0] < 8 or img.std() < 3:
        return None

    src_minx, src_maxx, src_miny, src_maxy = img_extent
    src_h, src_w = img.shape[:2]
    src_transform = from_origin(src_minx, src_maxy, (src_maxx - src_minx) / src_w, (src_maxy - src_miny) / src_h)
    dst_transform = from_origin(minx, maxy, (maxx - minx) / size, (maxy - miny) / size)

    if img.ndim == 3:
        dst = np.zeros((size, size, img.shape[2]), dtype=img.dtype)
        for b in range(img.shape[2]):
            reproject(source=img[:, :, b], destination=dst[:, :, b], src_transform=src_transform, src_crs="EPSG:3857",
                      dst_transform=dst_transform, dst_crs="EPSG:3857", resampling=Resampling.bilinear)
    else:
        dst = np.zeros((size, size), dtype=img.dtype)
        reproject(source=img, destination=dst, src_transform=src_transform, src_crs="EPSG:3857",
                  dst_transform=dst_transform, dst_crs="EPSG:3857", resampling=Resampling.bilinear)

    return dst


def save_pair(image: np.ndarray, gt_mask: np.ndarray, city_dir: Path, idx: int) -> None:
    """Сохраняет пару изображение-GT маска в фиксированную структуру папок."""
    img_dir = city_dir / "images"
    gt_dir = city_dir / "groundtruth"

    img_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    Image.fromarray(image).save(img_dir / f"{idx:06d}.png")
    Image.fromarray(gt_mask * 255).save(gt_dir / f"{idx:06d}.png")


# ============================================================
# ОСНОВНОЙ ЦИКЛ
# ============================================================

def build_city_dataset(
        city_name: str,
        pbf_path: str,
        output_root: Path,
        radius_km: float,
        tile_size: int,
        mpp: float,
        max_images: Optional[int],
        seed: Optional[int],
        area_mode: str = "circle",
        admin_level: int = 4,
) -> None:
    """Строит датасет для одного города/региона."""
    global METERS_PER_PIXEL
    METERS_PER_PIXEL = mpp

    if area_mode == "admin":
        region_name = city_name.split(",")[0].strip().replace(" ", "_").lower()
        city_slug = f"{region_name}_ADMIN_REGION_L{admin_level}"
    elif area_mode == "polygon":
        city_slug = f"{city_name.split(',')[0].strip().replace(' ', '_').lower()}_CITY_POLYGON"
    else:
        city_slug = f"{city_name.split(',')[0].strip().replace(' ', '_').lower()}_CIRCLE_R{int(radius_km)}KM"

    city_dir = output_root / city_slug
    print(f"\n=== {city_name} -> {city_dir} ===")

    # 1. Получаем геометрию области в градусах (EPSG:4326)
    poly_gdf_4326 = get_city_geometry(city_name, radius_km, mode=area_mode, admin_level=admin_level)

    # 2. Загружаем дороги из PBF, используя BBOX в градусах
    minx_deg, miny_deg, maxx_deg, maxy_deg = poly_gdf_4326.total_bounds

    if not Path(pbf_path).exists():
        print(f"  Пропуск {city_name}: не найден PBF-файл {pbf_path}")
        return

    osm = load_osm_from_pbf(pbf_path, (minx_deg, miny_deg, maxx_deg, maxy_deg))
    roads = download_highways(osm, city_name)  # Возвращает EPSG:3857
    if roads.empty:
        return

    # 3. Перепроецируем полигон области в МЕТРЫ (EPSG:3857) для клиппинга и сетки
    poly_gdf_3857 = poly_gdf_4326.to_crs(epsg=3857)
    polygon_geom_3857 = poly_gdf_3857.geometry.iloc[0]

    # 4. Клипуем дороги по реальной форме области (в метрах)
    try:
        roads_clipped = gpd.clip(roads, polygon_geom_3857)
    except Exception as e:
        print(f"  Ошибка клиппинга дорог: {e}. Попробуем использовать bounding box.")
        bbox_poly = box(minx_deg, miny_deg, maxx_deg, maxy_deg)  # Fallback bbox в гр.
        # Но для клиппинга в 3857 нужно преобразовать bbox в 3857 или просто использовать bounds roads
        # Лучше всего: если clip упал, берем все дороги, которые пересекают bbox в 3857
        minx_m, miny_m, maxx_m, maxy_m = polygon_geom_3857.bounds
        bbox_geom_m = box(minx_m, miny_m, maxx_m, maxy_m)
        roads_clipped = roads[roads.intersects(bbox_geom_m)]

    print(f"  Дорог после клипа по области: {len(roads_clipped)}")

    if roads_clipped.empty:
        print("  Нет дорог внутри области.")
        return

    # 5. Генерируем сетку тайлов по Bounding Box области В МЕТРАХ
    minx, miny, maxx, maxy = polygon_geom_3857.bounds
    tile_size_m = tile_size * mpp
    n_cols = math.ceil((maxx - minx) / tile_size_m)
    n_rows = math.ceil((maxy - miny) / tile_size_m)
    print(f"  Сетка: {n_rows}x{n_cols} кандидатов")

    candidates = []
    for row_i in range(n_rows):
        for col_i in range(n_cols):
            tx0 = minx + col_i * tile_size_m
            ty0 = miny + row_i * tile_size_m
            bbox_geom = box(tx0, ty0, tx0 + tile_size_m, ty0 + tile_size_m)
            # Проверяем пересечение с дорогой
            if roads_clipped.intersects(bbox_geom).any():
                candidates.append((tx0, ty0))

    print(f"  Тайлов с дорогами: {len(candidates)}")

    rng = random.Random(seed)
    rng.shuffle(candidates)
    limit = max_images or len(candidates)
    saved = 0

    for tx0, ty0 in candidates:
        if saved >= limit:
            break
        tx1, ty1 = tx0 + tile_size_m, ty0 + tile_size_m
        transform = from_origin(tx0, ty1, mpp, mpp)

        gt_mask = roads_to_gt_mask(roads_clipped, (tx0, ty0, tx1, ty1), (tile_size, tile_size), transform)
        if gt_mask.sum() == 0:
            continue

        img = get_satellite_image((tx0, ty0, tx1, ty1), tile_size)
        if img is None:
            continue

        save_pair(img, gt_mask, city_dir, saved)
        saved += 1
        if saved % 50 == 0:
            print(f"    сохранено {saved}/{limit}", flush=True)

    print(f"  Итого сохранено пар: {saved}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Построение российского OSM-датасета для одного города")
    parser.add_argument("--city", type=str, required=True, help="Название города (например, 'Lipetsk, Russia')")
    parser.add_argument("--pbf_path", type=Path, required=True, help="Путь к локальному PBF файлу")
    parser.add_argument("--output_root", type=Path, required=True, help="Корневая папка вывода")

    # Аргументы для области
    parser.add_argument("--area_mode", type=str, default="circle", choices=["circle", "polygon", "admin"],
                        help="Режим определения области: circle (круг), polygon (граница города), admin (административная граница)")
    parser.add_argument("--admin_level", type=int, default=4, choices=[4, 6],
                        help="Уровень административного деления для режима admin: 4 (Область), 6 (Район)")

    parser.add_argument("--radius_km", type=float, default=None, help="Радиус зоны вокруг центра города (км) [только для circle]. Если не указан, берется из DEFAULT_RADIUS_KM или 10.0")
    parser.add_argument("--tile_size", type=int, default=DEFAULT_TILE_SIZE, help="Размер тайла в пикселях")
    parser.add_argument("--mpp", type=float, default=DEFAULT_MPP, help="Метров на пиксель")
    parser.add_argument("--max_images", type=int, default=DEFAULT_MAX_IMAGES, help="Лимит изображений")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Seed для воспроизводимости")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # Определение радиуса
    radius = args.radius_km
    if radius is None:
        radius = DEFAULT_RADIUS_KM.get(args.city, DEFAULT_FALLBACK_RADIUS_KM)
        print(f"  Радиус не указан явно. Используется {radius} км для {args.city}")

    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)

    if args.seed is not None:
        random.seed(args.seed)

    try:
        build_city_dataset(
            city_name=args.city,
            pbf_path=str(args.pbf_path),
            output_root=output_root,
            radius_km=radius,
            tile_size=args.tile_size,
            mpp=args.mpp,
            max_images=args.max_images,
            seed=args.seed,
            area_mode=args.area_mode,
            admin_level=args.admin_level,
        )
    except Exception as e:
        print(f"Ошибка при обработке {args.city}: {e}")