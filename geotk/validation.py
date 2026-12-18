"""
validation.py
-------------
Accuracy checks for binary maps (e.g. tree cover, crop masks).

gt_buffer_hits
    Field ground-truth points carry GPS error (~5-10 m) and maps carry
    co-registration error. Instead of reading the single pixel under each
    point, buffer the point by `buffer_m` metres and count a hit if the
    buffer touches ANY class-1 pixel. Buffers are always built in
    metres (local UTM when the raster is geographic).

area_iou / iou_year_pairs
    Agreement between two binary rasters on the same grid: intersection
    over union plus area change in hectares. `iou_year_pairs` scans a folder
    of yearly maps and compares consecutive years per region, a quick
    stability check for a multi-year product (a sudden IoU drop between two
    years usually means a processing problem, not real change).
"""
import os
import re
from collections import defaultdict
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.mask import mask

from .crs_utils import metric_crs_for, pixel_area_m2


# ---------------------------------------------------------------------------
# Ground-truth points vs binary raster
# ---------------------------------------------------------------------------
def buffer_points_m(points: gpd.GeoDataFrame, target_crs, buffer_m: float) -> gpd.GeoDataFrame:
    """Buffer points by `buffer_m` metres and return polygons in `target_crs`."""
    if target_crs is not None and target_crs.is_projected:
        return points.to_crs(target_crs).assign(geometry=lambda g: g.buffer(buffer_m))
    utm = metric_crs_for(points)
    buffered = points.to_crs(utm)
    buffered = buffered.set_geometry(buffered.buffer(buffer_m))
    return buffered.to_crs(target_crs) if target_crs is not None else buffered


def gt_buffer_hits(points: gpd.GeoDataFrame, raster_path, buffer_m: float = 10.0, target_value: int = 1):
    """Return a copy of `points` with a boolean `hit` column, and the hit rate.

    Non-point geometries are reduced to their centroids."""
    pts = points[~points.geometry.is_empty].copy()
    if not (pts.geom_type == "Point").all():
        pts = pts.set_geometry(pts.geometry.centroid)
    hits = []
    with rasterio.open(raster_path) as src:
        buffers = buffer_points_m(pts, src.crs, buffer_m)
        for geom in buffers.geometry:
            try:
                data, _ = mask(src, [geom], crop=True, filled=False, all_touched=True)
            except ValueError:  # buffer outside the raster
                hits.append(False)
                continue
            band = data[0]
            hits.append(bool(np.any(band.filled(0) == target_value)))
    pts["hit"] = hits
    rate = float(np.mean(hits)) if hits else 0.0
    return pts, rate


# ---------------------------------------------------------------------------
# Raster-to-raster agreement
# ---------------------------------------------------------------------------
def area_iou(path_a, path_b):
    """IoU and area change (ha) between two binary rasters on the same grid."""
    with rasterio.open(path_a) as a, rasterio.open(path_b) as b:
        if a.shape != b.shape or a.transform != b.transform:
            raise ValueError(f"Grids differ: {path_a} {a.shape} vs {path_b} {b.shape}. "
                             "Align them first (e.g. `geotk mosaic --reference`).")
        arr_a = a.read(1) > 0
        arr_b = b.read(1) > 0
        px_ha = pixel_area_m2(a) / 10_000
    inter = np.logical_and(arr_a, arr_b).sum()
    union = np.logical_or(arr_a, arr_b).sum()
    area_a, area_b = arr_a.sum() * px_ha, arr_b.sum() * px_ha
    return {
        "iou": float(inter / union) if union else 0.0,
        "area_a_ha": round(float(area_a), 2),
        "area_b_ha": round(float(area_b), 2),
        "diff_ha": round(float(area_b - area_a), 2),
        "pct_diff": round(float((area_b - area_a) / area_a * 100), 2) if area_a else 0.0,
    }


DEFAULT_YEAR_PATTERN = r"(?P<region>[A-Za-z0-9-]+)_(?P<year>\d{4})_[^/]*\.tiff?$"


def iou_year_pairs(folder, pattern: str = DEFAULT_YEAR_PATTERN) -> pd.DataFrame:
    """Scan `folder` for yearly rasters named by `pattern` (named groups
    `region` and `year`) and compute `area_iou` for each consecutive year pair."""
    rx = re.compile(pattern)
    by_region = defaultdict(dict)
    for dirpath, _, files in os.walk(folder):
        for fn in files:
            m = rx.search(fn)
            if m:
                by_region[m.group("region")][int(m.group("year"))] = Path(dirpath) / fn
    rows = []
    for region, years in sorted(by_region.items()):
        for y in sorted(years):
            if y + 1 in years:
                row = {"region": region, "year1": y, "year2": y + 1}
                try:
                    row.update(area_iou(years[y], years[y + 1]))
                except ValueError as e:
                    row["error"] = str(e)
                rows.append(row)
    return pd.DataFrame(rows)
