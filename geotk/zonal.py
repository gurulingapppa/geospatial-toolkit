"""
zonal.py
--------
Raster -> polygon aggregation (village, district, pincode, farm).

zonal_table
    Per-polygon statistics of a continuous raster (mean, min, max, ...),
    and/or class fractions + hectares of a categorical raster: the core
    of crop-acreage and village-level reporting.

weighted_average / min_max_normalise
    The two small helpers every aggregation report ends up needing:
    area-weighted means (e.g. village score weighted by cropped area) and
    rescaling scores to a common range (e.g. 0-100) before combining them.
"""
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterstats import zonal_stats

from .crs_utils import pixel_area_m2


def zonal_table(polygons: gpd.GeoDataFrame, raster_path, stats=("mean", "min", "max", "count"),
                categorical=False, id_col=None, nodata=None, all_touched=False):
    """Return a DataFrame with one row per polygon.

    categorical=False -> the requested `stats` columns.
    categorical=True  -> for each class value: `<v>_px`, `<v>_ha`, `<v>_frac`."""
    with rasterio.open(raster_path) as src:
        polys = polygons.to_crs(src.crs)
        arr = src.read(1)
        nodata = src.nodata if nodata is None else nodata
        px_ha = pixel_area_m2(src) / 10_000
        res = zonal_stats(polys, arr, affine=src.transform, nodata=nodata,
                          stats=None if categorical else list(stats),
                          categorical=categorical, all_touched=all_touched)
    df = pd.DataFrame(res).fillna(0 if categorical else np.nan)
    if categorical:
        df = df.reindex(sorted(df.columns), axis=1)
        total = df.sum(axis=1).replace(0, np.nan)
        out = {}
        for v in df.columns:
            out[f"{v}_px"] = df[v].astype(int)
            out[f"{v}_ha"] = (df[v] * px_ha).round(3)
            out[f"{v}_frac"] = (df[v] / total).round(4)
        df = pd.DataFrame(out)
    if id_col:
        df.insert(0, id_col, polygons[id_col].to_numpy())
    return df


def weighted_average(values, weights):
    values, weights = np.asarray(values, float), np.asarray(weights, float)
    ok = np.isfinite(values) & np.isfinite(weights)
    if not ok.any() or weights[ok].sum() == 0:
        return np.nan
    return float((values[ok] * weights[ok]).sum() / weights[ok].sum())


def min_max_normalise(values, new_min=0.0, new_max=1.0, old_min=None, old_max=None):
    """Linearly rescale to [new_min, new_max]. Constant input maps to new_min."""
    v = np.asarray(values, float)
    lo = np.nanmin(v) if old_min is None else old_min
    hi = np.nanmax(v) if old_max is None else old_max
    if hi == lo:
        return np.full(v.shape, new_min)
    return (v - lo) / (hi - lo) * (new_max - new_min) + new_min
