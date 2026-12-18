"""
sampling.py
-----------
Sample design for map validation and field campaigns.

stratified_points
    Random points drawn per class of a categorical raster (e.g. 250 per
    class), at pixel centres, reproducible with a seed. Stratifying by the
    MAP's classes is the standard design for accuracy assessment (Olofsson
    et al. 2014): rare classes still get enough samples.

buffer_m
    Buffer any geometry by a distance in metres regardless of the input CRS
    (projects to local UTM, buffers, projects back), useful for plot-level
    extraction around GPS points.
"""
import geopandas as gpd
import numpy as np
import rasterio
from shapely.geometry import Point

from .crs_utils import metric_crs_for


def stratified_points(raster_path, n_per_class=100, classes=None, seed=42, nodata=None):
    """GeoDataFrame of points (raster CRS) with columns `class`, `row`, `col`.

    Classes with fewer pixels than `n_per_class` contribute all their pixels."""
    rng = np.random.default_rng(seed)
    with rasterio.open(raster_path) as src:
        arr = src.read(1)
        nodata = src.nodata if nodata is None else nodata
        transform, crs = src.transform, src.crs
    values = np.unique(arr)
    if nodata is not None:
        values = values[values != nodata]
    if classes is not None:
        values = [v for v in values if v in set(classes)]
    rows = []
    for v in values:
        idx = np.argwhere(arr == v)
        take = idx[rng.choice(len(idx), size=min(n_per_class, len(idx)), replace=False)]
        for r, c in take:
            x, y = rasterio.transform.xy(transform, int(r), int(c))
            rows.append({"class": v.item() if hasattr(v, "item") else v,
                         "row": int(r), "col": int(c), "geometry": Point(x, y)})
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=crs)


def buffer_m(gdf: gpd.GeoDataFrame, distance_m: float) -> gpd.GeoDataFrame:
    """Buffer by `distance_m` metres, returned in the input CRS."""
    if gdf.crs is not None and gdf.crs.is_projected:
        return gdf.set_geometry(gdf.buffer(distance_m))
    utm = metric_crs_for(gdf)
    out = gdf.to_crs(utm)
    out = out.set_geometry(out.buffer(distance_m))
    return out.to_crs(gdf.crs or 4326)
