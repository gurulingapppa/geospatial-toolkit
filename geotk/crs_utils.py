"""
crs_utils.py
------------
Small CRS / pixel-geometry helpers shared by the other modules.
"""
import math

import geopandas as gpd
from pyproj import CRS

M_PER_DEG_LAT = 111_132.92
M_PER_DEG_LON_EQUATOR = 111_412.84


def metric_crs_for(gdf: gpd.GeoDataFrame) -> CRS:
    """Local UTM zone for the data's extent (falls back to WGS84 if no CRS)."""
    g = gdf if gdf.crs is not None else gdf.set_crs(4326)
    g_ll = g.to_crs(4326)
    return CRS.from_user_input(g_ll.estimate_utm_crs())


def pixel_size_m(src):
    """(x, y) pixel size in metres for an open rasterio dataset.

    Projected CRS: taken directly. Geographic CRS: degrees converted at the
    raster's mid-latitude (accurate to well under 1 % at 10-30 m pixels)."""
    rx, ry = map(abs, src.res)
    if src.crs is not None and src.crs.is_projected:
        return rx, ry
    mid_lat = (src.bounds.top + src.bounds.bottom) / 2
    return rx * M_PER_DEG_LON_EQUATOR * math.cos(math.radians(mid_lat)), ry * M_PER_DEG_LAT


def pixel_area_m2(src) -> float:
    px, py = pixel_size_m(src)
    return px * py
