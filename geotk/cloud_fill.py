"""
cloud_fill.py
-------------
Cloud-gap filling and smoothing for vegetation-index time series.

Optical time series (NDVI, EVI, ...) have gaps wherever a pixel was cloudy.
The fill used across my production pipelines:

  1. linear interpolation across interior gaps,
  2. constant extrapolation at the start / end of the series,
  3. Gaussian smoothing along time (sigma in time steps).

`fill_series` handles one 1-D series; `fill_cube` does the same for a whole
(T, H, W) raster stack in one vectorised pass, which is orders of magnitude
faster than looping over pixels. Pixels with no valid observation stay NaN.
"""
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d


def mask_values(arr, values=(), valid_range=None):
    """Return a float copy with given sentinel values (e.g. cloud flag 50,
    NoData 0) and anything outside `valid_range` set to NaN."""
    out = np.asarray(arr, dtype=np.float32).copy()
    for v in values:
        out[out == v] = np.nan
    if valid_range is not None:
        lo, hi = valid_range
        out[(out < lo) | (out > hi)] = np.nan
    return out


def fill_series(ts, sigma=1.0):
    """Gap-fill + smooth one 1-D series. All-NaN input returns all-NaN."""
    ts = np.asarray(ts, dtype=float)
    valid = np.isfinite(ts)
    if not valid.any():
        return np.full(ts.shape, np.nan)
    idx = np.arange(len(ts))
    filled = np.interp(idx, idx[valid], ts[valid])  # np.interp extrapolates as constant
    return gaussian_filter1d(filled, sigma=sigma, mode="nearest") if sigma and sigma > 0 else filled


def fill_cube(cube, sigma=1.0):
    """Gap-fill + smooth a (T, H, W) stack along time, vectorised over pixels."""
    cube = np.asarray(cube, dtype=np.float32)
    T = cube.shape[0]
    flat = cube.reshape(T, -1)
    empty = np.isnan(flat).all(axis=0)
    filled = (pd.DataFrame(flat).interpolate(method="linear", axis=0, limit_direction="both")
              .to_numpy(dtype=np.float32, copy=True))
    if sigma and sigma > 0:
        filled = gaussian_filter1d(np.nan_to_num(filled), sigma=sigma, axis=0, mode="nearest")
    filled[:, empty] = np.nan
    return filled.reshape(cube.shape)


def fill_raster(in_path, out_path, sigma=1.0, mask_vals=(), valid_range=None):
    """Gap-fill a multi-band (one band per date) GeoTIFF."""
    import rasterio

    with rasterio.open(in_path) as src:
        cube = mask_values(src.read(), mask_vals, valid_range)
        if src.nodata is not None:
            cube[src.read() == src.nodata] = np.nan
        profile = src.profile.copy()
    profile.update(dtype="float32", nodata=np.nan, compress="deflate")
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(fill_cube(cube, sigma=sigma))
    return out_path
