"""
raster_ops.py
-------------
Class retention and binarisation for categorical rasters (land cover,
crop maps, classifier outputs).

retain_binarize
    Keep only the listed class codes -> 1, everything else (and NoData) -> 0.

retain_merge_binarize
    Do the same for every raster in a folder and merge them with a logical
    OR into one binary GeoTIFF: e.g. "all pixels that were cropland in any
    season" from several seasonal class maps.
"""
from pathlib import Path

import numpy as np
import rasterio
from rasterio.io import MemoryFile
from rasterio.merge import merge as rio_merge

BINARY_PROFILE = dict(dtype="uint8", count=1, nodata=0, compress="lzw")


def retain_binarize(arr, keep, nodata=None):
    """Binary uint8 mask: 1 where `arr` is in `keep`, 0 elsewhere and at NoData."""
    arr = np.asarray(arr)
    valid = np.ones(arr.shape, dtype=bool)
    if nodata is not None:
        valid = ~np.isclose(arr, nodata) if np.issubdtype(arr.dtype, np.floating) else arr != nodata
    if np.issubdtype(arr.dtype, np.floating):
        valid &= np.isfinite(arr)
    out = np.isin(np.where(valid, arr, 0), list(keep)).astype(np.uint8)
    out[~valid] = 0
    return out


def retain_binarize_file(src_path, keep, out_path):
    with rasterio.open(src_path) as src:
        binary = retain_binarize(src.read(1), keep, src.nodata)
        profile = src.profile.copy()
    profile.update(BINARY_PROFILE)
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(binary, 1)
    return out_path


def _binary_in_memory(path, keep):
    with rasterio.open(path) as src:
        binary = retain_binarize(src.read(1), keep, src.nodata)
        profile = src.profile.copy()
    profile.update(BINARY_PROFILE)
    mem = MemoryFile()
    with mem.open(**profile) as tmp:
        tmp.write(binary, 1)
    return mem, mem.open()


def retain_merge_binarize(paths, keep, out_path):
    """Binarise every raster in `paths` and merge them (logical OR) into `out_path`.

    Rasters must share a CRS; extents may differ (the output covers their union)."""
    paths = [Path(p) for p in paths]
    if not paths:
        raise ValueError("No input rasters given.")
    mems, datasets = zip(*(_binary_in_memory(p, keep) for p in paths))
    try:
        mosaic, transform = rio_merge(list(datasets), method="max")  # max of 0/1 == OR
        profile = datasets[0].profile.copy()
        profile.update(BINARY_PROFILE, transform=transform, height=mosaic.shape[1], width=mosaic.shape[2])
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(out_path, "w", **profile) as dst:
            dst.write(mosaic.astype(np.uint8))
    finally:
        for ds in datasets:
            ds.close()
        for m in mems:
            m.close()
    return out_path
