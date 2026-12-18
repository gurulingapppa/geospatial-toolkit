"""
mosaic.py
---------
Merge many tile/district rasters into one large (e.g. state-level) raster on
a fixed reference grid, with memory proportional to ONE input, not the output.

Each input is reprojected (nearest neighbour, so class codes survive) only
into the window of the output it covers, and written with windowed I/O.
Non-zero pixels from later inputs win; zeros never overwrite earlier data.
Snapping every input to the reference transform means zero pixel shift
between districts, which matters when the state mosaic is later compared
pixel-by-pixel with another year.
"""
import math
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window


def window_for(src, ref_transform, ref_width, ref_height, ref_crs):
    """Pixel window of the reference grid that covers `src`'s footprint
    (clamped to the grid). Returns (col_off, row_off, width, height)."""
    left, bottom, right, top = transform_bounds(src.crs, ref_crs, *src.bounds)
    col0 = max(0, math.floor((left - ref_transform.c) / ref_transform.a))
    row0 = max(0, math.floor((top - ref_transform.f) / ref_transform.e))
    col1 = min(ref_width, math.ceil((right - ref_transform.c) / ref_transform.a))
    row1 = min(ref_height, math.ceil((bottom - ref_transform.f) / ref_transform.e))
    return col0, row0, col1 - col0, row1 - row0


def reference_grid_from_inputs(paths, crs=None, resolution=None):
    """Build a north-up grid covering all inputs (in `crs`, default: first
    input's CRS; resolution default: first input's pixel size)."""
    with rasterio.open(paths[0]) as first:
        crs = crs or first.crs
        res = resolution or abs(first.res[0])
    lefts, bottoms, rights, tops = [], [], [], []
    for p in paths:
        with rasterio.open(p) as src:
            l, b, r, t = transform_bounds(src.crs, crs, *src.bounds)
            lefts.append(l), bottoms.append(b), rights.append(r), tops.append(t)
    left, top = math.floor(min(lefts) / res) * res, math.ceil(max(tops) / res) * res
    width = math.ceil((max(rights) - left) / res)
    height = math.ceil((top - min(bottoms)) / res)
    return Affine(res, 0, left, 0, -res, top), width, height, crs


def mosaic_to_reference(paths, out_path, reference=None, nodata=0, verbose=True):
    """Mosaic `paths` into `out_path` on the grid of `reference` (a raster path),
    or on a grid built from the inputs when no reference is given."""
    paths = [Path(p) for p in paths]
    if not paths:
        raise ValueError("No input rasters given.")
    if reference:
        with rasterio.open(reference) as ref:
            transform, width, height, crs = ref.transform, ref.width, ref.height, ref.crs
    else:
        transform, width, height, crs = reference_grid_from_inputs(paths)
    with rasterio.open(paths[0]) as first:
        dtype = first.dtypes[0]

    profile = {"driver": "GTiff", "dtype": dtype, "count": 1, "crs": crs, "transform": transform,
               "width": width, "height": height, "nodata": nodata, "compress": "lzw",
               "tiled": True, "blockxsize": 512, "blockysize": 512}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_path, "w+", **profile) as dst:
        for i, path in enumerate(paths, 1):
            with rasterio.open(path) as src:
                col, row, w, h = window_for(src, transform, width, height, crs)
                if w <= 0 or h <= 0:
                    if verbose:
                        print(f"[{i}/{len(paths)}] {path.name}: outside the reference grid, skipped")
                    continue
                win_transform = transform * Affine.translation(col, row)
                tile = np.full((h, w), nodata, dtype=dtype)
                reproject(source=rasterio.band(src, 1), destination=tile,
                          src_transform=src.transform, src_crs=src.crs, src_nodata=src.nodata,
                          dst_transform=win_transform, dst_crs=crs, dst_nodata=nodata,
                          resampling=Resampling.nearest)
                window = Window(col, row, w, h)
                existing = dst.read(1, window=window)
                dst.write(np.where(tile != nodata, tile, existing), 1, window=window)
                if verbose:
                    print(f"[{i}/{len(paths)}] {path.name}: window {w}x{h}, "
                          f"{int((tile != nodata).sum()):,} data pixels")
    return out_path
