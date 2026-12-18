"""
fragmentation.py
----------------
Forest fragmentation heat-maps from a binary forest raster (1 = forest).

The raster is cut into square cells of `grid_m` metres. Each cell is treated
as its own landscape, forest patches are labelled (4- or 8-connectivity) and
two scores are computed:

    MESH_norm = sum(a_i^2) / A_cell^2      (effective mesh size, normalised; 0..1)
    FCD       = sqrt(MESH_norm)            (forest connectivity density; 0..1)

where a_i is the area of patch i inside the cell and A_cell the cell area.
A cell that is one unbroken forest block scores 1; the same forest area
split into n equal patches scores 1/n (MESH) or 1/sqrt(n) (FCD). So unlike
plain forest %, these drop when forest is chopped up by roads or clearings
(Jaeger 2000, "Landscape division, splitting index, and effective mesh size").

Values are written per cell and masked to forest pixels (0 = non-forest /
NoData), streaming one cell row at a time so memory stays small even for
state-scale rasters.
"""
import math

import numpy as np
import rasterio
from rasterio.windows import Window
from scipy.ndimage import label

from .crs_utils import pixel_size_m

_STRUCT = {4: np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8),
           8: np.ones((3, 3), np.uint8)}


def cell_scores(cell, px_area_m2=1.0, connectivity=4):
    """(mesh_norm, fcd) for one binary cell."""
    if connectivity not in _STRUCT:
        raise ValueError("connectivity must be 4 or 8")
    cell = (np.asarray(cell) > 0).astype(np.uint8)
    if not cell.any():
        return 0.0, 0.0
    labels, n = label(cell, structure=_STRUCT[connectivity])
    counts = np.bincount(labels.ravel())[1:].astype(float) * px_area_m2
    a_cell = cell.size * px_area_m2
    mesh = float((counts ** 2).sum() / (a_cell ** 2))
    return mesh, math.sqrt(mesh)


def fragmentation_arrays(forest, cell_px, px_area_m2=1.0, connectivity=4):
    """In-memory version: returns (mesh_norm, fcd) float32 arrays shaped like
    `forest`, constant per cell, 0 outside forest."""
    forest = (np.asarray(forest) > 0).astype(np.uint8)
    H, W = forest.shape
    mesh_out = np.zeros((H, W), np.float32)
    fcd_out = np.zeros((H, W), np.float32)
    for y0 in range(0, H, cell_px):
        for x0 in range(0, W, cell_px):
            cell = forest[y0:y0 + cell_px, x0:x0 + cell_px]
            mesh, fcd = cell_scores(cell, px_area_m2, connectivity)
            mesh_out[y0:y0 + cell_px, x0:x0 + cell_px] = mesh * cell
            fcd_out[y0:y0 + cell_px, x0:x0 + cell_px] = fcd * cell
    return mesh_out, fcd_out


def fragmentation_raster(forest_path, out_fcd, out_mesh, grid_m=100.0, connectivity=4):
    """Stream a binary forest GeoTIFF into FCD and MESH_norm GeoTIFFs."""
    with rasterio.open(forest_path) as src:
        px_x, px_y = pixel_size_m(src)
        step_x = max(1, int(round(grid_m / px_x)))
        step_y = max(1, int(round(grid_m / px_y)))
        px_area = px_x * px_y
        profile = src.profile.copy()
        profile.update(dtype="float32", count=1, nodata=0.0, compress="deflate")
        with rasterio.open(out_fcd, "w", **profile) as fcd_dst, \
                rasterio.open(out_mesh, "w", **profile) as mesh_dst:
            for y0 in range(0, src.height, step_y):
                h = min(step_y, src.height - y0)
                band = (src.read(1, window=Window(0, y0, src.width, h)) > 0).astype(np.uint8)
                mesh_row = np.zeros(band.shape, np.float32)
                fcd_row = np.zeros(band.shape, np.float32)
                for x0 in range(0, src.width, step_x):
                    cell = band[:, x0:x0 + step_x]
                    mesh, fcd = cell_scores(cell, px_area, connectivity)
                    mesh_row[:, x0:x0 + step_x] = mesh * cell
                    fcd_row[:, x0:x0 + step_x] = fcd * cell
                win = Window(0, y0, src.width, h)
                fcd_dst.write(fcd_row, 1, window=win)
                mesh_dst.write(mesh_row, 1, window=win)
    return out_fcd, out_mesh
