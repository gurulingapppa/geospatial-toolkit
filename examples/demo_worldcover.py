"""
Demo on public data: ESA WorldCover 2020 (v100) and 2021 (v200), 10 m, via
Microsoft Planetary Computer (no account needed).

  1. tree-cover mask  (WorldCover class 10)       -> geotk.raster_ops
  2. fragmentation heat-map (FCD, 100 m cells)    -> geotk.fragmentation
  3. 2020 vs 2021 agreement (IoU, area change)    -> geotk.validation
  4. stratified validation sample                 -> geotk.sampling

    python examples/demo_worldcover.py            # writes outputs/ and docs/images/
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio
import rioxarray  # noqa: F401  (registers .rio)
from matplotlib.colors import ListedColormap

from geotk import stac
from geotk.fragmentation import fragmentation_raster
from geotk.raster_ops import retain_binarize_file
from geotk.sampling import stratified_points
from geotk.validation import area_iou

AOI = [75.70, 12.90, 75.80, 13.00]  # ~11 x 11 km, Western Ghats (Karnataka, India)
OUT, IMG = Path("outputs"), Path("docs/images")
OUT.mkdir(exist_ok=True), IMG.mkdir(parents=True, exist_ok=True)
TREE = 10


def fetch_worldcover(year):
    items = [i for i in stac.search_items(AOI, f"{year}-01-01", f"{year}-12-31", "esa-worldcover")]
    cube = stac.load_cube(items, ["map"], bbox=AOI, resolution=10, crs="EPSG:32643")
    da = cube["map"].isel(time=0).compute()
    path = OUT / f"worldcover_{year}.tif"
    da.rio.write_nodata(0).rio.to_raster(path, compress="lzw")
    return path


def read(p):
    with rasterio.open(p) as src:
        return src.read(1)


def main():
    lc = {y: fetch_worldcover(y) for y in (2020, 2021)}
    tree = {y: retain_binarize_file(lc[y], {TREE}, OUT / f"tree_{y}.tif") for y in lc}
    fcd, mesh = fragmentation_raster(tree[2021], OUT / "fcd_2021.tif", OUT / "mesh_2021.tif", grid_m=250)
    agree = area_iou(tree[2020], tree[2021])
    pts = stratified_points(lc[2021], n_per_class=30, seed=7)
    print("IoU 2020 vs 2021:", agree)
    print("sample per class:", pts["class"].value_counts().sort_index().to_dict())

    t21, f = read(tree[2021]), read(fcd)
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.6), constrained_layout=True)
    ax[0].imshow(t21, cmap=ListedColormap(["#efe9dc", "#2f6b3a"]), interpolation="nearest")
    ax[0].set_title(f"Tree cover, ESA WorldCover 2021 ({t21.mean() * 100:.1f}% of AOI)")
    shown = np.where(t21 > 0, f, np.nan)
    im = ax[1].imshow(shown, cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
    ax[1].set_facecolor("#efe9dc")
    ax[1].set_title("Forest connectivity (FCD = sqrt(MESH_norm)), 250 m cells")
    fig.colorbar(im, ax=ax[1], shrink=0.8, label="0 = fragmented  ·  1 = one unbroken block")
    for a in ax:
        a.set_axis_off()
    fig.savefig(IMG / "fragmentation_worldcover.png", dpi=110)

    t20 = read(tree[2020])
    diff = np.zeros(t20.shape, np.uint8)
    diff[(t20 > 0) & (t21 > 0)] = 1
    diff[(t20 > 0) & (t21 == 0)] = 2
    diff[(t20 == 0) & (t21 > 0)] = 3
    fig, ax = plt.subplots(figsize=(7, 6.4), constrained_layout=True)
    ax.imshow(diff, cmap=ListedColormap(["#efe9dc", "#2f6b3a", "#c8553d", "#3d7fc8"]), interpolation="nearest")
    ax.set_title(f"Tree cover agreement, WorldCover 2020 vs 2021\nIoU = {agree['iou']:.3f} · "
                 f"{agree['area_a_ha']:,.0f} ha → {agree['area_b_ha']:,.0f} ha ({agree['pct_diff']:+.1f}%)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ("#2f6b3a", "#c8553d", "#3d7fc8")]
    ax.legend(handles, ["tree in both", "2020 only", "2021 only"], loc="lower right", framealpha=0.9)
    ax.set_axis_off()
    fig.savefig(IMG / "iou_worldcover_2020_2021.png", dpi=110)


if __name__ == "__main__":
    main()
