# geospatial-toolkit (`geotk`)

[![tests](https://github.com/gurulingapppa/geospatial-toolkit/actions/workflows/tests.yml/badge.svg)](https://github.com/gurulingapppa/geospatial-toolkit/actions/workflows/tests.yml)

These are the small raster and vector utilities I kept rewriting across Earth-observation projects: tree-cover mapping, forest-change detection, crop acreage and village-level reporting. Here they are cleaned up into one tested package with a single `geotk` CLI.

Every function works on plain GeoTIFFs and GeoDataFrames. Nothing is tied to a particular cloud bucket or product format.

![Tree cover and fragmentation](docs/images/fragmentation_worldcover.png)

## What's inside

| Module | What it does | Where I used it |
|---|---|---|
| `validation` | **Buffered ground-truth hit rate.** Each GPS point is buffered by *n* m, and it counts as a hit if the buffer touches a class-1 pixel. Tolerant of GPS and co-registration error. **Area IoU** and **area change (ha)** between two maps, plus a folder scan of consecutive years. | Accepting tree-cover maps against field points; year-to-year stability checks on multi-year products |
| `raster_ops` | **Retain classes → binary mask**, NoData-safe. Merges several class maps with a logical OR. | Building tree or crop masks from land-cover / classifier outputs |
| `mosaic` | **Windowed mosaic onto a reference grid.** Each tile is reprojected only into its own window, so memory scales with one tile. Zero pixel shift between tiles, and zeros never overwrite data. | District → state-level mosaics of change-detection rasters |
| `fragmentation` | **MESH_norm / FCD heat-maps** (effective mesh size, Jaeger 2000) per grid cell, streamed row by row and masked to forest. | Forest connectivity layer for a tree-cover product |
| `cloud_fill` | **Cloud-gap fill for time-series stacks**: linear interpolation, edge hold, then Gaussian smoothing in time. Vectorised over all pixels at once. | NDVI time series feeding change detection and crop models |
| `zonal` | **Per-polygon stats and class hectares/fractions**, with area-weighted mean and min-max normalisation helpers. | Village / district aggregation for reports |
| `sampling` | **Stratified random validation points** by map class (seeded). **Metre-accurate buffers** in any CRS. | Accuracy-assessment sample design; field campaign plots |
| `stac` | Search / load from **public STAC catalogs** (Planetary Computer, Earth Search), SCL cloud table, **max-composite layer stacks**. | Pulling Sentinel-2 / land-cover data for an AOI |

## Install

```bash
git clone https://github.com/gurulingapppa/geospatial-toolkit && cd geospatial-toolkit
pip install -e .            # core
pip install -e ".[stac]"    # + STAC search/loading (pystac-client, odc-stac, ...)
```

## CLI

```bash
geotk binarize   --in landcover.tif --keep 10 --out tree.tif            # class 10 -> 1
geotk binarize   --in season_*.tif --keep 1,2 --out any_crop.tif        # several maps, OR-merged
geotk mosaic     --in districts/*.tif --reference state_grid.tif --out state.tif
geotk iou        --a tree_2020.tif --b tree_2021.tif
geotk iou-years  --folder yearly_maps/ --out stability.csv              # REGION_YYYY_*.tif
geotk gt-hits    --points field_points.gpkg --raster tree.tif --buffer 10
geotk fragment   --raster tree.tif --grid 100 --out-fcd fcd.tif --out-mesh mesh.tif
geotk cloud-fill --in ndvi_stack.tif --out ndvi_filled.tif --mask 0 --sigma 1
geotk zonal      --polygons villages.gpkg --raster crop_map.tif --categorical --id-col village --out acreage.csv
geotk sample     --raster landcover.tif --n 50 --out validation_points.gpkg
geotk stac-search --bbox 75.70 12.90 75.80 13.00 --start 2024-01-01 --end 2024-03-31 --max-cloud 10
```

## Demo on public data

`examples/demo_worldcover.py` pulls **ESA WorldCover 2020 and 2021** (10 m) for an ~11 × 11 km area in the Western Ghats from Microsoft Planetary Computer. No account is needed. It then:

1. extracts the tree class as a binary mask (`raster_ops`);
2. computes the 250 m forest-connectivity heat-map shown above (`fragmentation`). Large blocks score near 1, and patches cut by valleys, roads and clearings drop toward 0;
3. compares 2020 and 2021 (`validation.area_iou`);
4. draws a stratified validation sample of 30 points per land-cover class (`sampling`).

![2020 vs 2021 agreement](docs/images/iou_worldcover_2020_2021.png)

```
IoU 2020 vs 2021: 0.936   area 9,368 ha -> 9,384 ha (+0.2 %)
sample per class: {10: 30, 30: 30, 40: 30, 50: 30, 60: 30, 80: 30}
```

The two WorldCover years come from different algorithm versions (v100 and v200). A 0.94 IoU with almost no net area change means the disagreement is mostly edge pixels: the red and blue slivers along patch boundaries. That is the pattern you want to see before trusting a year-on-year change map. A real processing problem shows up as a much lower IoU or as large solid blocks of one colour.

```bash
pip install -e ".[stac]" matplotlib
python examples/demo_worldcover.py      # writes outputs/*.tif and docs/images/*.png
```

## How the fragmentation score works

Each grid cell is treated as its own landscape. Forest patches are labelled with 4- or 8-connectivity, and the score is

```
MESH_norm = Σ a_i² / A_cell²        FCD = √MESH_norm
```

A cell that is one solid block scores 1. The same forest area split into *n* equal pieces scores 1/*n* (MESH) or 1/√*n* (FCD). So, unlike forest %, the score falls when forest is broken up, even when the amount of forest is unchanged. The output is masked to forest pixels so it can be overlaid directly on the tree-cover map.

## Tests

```bash
pip install pytest && pytest -q        # 30 tests on synthetic rasters, < 1 s
```

CI runs on Python 3.11 with **pandas 3**. That covers a real bug I hit: pandas 3 hands back read-only arrays from `to_numpy()`, which broke in-place gap filling. A regression test now guards it.

## Related repositories

- [sentinel2-tree-cover-mapping](https://github.com/gurulingapppa/sentinel2-tree-cover-mapping): the tree-cover pipeline these validation tools were built for
- [forest-loss-attribution](https://github.com/gurulingapppa/forest-loss-attribution): forest-loss detection that uses the same cloud gap-fill

## License

MIT
