"""
geotk command-line interface.

    geotk binarize    --in a.tif [b.tif ...] --keep 10,20 --out mask.tif
    geotk mosaic      --in tiles/*.tif --out state.tif [--reference ref.tif]
    geotk iou         --a 2021.tif --b 2022.tif
    geotk iou-years   --folder maps/ [--pattern REGEX] --out pairs.csv
    geotk gt-hits     --points gt.gpkg --raster forest.tif --buffer 10 [--out hits.csv]
    geotk fragment    --raster forest.tif --grid 100 --out-fcd fcd.tif --out-mesh mesh.tif
    geotk cloud-fill  --in stack.tif --out filled.tif [--sigma 1] [--mask 0,50]
    geotk zonal       --polygons villages.gpkg --raster map.tif [--categorical] --out stats.csv
    geotk sample      --raster classes.tif --n 100 --out points.gpkg
    geotk stac-search --bbox W S E N --start 2024-01-01 --end 2024-03-31 [--max-cloud 20]
"""
import argparse
import glob
import json
import sys


def _ints(s):
    return [int(x) for x in s.split(",") if x.strip()]


def _expand(paths):
    out = []
    for p in paths:
        out.extend(sorted(glob.glob(p)) or [p])
    return out


def cmd_binarize(a):
    from .raster_ops import retain_binarize_file, retain_merge_binarize

    files = _expand(a.inputs)
    if len(files) == 1:
        retain_binarize_file(files[0], set(_ints(a.keep)), a.out)
    else:
        retain_merge_binarize(files, set(_ints(a.keep)), a.out)
    print(f"wrote {a.out}")


def cmd_mosaic(a):
    from .mosaic import mosaic_to_reference

    mosaic_to_reference(_expand(a.inputs), a.out, reference=a.reference, nodata=a.nodata)
    print(f"wrote {a.out}")


def cmd_iou(a):
    from .validation import area_iou

    print(json.dumps(area_iou(a.a, a.b), indent=2))


def cmd_iou_years(a):
    from .validation import DEFAULT_YEAR_PATTERN, iou_year_pairs

    df = iou_year_pairs(a.folder, a.pattern or DEFAULT_YEAR_PATTERN)
    if a.out:
        df.to_csv(a.out, index=False)
    print(df.to_string(index=False) if len(df) else "no consecutive-year pairs found")


def cmd_gt_hits(a):
    import geopandas as gpd

    from .validation import gt_buffer_hits

    pts = gpd.read_file(a.points, layer=a.layer) if a.layer else gpd.read_file(a.points)
    res, rate = gt_buffer_hits(pts, a.raster, a.buffer, a.value)
    print(f"points: {len(res)} | hits: {int(res['hit'].sum())} | hit rate: {rate:.3f}")
    if a.out:
        res.drop(columns="geometry").to_csv(a.out)


def cmd_fragment(a):
    from .fragmentation import fragmentation_raster

    fragmentation_raster(a.raster, a.out_fcd, a.out_mesh, a.grid, a.conn)
    print(f"wrote {a.out_fcd}, {a.out_mesh}")


def cmd_cloud_fill(a):
    from .cloud_fill import fill_raster

    rng = tuple(float(x) for x in a.valid_range.split(",")) if a.valid_range else None
    fill_raster(a.inp, a.out, a.sigma, _ints(a.mask) if a.mask else (), rng)
    print(f"wrote {a.out}")


def cmd_zonal(a):
    import geopandas as gpd

    from .zonal import zonal_table

    df = zonal_table(gpd.read_file(a.polygons), a.raster, stats=a.stats.split(","),
                     categorical=a.categorical, id_col=a.id_col)
    df.to_csv(a.out, index=False)
    print(f"wrote {a.out} ({len(df)} rows)")


def cmd_sample(a):
    from .sampling import stratified_points

    pts = stratified_points(a.raster, a.n, _ints(a.classes) if a.classes else None, a.seed)
    pts.to_file(a.out)
    print(f"wrote {a.out}: {pts['class'].value_counts().sort_index().to_dict()}")


def cmd_stac_search(a):
    from .stac import search_items

    items = search_items(a.bbox, a.start, a.end, a.collection, a.max_cloud, a.catalog)
    for it in items:
        print(f"{it.datetime:%Y-%m-%d}  cloud={it.properties.get('eo:cloud_cover', float('nan')):6.2f}  {it.id}")
    print(f"{len(items)} items")


def build_parser():
    p = argparse.ArgumentParser(prog="geotk", description="Raster/vector utilities for EO work.")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("binarize", help="keep class codes -> 0/1 mask (merge if several inputs)")
    s.add_argument("--in", dest="inputs", nargs="+", required=True)
    s.add_argument("--keep", required=True, help="comma-separated class codes")
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_binarize)

    s = sub.add_parser("mosaic", help="windowed mosaic onto a reference grid")
    s.add_argument("--in", dest="inputs", nargs="+", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--reference")
    s.add_argument("--nodata", type=float, default=0)
    s.set_defaults(func=cmd_mosaic)

    s = sub.add_parser("iou", help="IoU + area change between two binary rasters")
    s.add_argument("--a", required=True)
    s.add_argument("--b", required=True)
    s.set_defaults(func=cmd_iou)

    s = sub.add_parser("iou-years", help="IoU for consecutive yearly maps in a folder")
    s.add_argument("--folder", required=True)
    s.add_argument("--pattern")
    s.add_argument("--out")
    s.set_defaults(func=cmd_iou_years)

    s = sub.add_parser("gt-hits", help="buffered ground-truth hit rate on a binary map")
    s.add_argument("--points", required=True)
    s.add_argument("--layer")
    s.add_argument("--raster", required=True)
    s.add_argument("--buffer", type=float, default=10.0)
    s.add_argument("--value", type=int, default=1)
    s.add_argument("--out")
    s.set_defaults(func=cmd_gt_hits)

    s = sub.add_parser("fragment", help="FCD / MESH fragmentation heat-maps")
    s.add_argument("--raster", required=True)
    s.add_argument("--grid", type=float, default=100.0, help="cell size in metres")
    s.add_argument("--conn", type=int, choices=[4, 8], default=4)
    s.add_argument("--out-fcd", required=True)
    s.add_argument("--out-mesh", required=True)
    s.set_defaults(func=cmd_fragment)

    s = sub.add_parser("cloud-fill", help="gap-fill + smooth a time-series stack")
    s.add_argument("--in", dest="inp", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--sigma", type=float, default=1.0)
    s.add_argument("--mask", help="comma-separated sentinel values to treat as gaps")
    s.add_argument("--valid-range", help="lo,hi")
    s.set_defaults(func=cmd_cloud_fill)

    s = sub.add_parser("zonal", help="per-polygon statistics / class areas")
    s.add_argument("--polygons", required=True)
    s.add_argument("--raster", required=True)
    s.add_argument("--stats", default="mean,min,max,count")
    s.add_argument("--categorical", action="store_true")
    s.add_argument("--id-col")
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_zonal)

    s = sub.add_parser("sample", help="stratified random validation points")
    s.add_argument("--raster", required=True)
    s.add_argument("--n", type=int, default=100)
    s.add_argument("--classes")
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_sample)

    s = sub.add_parser("stac-search", help="search a public STAC catalog")
    s.add_argument("--bbox", type=float, nargs=4, required=True, metavar=("W", "S", "E", "N"))
    s.add_argument("--start", required=True)
    s.add_argument("--end", required=True)
    s.add_argument("--collection", default="sentinel-2-l2a")
    s.add_argument("--max-cloud", type=float)
    s.add_argument("--catalog", default="planetary-computer")
    s.set_defaults(func=cmd_stac_search)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
