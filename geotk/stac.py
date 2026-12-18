"""
stac.py
-------
Search and load imagery from PUBLIC STAC catalogs (no credentials needed).

  Microsoft Planetary Computer  https://planetarycomputer.microsoft.com/api/stac/v1
  Element 84 Earth Search       https://earth-search.aws.element84.com/v1

search_items
    STAC search by bbox / date / cloud cover, sorted by time.

load_cube
    Items -> lazily loaded xarray cube via odc-stac (bands, resolution, CRS).

cloud_table
    Per-date share of cloudy / valid pixels from a classification band
    (Sentinel-2 SCL), the quick look used to pick usable dates.

max_composite / layer_stack
    Non-interactive version of my old "pick dates, max-composite some groups,
    stack the rest" workflow: `groups=[[0,1,2],[5],[6,7]]` builds one band per
    group (max over the group's dates) and writes a multi-band GeoTIFF.
"""
import numpy as np
import pandas as pd

CATALOGS = {
    "planetary-computer": "https://planetarycomputer.microsoft.com/api/stac/v1",
    "earth-search": "https://earth-search.aws.element84.com/v1",
}

# Sentinel-2 Scene Classification: 3 shadow, 8/9 cloud, 10 cirrus; 0 no data
SCL_CLOUD = (3, 8, 9, 10)
SCL_NODATA = (0,)


def open_catalog(name="planetary-computer"):
    import pystac_client

    url = CATALOGS.get(name, name)
    modifier = None
    if "planetarycomputer" in url:
        import planetary_computer

        modifier = planetary_computer.sign_inplace
    return pystac_client.Client.open(url, modifier=modifier)


def search_items(bbox, start, end, collection="sentinel-2-l2a", max_cloud=None,
                 catalog="planetary-computer", limit=500):
    """List of STAC items intersecting `bbox` (lon/lat) between `start` and `end`."""
    query = {"eo:cloud_cover": {"lt": max_cloud}} if max_cloud is not None else None
    search = open_catalog(catalog).search(collections=[collection], bbox=bbox,
                                          datetime=f"{start}/{end}", query=query, max_items=limit)
    return sorted(search.items(), key=lambda it: it.datetime)


def load_cube(items, bands, bbox=None, resolution=10, crs=None, chunks=None):
    """odc-stac load -> xarray.Dataset (time, y, x), lazily chunked."""
    from odc.stac import load

    return load(items, bands=list(bands), bbox=bbox, resolution=resolution, crs=crs,
                chunks=chunks or {"x": 2048, "y": 2048}, groupby="solar_day")


def cloud_table(class_band, cloud_values=SCL_CLOUD, nodata_values=SCL_NODATA):
    """class_band: xarray.DataArray (time, y, x) of a classification band.
    Returns a DataFrame: date, cloud_pct, valid_pct (of data pixels)."""
    rows = []
    for t in class_band.time.values:
        a = np.asarray(class_band.sel(time=t).values)
        data = ~np.isin(a, nodata_values)
        n = int(data.sum())
        cloud = int((np.isin(a, cloud_values) & data).sum())
        rows.append({"date": pd.Timestamp(t).date(), "data_px": n,
                     "cloud_pct": round(100 * cloud / n, 2) if n else np.nan,
                     "valid_pct": round(100 * (n - cloud) / n, 2) if n else 0.0})
    return pd.DataFrame(rows)


def max_composite(da, groups):
    """da: DataArray (time, y, x). groups: list of lists of time indices.
    Returns DataArray (band, y, x): max over each group's dates (NaN-aware)."""
    import xarray as xr

    layers = []
    for g in groups:
        sel = da.isel(time=list(g))
        layers.append(sel.max(dim="time", skipna=True).expand_dims(band=[len(layers) + 1]))
    return xr.concat(layers, dim="band")


def layer_stack(da, groups, out_path, nodata=0):
    """Write `max_composite(da, groups)` as a multi-band GeoTIFF."""
    import rioxarray  # noqa: F401  (registers .rio)

    stack = max_composite(da, groups)
    stack.rio.write_nodata(nodata).rio.to_raster(out_path, compress="lzw")
    return out_path
