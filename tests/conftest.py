import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

UTM = "EPSG:32643"


def write_tif(path, arr, transform=None, crs=UTM, nodata=None):
    arr = np.asarray(arr)
    if arr.ndim == 2:
        arr = arr[None]
    profile = dict(driver="GTiff", width=arr.shape[2], height=arr.shape[1], count=arr.shape[0],
                   dtype=arr.dtype, crs=crs, transform=transform or from_origin(500000, 2000000, 10, 10),
                   nodata=nodata)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr)
    return path


@pytest.fixture
def tif(tmp_path):
    def _make(name, arr, **kw):
        return write_tif(tmp_path / name, arr, **kw)
    return _make
