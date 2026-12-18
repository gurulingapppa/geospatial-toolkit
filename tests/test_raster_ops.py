import numpy as np
import rasterio
from rasterio.transform import from_origin

from geotk.raster_ops import retain_binarize, retain_merge_binarize


def test_retain_binarize_with_nodata():
    a = np.array([[10, 20, 30], [255, 10, 40]])
    out = retain_binarize(a, {10, 30}, nodata=255)
    np.testing.assert_array_equal(out, [[1, 0, 1], [0, 1, 0]])
    assert out.dtype == np.uint8


def test_retain_binarize_float_nan():
    a = np.array([1.0, np.nan, 2.0])
    np.testing.assert_array_equal(retain_binarize(a, {1, 2}), [1, 0, 1])


def test_merge_is_logical_or_over_union_extent(tif, tmp_path):
    a = tif("a.tif", np.array([[1, 2], [2, 2]], np.uint8))
    b = tif("b.tif", np.array([[2, 2], [2, 1]], np.uint8), transform=from_origin(500010, 2000000, 10, 10))
    out = retain_merge_binarize([a, b], {1}, tmp_path / "m.tif")
    with rasterio.open(out) as src:
        assert src.shape == (2, 3)
        np.testing.assert_array_equal(src.read(1), [[1, 0, 0], [0, 0, 1]])
