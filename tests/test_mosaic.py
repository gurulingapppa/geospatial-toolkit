import numpy as np
import rasterio
from rasterio.transform import from_origin

from geotk.mosaic import mosaic_to_reference


def test_mosaic_onto_reference_grid(tif, tmp_path):
    ref = tif("ref.tif", np.zeros((4, 6), np.uint8))
    left = tif("l.tif", np.full((4, 3), 5, np.uint8))
    right = tif("r.tif", np.full((2, 3), 7, np.uint8), transform=from_origin(500030, 2000000, 10, 10))
    out = mosaic_to_reference([left, right], tmp_path / "m.tif", reference=ref, verbose=False)
    with rasterio.open(out) as src:
        data = src.read(1)
        assert src.transform == from_origin(500000, 2000000, 10, 10)
    assert (data[:, :3] == 5).all() and (data[:2, 3:] == 7).all() and (data[2:, 3:] == 0).all()


def test_zeros_do_not_overwrite(tif, tmp_path):
    a = tif("a.tif", np.full((2, 2), 3, np.uint8))
    b = tif("b.tif", np.array([[0, 9], [0, 0]], np.uint8))
    out = mosaic_to_reference([a, b], tmp_path / "m.tif", verbose=False)
    with rasterio.open(out) as src:
        np.testing.assert_array_equal(src.read(1), [[3, 9], [3, 3]])


def test_grid_built_from_inputs(tif, tmp_path):
    a = tif("a.tif", np.ones((2, 2), np.uint8))
    b = tif("b.tif", np.full((2, 2), 2, np.uint8), transform=from_origin(500040, 1999980, 10, 10))
    out = mosaic_to_reference([a, b], tmp_path / "m.tif", verbose=False)
    with rasterio.open(out) as src:
        assert src.shape == (4, 6)
        assert src.read(1)[3, 5] == 2
