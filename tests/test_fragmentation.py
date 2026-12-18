import numpy as np
import pytest
import rasterio

from geotk.fragmentation import cell_scores, fragmentation_arrays, fragmentation_raster


def test_solid_cell_scores_one():
    assert cell_scores(np.ones((10, 10))) == (1.0, 1.0)


def test_empty_cell_scores_zero():
    assert cell_scores(np.zeros((5, 5))) == (0.0, 0.0)


def test_split_into_n_equal_patches():
    cell = np.zeros((10, 10), np.uint8)
    cell[:, 0:2] = cell[:, 4:6] = cell[:, 8:10] = 1  # 3 strips of 20 px each
    mesh, fcd = cell_scores(cell)
    expected = 3 * 20 ** 2 / 100 ** 2
    assert mesh == pytest.approx(expected)
    assert fcd == pytest.approx(np.sqrt(expected))


def test_connectivity_matters_for_diagonals():
    cell = np.eye(4, dtype=np.uint8)
    m4, _ = cell_scores(cell, connectivity=4)
    m8, _ = cell_scores(cell, connectivity=8)
    assert m8 > m4


def test_arrays_masked_to_forest():
    f = np.zeros((20, 20), np.uint8)
    f[:10, :10] = 1
    mesh, fcd = fragmentation_arrays(f, cell_px=10)
    assert fcd[0, 0] == 1.0 and fcd[15, 15] == 0.0 and mesh[0, 15] == 0.0


def test_streaming_matches_in_memory(tif, tmp_path):
    rng = np.random.default_rng(0)
    f = (rng.random((47, 53)) > 0.4).astype(np.uint8)
    path = tif("forest.tif", f)
    fragmentation_raster(path, tmp_path / "fcd.tif", tmp_path / "mesh.tif", grid_m=100)
    _, fcd_mem = fragmentation_arrays(f, cell_px=10, px_area_m2=100.0)
    with rasterio.open(tmp_path / "fcd.tif") as src:
        np.testing.assert_allclose(src.read(1), fcd_mem, rtol=1e-6)
