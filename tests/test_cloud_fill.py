import numpy as np

from geotk.cloud_fill import fill_cube, fill_series, mask_values


def test_fill_series_interior_and_edges():
    out = fill_series([np.nan, 1, np.nan, 3, np.nan], sigma=0)
    np.testing.assert_allclose(out, [1, 1, 2, 3, 3])


def test_fill_series_all_nan():
    assert np.isnan(fill_series([np.nan] * 4)).all()


def test_cube_matches_series_and_keeps_empty_pixels():
    rng = np.random.default_rng(1)
    cube = rng.random((12, 3, 3)).astype(np.float32)
    cube[rng.random(cube.shape) < 0.3] = np.nan
    cube[:, 0, 0] = np.nan
    out = fill_cube(cube, sigma=1)
    assert np.isnan(out[:, 0, 0]).all()
    np.testing.assert_allclose(out[:, 1, 2], fill_series(cube[:, 1, 2], sigma=1), rtol=1e-5)
    assert np.isfinite(out[:, 1:, :]).all()


def test_fill_cube_output_is_writable():
    # pandas >= 3 returns read-only arrays from to_numpy() unless copied
    out = fill_cube(np.array([[[1.0]], [[np.nan]], [[3.0]]]), sigma=0)
    out[0, 0, 0] = 5
    assert out[1, 0, 0] == 2


def test_mask_values():
    out = mask_values([0, 50, 120, 300], values=(0, 50), valid_range=(100, 200))
    assert np.isnan(out[[0, 1, 3]]).all() and out[2] == 120
