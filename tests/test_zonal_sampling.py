import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import Point, box

from geotk.sampling import buffer_m, stratified_points
from geotk.zonal import min_max_normalise, weighted_average, zonal_table


@pytest.fixture
def polys():
    return gpd.GeoDataFrame({"vid": ["A", "B"]},
                            geometry=[box(500000, 1999950, 500050, 2000000),
                                      box(500050, 1999950, 500100, 2000000)], crs="EPSG:32643")


def test_zonal_continuous(tif, polys):
    arr = np.zeros((10, 10), np.float32); arr[:, 5:] = 4
    df = zonal_table(polys, tif("v.tif", arr), stats=("mean", "count"), id_col="vid")
    assert df.vid.tolist() == ["A", "B"]
    assert df["mean"].tolist() == [0, 4] and df["count"].tolist() == [25, 25]


def test_zonal_categorical_hectares(tif, polys):
    arr = np.ones((10, 10), np.uint8); arr[:5, :] = 2
    df = zonal_table(polys, tif("c.tif", arr, nodata=0), categorical=True)
    assert df["2_px"].tolist() == [25, 25]
    assert df["2_ha"].iloc[0] == pytest.approx(0.25)
    assert df["2_frac"].iloc[0] == 1.0


def test_helpers():
    assert weighted_average([1, 3], [1, 3]) == 2.5
    assert np.isnan(weighted_average([1], [0]))
    np.testing.assert_allclose(min_max_normalise([2, 4, 6], 0, 100), [0, 50, 100])
    assert (min_max_normalise([5, 5]) == 0).all()


def test_stratified_points(tif):
    arr = np.zeros((20, 20), np.uint8); arr[:2, :2] = 1; arr[10:, :] = 2
    pts = stratified_points(tif("s.tif", arr, nodata=0), n_per_class=10, seed=3)
    counts = pts["class"].value_counts().to_dict()
    assert counts == {1: 4, 2: 10}
    assert (arr[pts.row, pts.col] == pts["class"]).all()
    again = stratified_points(tif("s2.tif", arr, nodata=0), n_per_class=10, seed=3)
    assert pts.row.tolist() == again.row.tolist()


def test_buffer_m_lonlat():
    g = gpd.GeoDataFrame(geometry=[Point(77.5, 12.9)], crs=4326)
    out = buffer_m(g, 100)
    assert out.crs.to_epsg() == 4326
    area = out.to_crs(out.estimate_utm_crs()).area.iloc[0]
    assert area == pytest.approx(np.pi * 100 ** 2, rel=0.01)
