import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import Point

from geotk.validation import area_iou, gt_buffer_hits, iou_year_pairs


def test_area_iou(tif):
    a = np.zeros((10, 10), np.uint8); a[:, :5] = 1
    b = np.zeros((10, 10), np.uint8); b[:, 2:7] = 1
    r = area_iou(tif("a.tif", a), tif("b.tif", b))
    assert r["iou"] == pytest.approx(30 / 70)
    assert r["area_a_ha"] == pytest.approx(0.5)  # 50 px * 100 m2
    assert r["diff_ha"] == 0


def test_area_iou_grid_mismatch(tif):
    with pytest.raises(ValueError):
        area_iou(tif("a.tif", np.ones((3, 3), np.uint8)), tif("b.tif", np.ones((4, 4), np.uint8)))


def test_iou_year_pairs(tmp_path, tif):
    for y in (2020, 2021, 2023):
        tif(f"R1_{y}_TREE.tif", np.ones((3, 3), np.uint8))
    df = iou_year_pairs(tmp_path)
    assert list(zip(df.year1, df.year2)) == [(2020, 2021)]
    assert df.iou.iloc[0] == 1.0


def test_gt_buffer_hits(tif):
    arr = np.zeros((20, 20), np.uint8); arr[10, 10] = 1  # pixel centre (500105, 1999895)
    path = tif("f.tif", arr)
    pts = gpd.GeoDataFrame(geometry=[Point(500105, 1999895),   # on the pixel
                                     Point(500105, 1999882),   # 13 m from centre, 8 m from edge
                                     Point(500020, 1999980)],  # far
                           crs="EPSG:32643")
    res, rate = gt_buffer_hits(pts, path, buffer_m=10)
    assert res.hit.tolist() == [True, True, False]
    res0, _ = gt_buffer_hits(pts, path, buffer_m=1)
    assert res0.hit.tolist() == [True, False, False]


def test_gt_hits_reprojects_lonlat_points(tif):
    path = tif("f.tif", np.ones((10, 10), np.uint8))
    pts = gpd.GeoDataFrame(geometry=[Point(500050, 1999950)], crs="EPSG:32643").to_crs(4326)
    _, rate = gt_buffer_hits(pts, path)
    assert rate == 1.0
