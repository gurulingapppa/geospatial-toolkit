import json

import numpy as np

from geotk.cli import build_parser, main


def test_all_subcommands_registered():
    cmds = build_parser()._subparsers._group_actions[0].choices
    assert {"binarize", "mosaic", "iou", "iou-years", "gt-hits", "fragment",
            "cloud-fill", "zonal", "sample", "stac-search"} <= set(cmds)


def test_cli_binarize_then_iou(tif, tmp_path, capsys):
    a = tif("a.tif", np.array([[1, 2], [3, 1]], np.uint8))
    main(["binarize", "--in", str(a), "--keep", "1", "--out", str(tmp_path / "b.tif")])
    capsys.readouterr()
    main(["iou", "--a", str(tmp_path / "b.tif"), "--b", str(tmp_path / "b.tif")])
    assert json.loads(capsys.readouterr().out)["iou"] == 1.0


def test_cli_cloud_fill(tif, tmp_path):
    import rasterio
    stack = np.array([[[10.0]], [[50.0]], [[30.0]]], np.float32)
    p = tif("s.tif", stack)
    main(["cloud-fill", "--in", str(p), "--out", str(tmp_path / "f.tif"), "--mask", "50", "--sigma", "0"])
    with rasterio.open(tmp_path / "f.tif") as src:
        np.testing.assert_allclose(src.read()[:, 0, 0], [10, 20, 30])
