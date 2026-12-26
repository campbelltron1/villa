"""The Zarr directory and both implicit debug TIFFs are destructive outputs."""
from pathlib import Path

import numpy as np
import pytest
from vc_reader import images
from vc_reader.reader import open_zarr

import labels_to_winding_volume as winding


@pytest.mark.parametrize(("source", "output"), [
    ("labels.tif", "labels.tif"),
    ("store/labels.tif", "store"),
    ("wind_dbg.tif", "wind.zarr"),
    ("wind_skel_dbg.tif", "wind.zarr"),
    ("linked.tif", "store"),
    ("labels.tif", "alias.zarr"),
    ("labels.tif", "pair.zarr"),
])
def test_overlapping_paths_rejected_before_read(tmp_path, monkeypatch, source, output):
    monkeypatch.chdir(tmp_path)
    Path("labels.tif").write_bytes(b"labels")
    Path("store").mkdir()
    Path("store/labels.tif").write_bytes(b"more labels")
    Path("store/link").symlink_to("../labels.tif")
    Path("linked.tif").symlink_to("store/link")
    Path("alias_dbg.tif").hardlink_to("labels.tif")
    Path("pair_skel_dbg.tif").symlink_to("pair_dbg.tif")
    monkeypatch.setattr(images, "read", lambda *a: pytest.fail("read labels before checking paths"))

    with pytest.raises(ValueError, match="paths overlap"):
        winding.main(["--input", source, "--output", output])


def test_winding_replaces_separate_outputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    labels = np.zeros((12, 12, 12), dtype=np.uint8)
    labels[:, :, [2, 9]] = 1
    images.write_tiff("labels.tif", labels, pages=True)
    Path("wind.zarr").mkdir()
    Path("wind.zarr/old").touch()
    Path("wind_dbg.tif").touch()
    Path("wind_skel_dbg.tif").touch()

    assert winding.main(["--input", "labels.tif", "--output", "wind.zarr"]) == 0
    np.testing.assert_array_equal(images.read("labels.tif"), labels)
    assert not Path("wind.zarr/old").exists()
    assert open_zarr("wind.zarr").shape == (3, 3, 3)
    assert images.read("wind_dbg.tif").shape == (5, 12, 12)
    assert images.read("wind_skel_dbg.tif").shape == (12, 12)
