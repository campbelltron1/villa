"""Check dense fit destinations without loading a model or optimizing a volume."""
import json
from unittest.mock import Mock

import numpy as np
import pytest
from vc_reader import images

import lasagna_fit_data as fit


@pytest.mark.parametrize("width", [7, 3])
def test_fit_tifs_preserve_pages_and_channels(tmp_path, width):
    field = np.arange(2 * 5 * width, dtype=np.float32).reshape(2, 5, width)
    normal = np.stack((field, -field, field + 1))
    out = tmp_path / "tifs"
    fit._write_fit_tifs(out, normal, field, field % 2, field / 10)

    for z in range(len(field)):
        page = images.read(out / "normal.tif", page=z)
        assert page.shape == (5, width, 3)
        for channel in range(3):
            np.testing.assert_array_equal(page[..., channel], normal[channel, z])
        for name, ref in (("winding", field), ("validity", field % 2), ("density", field / 10)):
            page = images.read(out / f"{name}.tif", page=z)
            assert page.dtype == np.float32
            np.testing.assert_array_equal(page, ref[z])


@pytest.fixture
def run(tmp_path, monkeypatch):
    store = tmp_path / "input.zarr"
    (store / "2").mkdir(parents=True)
    (store / ".zgroup").write_text('{"zarr_format": 2}')
    manifest = tmp_path / "vol.lasagna.json"
    manifest.write_text(json.dumps({
        "version": 2,
        "groups": {"surface": {"zarr": "input.zarr/2", "scaledown": 2, "channels": ["grad_mag"]}},
        "provenance": "source.json",
        "umbilicus_json": "umb.json",
        "init_shell_dir": "shell",
    }))
    for name in ("source.json", "umb.json", "model.pt", "labels.tif"):
        (tmp_path / name).write_text("keep")
    monkeypatch.setattr(fit.torch, "load", Mock(side_effect=AssertionError("reached checkpoint")))

    def call(**kwargs):
        args = dict(model_path=tmp_path / "model.pt", input_path=manifest,
                    labels_path=tmp_path / "labels.tif", device_str="cpu")
        fit.fit_data_to_model(**{**args, **kwargs})

    return call


@pytest.mark.parametrize("output", [
    ".", "input.zarr", "input.zarr/2", "input.zarr/2/new", "shell",
    "vol.lasagna.json", "model.pt", "labels.tif",
])
def test_cannot_replace_input_tree(run, tmp_path, output):
    with pytest.raises(ValueError, match="overlap"):
        run(output_path=tmp_path / output)


@pytest.mark.parametrize("target", [
    "source.json", "umb.json", "vol.lasagna.json", "model.pt", "input.zarr/.zattrs",
    "shell/init.json", "lasagna-remote.json", ".lasagna-zarr-metadata/input.zarr/2/.zarray",
])
def test_stats_cannot_replace_input(run, tmp_path, target):
    with pytest.raises(ValueError, match="overlap"):
        run(output_path=tmp_path / "out.zarr", stats_json_path=tmp_path / target)


@pytest.mark.parametrize("name", ["normal", "winding", "validity", "density"])
def test_tif_alias_of_labels(run, tmp_path, name):
    (tmp_path / f"{name}.tif").hardlink_to(tmp_path / "labels.tif")
    with pytest.raises(ValueError, match="overlap"):
        run(tif_output_dir=tmp_path)


def test_intermediate_link_inside_output(run, tmp_path):
    out = tmp_path / "out.zarr"
    out.mkdir()
    (out / "link").symlink_to(tmp_path / "input.zarr", target_is_directory=True)
    (tmp_path / "alias").symlink_to(out / "link", target_is_directory=True)
    m = tmp_path / "vol.lasagna.json"
    m.write_text(m.read_text().replace("input.zarr/2", "alias/2"))
    with pytest.raises(ValueError, match="overlap"):
        run(output_path=out)


def test_compact_input(run, tmp_path):
    compact = tmp_path / "compact.zarr"
    compact.mkdir()
    (compact / ".zattrs").write_text(json.dumps({"lasagna": {
        "version": 3, "base_shape_zyx": [8, 8, 8], "source_to_base": 1,
        "groups": {"sd0": {"zarr": "sd0/0", "scaledown": 0, "channels": ["cos"]}},
        "validity_channel": "chunks",
    }}))
    with pytest.raises(ValueError, match="overlap"):
        run(input_path=compact, stats_json_path=compact / ".zattrs")


@pytest.mark.parametrize("target", ["normal.tif", "out.zarr/.zgroup", "normals_z0000.jpg"])
def test_outputs_cannot_replace_each_other(run, tmp_path, target):
    with pytest.raises(ValueError, match="overlap"):
        run(output_path=tmp_path / "out.zarr", tif_output_dir=tmp_path,
            normal_vis_dir=tmp_path, stats_json_path=tmp_path / target)


@pytest.mark.parametrize("depth", [32, 33])
def test_check_only_slices_that_will_be_written(run, tmp_path, monkeypatch, depth):
    (tmp_path / "density_z0032.tif").symlink_to(tmp_path / "labels.tif")
    monkeypatch.setattr(fit.torch, "load", lambda *a, **kw: {})
    monkeypatch.setattr(fit.fit_model.Model3D, "from_checkpoint", lambda *a, **kw: Mock(parameters=list))

    class Metadata:
        size = (depth, 8, 8)

        @property
        def origin_fullres(self):
            raise AssertionError("checked slices")

    monkeypatch.setattr(fit.fit_data, "load_3d_streaming", lambda **kw: Metadata())
    error = (ValueError, "overlap") if depth == 33 else (AssertionError, "checked slices")
    with pytest.raises(error[0], match=error[1]):
        run(normal_vis_dir=tmp_path, tif_output_dir=tmp_path)
    assert (tmp_path / "labels.tif").read_text() == "keep"


def test_case_of_new_output_names_follows_filesystem(run, tmp_path):
    out = tmp_path / "new"
    alias = tmp_path / "MODEL.PT"
    if alias.exists() and alias.samefile(tmp_path / "model.pt"):
        with pytest.raises(ValueError, match="overlap"):
            run(stats_json_path=out / "NORMAL.TIF", tif_output_dir=out)
    else:
        with pytest.raises(AssertionError, match="reached checkpoint"):
            run(stats_json_path=out / "NORMAL.TIF", tif_output_dir=out)
    assert not out.exists()


def test_stats_cannot_replace_checkpoint_through_symlink(run, tmp_path):
    link = tmp_path / "stats.json"
    link.symlink_to(tmp_path / "model.pt")
    with pytest.raises(ValueError, match="overlap"):
        run(stats_json_path=link, tif_output_dir=tmp_path)


def test_siblings_can_share_a_directory(run, tmp_path):
    with pytest.raises(AssertionError, match="reached checkpoint"):
        run(output_path=tmp_path / "fitted.zarr", tif_output_dir=tmp_path,
            normal_vis_dir=tmp_path, stats_json_path=tmp_path / "stats.json")
    assert not (tmp_path / "fitted.zarr").exists()
