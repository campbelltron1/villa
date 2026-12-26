"""Resume checks for run_batch.sh's final label export."""
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import tifffile
from vc_reader import images
from vc_reader.reader import create_group

import fitted_to_unet_labels as labels


def _write_labels(directory, shape, *, legacy=False):
    directory.mkdir(parents=True)
    for name in ("cos", "grad_mag", "dir_z", "dir_y", "dir_x", "validity"):
        path = directory / f"{name}.tif"
        data = np.zeros(shape, dtype=np.float32)
        if name.startswith("dir_"):
            data = np.stack((data, data), axis=1 if legacy else -1)
        if legacy:
            tifffile.imwrite(path, data, photometric="rgb" if shape[-1] == 3 else "minisblack")
        else:
            images.write_tiff(path, data, pages=True)


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("shape", [(2, 5, 7), (1, 5, 3)])
def test_archived_labels_without_fit(tmp_path, legacy, shape):
    out = tmp_path / "labels"
    _write_labels(out, shape, legacy=legacy)
    labels.check_labels(tmp_path / "fitted.zarr", out)


def test_labels_must_match_fit_and_each_other(tmp_path):
    out = tmp_path / "labels"
    src = tmp_path / "fitted.zarr"
    _write_labels(out, (2, 5, 3))
    create_group(src).create_array("winding", shape=(2, 5, 4), chunks=(2, 5, 4), dtype=np.float32)
    with pytest.raises(ValueError, match="winding"):
        labels.check_labels(src, out)


@pytest.mark.parametrize("name, bad_shape", [
    ("density", (1, 5, 7)),  # NumPy would silently repeat one plane.
    ("validity", (2, 1, 7)),
    ("normal", (3, 2, 5, 1)),
    ("normal", (4, 2, 5, 7)),
    ("winding", (5, 7)),
])
def test_inconsistent_fit_cannot_overwrite_or_validate_labels(tmp_path, name, bad_shape):
    src, out = tmp_path / "fitted.zarr", tmp_path / "labels"
    shape = (2, 5, 7)
    _write_labels(out, shape)
    before = {p: p.read_bytes() for p in out.iterdir()}
    fitted = create_group(src)
    shapes = dict(normal=(3, *shape), winding=shape, validity=shape, density=shape)
    shapes[name] = bad_shape
    for key, dims in shapes.items():
        fitted.create_array(key, shape=dims, chunks=dims, dtype=np.float32)

    with pytest.raises(ValueError, match=name):
        labels.check_labels(src, out)
    with pytest.raises(ValueError, match=name):
        labels.convert(str(src), str(out))
    assert {p: p.read_bytes() for p in out.iterdir()} == before


@pytest.mark.parametrize("damage", ["depth", "dtype", "mixed", "truncated"])
def test_invalid_direction_stack(tmp_path, damage):
    out = tmp_path / "labels"
    _write_labels(out, (4, 5, 7), legacy=damage == "truncated")
    path = out / "dir_z.tif"
    if damage == "depth":
        images.write_tiff(path, np.zeros((1, 5, 7, 2), "f4"), pages=True)
    elif damage == "dtype":
        images.write_tiff(path, np.zeros((4, 5, 7, 2), "u1"), pages=True)
    elif damage == "mixed":
        tifffile.imwrite(path, np.zeros((4, 2, 5, 7), "f4"), photometric="minisblack")
    else:
        path.write_bytes(path.read_bytes()[:path.stat().st_size // 2])
    with pytest.raises(ValueError, match="dir_z.tif"):
        labels.check_labels(tmp_path / "absent", out)


@pytest.mark.parametrize("stop_after", [1, 2, 3, 4, 5, 6])
def test_interrupted_overwrite_requires_new_export(tmp_path, monkeypatch, stop_after):
    src, out = tmp_path / "fitted.zarr", tmp_path / "labels"
    field = np.ones((2, 5, 7), dtype=np.float32)
    fitted = create_group(src)
    for name, data in (("normal", np.stack((field, field, field))), ("winding", field),
                       ("validity", field), ("density", field)):
        fitted.create_array(name, shape=data.shape, chunks=data.shape, dtype=np.float32)[...] = data

    fitted.attrs.put({"lasagna_fit_sha256": "a" * 64})
    labels.convert(str(src), str(out))
    labels.check_labels(src, out)
    write = images.write_tiff
    written = []

    def interrupt(path, *args, **kwargs):
        write(path, *args, **kwargs)
        written.append(Path(path).name)
        if len(written) == stop_after:
            raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(images, "write_tiff", interrupt)
        with pytest.raises(InterruptedError):
            labels.convert(str(src), str(out))
    assert ("validity.tif" in written) == (stop_after == 6)
    assert not (out / "lasagna_fit.sha256").exists()
    for fit in (src, tmp_path / "archived"):
        with pytest.raises(ValueError, match="incomplete"):
            labels.check_labels(fit, out)

    labels.convert(str(src), str(out))
    labels.check_labels(src, out)
    assert len(list(out.glob("*.tif"))) == 6
    np.testing.assert_array_equal(images.read(out / "validity.tif", page=0), field[0])


def test_same_shape_refit_requires_fresh_labels(tmp_path):
    from lasagna_fit_data import _write_fit_zarr

    src, out = tmp_path / "fitted.zarr", tmp_path / "labels"
    field = np.ones((2, 5, 7), dtype=np.float32)
    normal = np.stack((field, field, field))

    def refit(density):
        _write_fit_zarr(src, normal, field, field, density, (0, 0, 0), (1, 1, 1))

    refit(field)
    labels.convert(str(src), str(out))
    before = {p: p.read_bytes() for p in out.iterdir()}
    refit(field.copy())
    labels.check_labels(src, out)

    refit(field * 2)
    with pytest.raises(ValueError, match="rerun fitted_to_unet_labels"):
        labels.check_labels(src, out)
    assert {p: p.read_bytes() for p in out.iterdir()} == before
    labels.check_labels(tmp_path / "archived", out)

    labels.convert(str(src), str(out))
    labels.check_labels(src, out)
    assert (images.read(out / "grad_mag.tif", page=0) == 2).all()


def test_only_one_side_has_fit_digest(tmp_path):
    src, out = tmp_path / "fitted.zarr", tmp_path / "labels"
    shape = (2, 5, 7)
    fitted = create_group(src, attrs={"lasagna_fit_sha256": "a" * 64})
    for name in ("normal", "winding", "validity", "density"):
        dims = (3, *shape) if name == "normal" else shape
        fitted.create_array(name, shape=dims, chunks=dims, dtype=np.float32)

    _write_labels(out, shape)
    with pytest.raises(ValueError, match="lasagna_fit.sha256"):
        labels.check_labels(src, out)
    labels.convert(str(src), str(out))
    labels.check_labels(src, out)
    fitted.attrs.put({})
    with pytest.raises(ValueError, match="lasagna_fit.sha256"):
        labels.check_labels(src, out)
    labels.convert(str(src), str(out))
    labels.check_labels(src, out)
    assert not (out / "lasagna_fit.sha256").exists()


def test_interrupted_fit_cannot_overwrite_or_validate_labels(tmp_path):
    src, out = tmp_path / "fitted.zarr", tmp_path / "labels"
    shape = (2, 5, 7)
    _write_labels(out, shape)
    before = {p: p.read_bytes() for p in out.iterdir()}
    fitted = create_group(src, attrs={"lasagna_fit_incomplete": True})
    for name in ("normal", "winding", "validity", "density"):
        dims = (3, *shape) if name == "normal" else shape
        array = fitted.create_array(name, shape=dims, chunks=dims, dtype=np.float32)
        if name != "density":
            array[:] = np.ones(dims, dtype=np.float32)

    with pytest.raises(ValueError, match="incomplete"):
        labels.check_labels(src, out)
    with pytest.raises(ValueError, match="incomplete"):
        labels.convert(str(src), str(out))
    assert {p: p.read_bytes() for p in out.iterdir()} == before

    # An unmarked sparse fit can legitimately have an all-zero density field.
    fitted.attrs.put({})
    labels.convert(str(src), str(out))
    labels.check_labels(src, out)
    assert not images.read(out / "grad_mag.tif", page=0).any()


def test_failed_input_read_preserves_complete_labels(tmp_path):
    src, out = tmp_path / "missing.zarr", tmp_path / "labels"
    _write_labels(out, (2, 5, 7))
    before = {p: p.read_bytes() for p in out.iterdir()}
    with pytest.raises(FileNotFoundError):
        labels.convert(str(src), str(out))
    assert {p: p.read_bytes() for p in out.iterdir()} == before
    labels.check_labels(src, out)


@pytest.mark.skipif(not shutil.which("bash") or not shutil.which("xargs"), reason="requires bash and xargs")
@pytest.mark.parametrize("damage", [None, "missing", "empty", "channels", "interrupted"])
def test_batch_checks_labels_without_overwriting(tmp_path, damage):
    src = Path(labels.__file__).resolve().parent
    out = tmp_path / "batch output" / "sample" / "unet_labels"
    _write_labels(out, (2, 5, 3))
    bad = out / "dir_x.tif"
    if damage == "missing":
        bad.unlink()
    elif damage == "empty":
        bad.write_bytes(b"")
    elif damage == "channels":
        # Same array shape as ZYX, but the old writer interpreted X as RGB.
        bad = out / "validity.tif"
        images.write_tiff(bad, np.zeros((2, 5, 3), "f4"))
    elif damage == "interrupted":
        bad = out / labels._INCOMPLETE
        bad.mkdir()
    before = {p: p.read_bytes() if p.is_file() else None for p in out.iterdir()}
    python = tmp_path / "python"
    python.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n')
    python.chmod(0o755)
    result = subprocess.run(
        ["bash", src / "run_batch.sh", out.parent.parent, "sample_surface.tif"],
        env=dict(os.environ, SRC=str(src.parent), PATH=f"{tmp_path}{os.pathsep}{os.environ['PATH']}"),
        text=True, capture_output=True, timeout=30,
    )
    if damage is None:
        assert result.returncode == 0, result.stderr
        assert "already complete" in result.stdout
    else:
        assert result.returncode != 0
        assert bad.name in result.stderr
        assert "already complete" not in result.stdout
    assert {p: p.read_bytes() if p.is_file() else None for p in out.iterdir()} == before
