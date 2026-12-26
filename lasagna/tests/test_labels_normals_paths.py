"""Path checks must run before recovery, preprocessing or native normal fitting."""
from __future__ import annotations

import pytest

import labels_to_lasagna_normals as conv


def _args(labels, work, output):
    return ["--input", str(labels), "--work-dir", str(work), "--output", str(output)]


@pytest.mark.parametrize(("source", "dest", "skip_gen", "skip_fit"), [
    ("labels.tif", "labels.tif", True, True),
    ("data/labels.tif", "data", True, True),
    ("work/binary.zarr/labels.tif", "out", False, True),
    ("work/normalgrids/labels.tif", "out", False, False),
    ("work/ngrids_normals.zarr/labels.tif", "out", True, False),
    ("labels.tif", "work/binary.zarr", False, False),
    ("labels.tif", "work/normalgrids", True, False),
    ("labels.tif", "work/ngrids_normals.zarr", True, True),
    ("labels.tif", "work/ngrids_normals.zarr/result", True, True),
    ("labels.tif", "work", True, True),
])
def test_overlap_stops_before_reading(tmp_path, monkeypatch, source, dest, skip_gen, skip_fit):
    labels, work = tmp_path / source, tmp_path / "work"
    labels.parent.mkdir(parents=True, exist_ok=True)
    labels.write_bytes(b"keep")
    before = set(tmp_path.rglob("*"))
    args = _args(labels, work, tmp_path / dest)
    if skip_gen:
        args.append("--skip-gen-normalgrids")
    if skip_fit:
        args.append("--skip-fit-normals")
    monkeypatch.setattr(conv.images, "read", lambda _: pytest.fail("started preprocessing"))
    with pytest.raises(ValueError, match="overlap"):
        conv.main(args)
    assert labels.read_bytes() == b"keep"
    assert set(tmp_path.rglob("*")) == before


def test_replacing_output_would_break_input_symlink_chain(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (tmp_path / "labels.tif").touch()
    (out / "link").symlink_to("../labels.tif")
    (tmp_path / "input").symlink_to("out/link")
    with pytest.raises(ValueError, match="overlap"):
        conv.main(_args(tmp_path / "input", tmp_path / "work", out))


def test_work_stores_alias_each_other(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    (work / "ngrids_normals.zarr").symlink_to("binary.zarr")
    with pytest.raises(ValueError, match="overlap"):
        conv.main(_args(tmp_path / "missing.tif", work, tmp_path / "out") + ["--skip-fit-normals"])


@pytest.mark.parametrize("dest", ["result", "binary.zarr", "normalgrids"])
def test_unused_work_paths_do_not_block_conversion(tmp_path, dest):
    work = tmp_path / "work"
    args = _args(tmp_path / "missing.tif", work, work / dest)
    with pytest.raises(FileNotFoundError):
        conv.main(args + ["--skip-gen-normalgrids", "--skip-fit-normals"])


@pytest.mark.parametrize("store", ["normalgrids", "ngrids_normals.zarr"])
def test_labels_inside_read_only_store_are_safe(tmp_path, monkeypatch, store):
    work = tmp_path / "work"
    labels = work / store / "input.tif"
    labels.parent.mkdir(parents=True)
    labels.write_bytes(b"keep")
    args = _args(labels, work, work / "result") + ["--skip-gen-normalgrids"]
    if store == "ngrids_normals.zarr":
        args.append("--skip-fit-normals")

    def stop_at_read(path):
        assert path == str(labels)
        raise FileNotFoundError("reached TIFF reader")

    monkeypatch.setattr(conv.images, "read", stop_at_read)
    with pytest.raises(FileNotFoundError, match="reached TIFF reader"):
        conv.main(args)
    assert labels.read_bytes() == b"keep"


def test_output_hard_link_to_labels(tmp_path):
    labels = tmp_path / "labels.tif"
    labels.write_bytes(b"keep")
    output = tmp_path / "output"
    output.hardlink_to(labels)
    with pytest.raises(ValueError, match="overlap"):
        conv.main(_args(labels, tmp_path / "work", output))
    assert output.samefile(labels)
