"""Exercise the actual batch launcher without running the fit pipeline."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


pytestmark = pytest.mark.skipif(
    not shutil.which("bash") or not shutil.which("xargs"), reason="requires bash and xargs"
)
SCRIPT = Path(__file__).resolve().parents[1] / "run_batch.sh"


def _batch(tmp_path, out, *files):
    # Record argv in each prep1.log and stop before the second step.
    python = tmp_path / "python"
    python.write_text("#!/bin/bash\nprintf '%s\\0' \"$@\"\nexit 87\n")
    python.chmod(0o755)
    return subprocess.run(
        ["bash", SCRIPT, out, *files],
        env=dict(os.environ, SRC=str(SCRIPT.parents[1]), PATH=f"{tmp_path}{os.pathsep}{os.environ['PATH']}"),
        text=True, capture_output=True, timeout=15,
    )


@pytest.mark.parametrize("other", [
    "one/sample_surface.tif",
    "two/sample_surface.tif",
    "two/sample.tif",
    pytest.param("two/SAMPLE.tif", marks=pytest.mark.skipif(sys.platform != "darwin", reason="Mac")),
])
def test_duplicate_output_stops_entire_batch(tmp_path, other):
    out = tmp_path / "batch output"
    result = _batch(tmp_path, out, "first.tif", "one/sample_surface.tif", other)
    assert result.returncode != 0
    assert "Duplicate" in result.stderr and "sample" in result.stderr.lower()
    assert not out.exists()


def test_symlink_alias_stops_entire_batch(tmp_path):
    out = tmp_path / "batch output"
    sample = out / "sample"
    sample.mkdir(parents=True)
    (out / "alias").symlink_to("sample", target_is_directory=True)
    result = _batch(tmp_path, out, "first.tif", "sample_surface.tif", "alias.tif")
    assert result.returncode != 0
    assert "Duplicate" in result.stderr and "alias" in result.stderr
    assert not (out / "first" / "logs").exists()
    assert not list(sample.iterdir())


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("route", ["nested", "linked-parent", "via-store"])
def test_nested_output_stops_entire_batch(tmp_path, reverse, route):
    out = tmp_path / "batch output"
    sample = out / "one"
    if route == "linked-parent":
        out.mkdir()
        sample.symlink_to("existing", target_is_directory=True)
        sample = out / "existing"
    store = sample / "winding.zarr"
    store.mkdir(parents=True)
    if route == "via-store":
        # The final target is separate, but replacing the store breaks its path.
        (store / "redirect").symlink_to(tmp_path, target_is_directory=True)
        store = store / "redirect"
    archive = store / "archive"
    archive.mkdir()
    (archive / "previous.tif").write_bytes(b"keep")
    (out / "two").symlink_to(archive.relative_to(out), target_is_directory=True)

    files = ["one_surface.tif", "two.tif"]
    if reverse:
        files.reverse()
    result = _batch(tmp_path, out, "first.tif", *files)
    assert result.returncode != 0
    assert "overlap" in result.stderr and str(out / "one") in result.stderr
    assert str(out / "two") in result.stderr
    assert not any((out / label / "logs").exists() for label in ("first", "one", "two"))
    assert (out / "two" / "previous.tif").read_bytes() == b"keep"


def test_linked_siblings_still_dispatch(tmp_path):
    out = tmp_path / "batch output"
    out.mkdir()
    for label in ("one", "one-more"):
        target = tmp_path / "archive" / label
        target.mkdir(parents=True)
        (out / label).symlink_to(target, target_is_directory=True)
    result = _batch(tmp_path, out, "one.tif", "one-more.tif")
    assert result.returncode != 0  # prep1 intentionally fails
    for label in ("one", "one-more"):
        assert (out / label / "logs" / "prep1.log").is_file()


def test_occupied_sample_path_stops_entire_batch(tmp_path):
    out = tmp_path / "batch output"
    out.mkdir()
    (out / "sample").write_bytes(b"keep")
    result = _batch(tmp_path, out, "first.tif", "sample.tif")
    assert result.returncode != 0
    assert "Cannot prepare sample directory" in result.stderr
    assert not (out / "first" / "logs").exists()
    assert (out / "sample").read_bytes() == b"keep"


def test_single_symlink_output_still_works(tmp_path):
    out = tmp_path / "batch output"
    out.mkdir()
    target = tmp_path / "existing sample"
    target.mkdir()
    (out / "alias").symlink_to(target, target_is_directory=True)
    result = _batch(tmp_path, out, "alias.tif")
    assert result.returncode != 0  # prep1 intentionally fails
    assert (target / "logs" / "prep1.log").is_file()


def test_unicode_sample_names_follow_output_filesystem(tmp_path):
    out = tmp_path / "batch output"
    composed, decomposed = "caf\u00e9", "cafe\u0301"
    (tmp_path / composed).mkdir()
    result = _batch(tmp_path, out, "first.tif", f"{composed}.tif", f"{decomposed}.tif")
    assert result.returncode != 0
    if (tmp_path / decomposed).exists():
        assert "Duplicate" in result.stderr
        assert not (out / "first" / "logs").exists()
        assert not (out / composed / "logs").exists()
    else:
        assert not (out / composed).samefile(out / decomposed)
        for name in ("first", composed, decomposed):
            assert (out / name / "logs" / "prep1.log").is_file()


@pytest.mark.parametrize("name", [".tif", "_surface.tif", "._surface.tif", ".._surface.tif", "dir/"])
def test_invalid_sample_directory(tmp_path, name):
    out = tmp_path / "batch output"
    result = _batch(tmp_path, out, "first.tif", name)
    assert result.returncode != 0
    assert "Invalid" in result.stderr
    assert not out.exists()


def test_distinct_inputs_reach_their_own_workers_verbatim(tmp_path):
    out = tmp_path / "batch {} output"
    names = [
        "one", "one_surface", "00", "0", "two 'quoted'", 'three "quotes"', "a\\b", "x\ny", "trailing\n", "x*", "x",
    ]
    root = "root with spaces/" + "long path/" * 25
    files = [f"{root}{name}_surface.tif" for name in names]
    result = _batch(tmp_path, out, *files)
    assert result.returncode != 0  # each prep1 intentionally fails
    assert {p.name for p in out.iterdir()} == set(names)
    for name, path in zip(names, files):
        sample = out / name
        argv = (sample / "logs" / "prep1.log").read_bytes().split(b"\0")
        assert argv == [
            os.fsencode(SCRIPT.parent / "labels_to_winding_volume.py"),
            b"--input", os.fsencode(path), b"--output", os.fsencode(sample / "winding.zarr"), b"",
        ]


@pytest.mark.parametrize("route", [
    "winding.zarr/two.tif", "winding_dbg.tif", "winding_skel_dbg.tif",
    "via-store", "via-debug", "linked-sample",
])
def test_input_under_another_sample_stops_entire_batch(tmp_path, monkeypatch, route):
    monkeypatch.chdir(tmp_path)
    out = Path("batch")
    sample = out / "one"
    store = sample / "winding.zarr"
    store.mkdir(parents=True)
    first = Path("one_surface.tif")
    first.write_bytes(b"first")
    source = sample / route
    if route == "linked-sample":
        sample.rename("external")
        sample.symlink_to("../external", target_is_directory=True)
        source = Path("external/winding.zarr/two.tif")
    elif route == "via-store":
        # The final target survives, but overwriting the store breaks the route.
        (store / "link").symlink_to("../../..", target_is_directory=True)
        Path("alias").symlink_to(store / "link", target_is_directory=True)
        source = Path("alias/two.tif")
    elif route == "via-debug":
        (sample / "winding_dbg.tif").symlink_to("../../original.tif")
        source = Path("two.tif")
        source.symlink_to(sample / "winding_dbg.tif")
    source.write_bytes(b"second")

    # The threatened input can precede the worker that would overwrite it.
    result = _batch(tmp_path, out, source, first)
    assert result.returncode != 0
    assert "overlap" in result.stderr and str(source) in result.stderr
    assert not (sample / "logs").exists()
    assert not (out / source.stem / "logs").exists()
    assert source.read_bytes() == b"second"


def test_separate_linked_inputs_still_dispatch(tmp_path):
    out = tmp_path / "batch"
    label = tmp_path / "one.tif"
    label.write_bytes(b"labels")
    alias = tmp_path / "two.tif"
    alias.symlink_to(label)
    result = _batch(tmp_path, out, alias, label)
    assert result.returncode != 0  # prep1 intentionally fails
    for path in (label, alias):
        log = out / path.stem / "logs" / "prep1.log"
        assert log.read_bytes().split(b"\0")[2] == os.fsencode(path)


def _fit_outputs(sample):
    (sample / "fitted.zarr").mkdir(parents=True)
    tifs = sample / "fitted_tif"
    tifs.mkdir()
    for name in ("normal", "winding", "validity", "density"):
        (tifs / f"{name}.tif").write_bytes(b"volume")
    (sample / "fit_data_stats.json").write_text("{}")


@pytest.mark.parametrize("missing", ["validity", "density", "stats"])
def test_interrupted_fit_resumes_at_fit_data(tmp_path, missing):
    out = tmp_path / "batch"
    sample = out / "one"
    source = tmp_path / "one.tif"
    source.write_bytes(b"input")
    _fit_outputs(sample)
    (sample / "stats.json").write_text("{}")
    (sample / "fit_data_stats.json").unlink()
    if missing == "validity":
        (sample / "fitted_tif/validity.tif").unlink()
    if missing != "stats":
        (sample / "fitted_tif/density.tif").unlink()
    result = _batch(tmp_path, out, source)
    assert result.returncode != 0  # worker stub fails at the first pending step
    logs = sample / "logs"
    assert b"lasagna_fit_data.py" in (logs / "fit_data.log").read_bytes()
    assert not (logs / "unet_labels.log").exists()
    assert not (logs / "prep1.log").exists()


@pytest.mark.parametrize("damage", [
    "normal", "winding", "validity", "density", "empty", "zarr", "truncated", "broken",
    "no-analysis", "no-input",
])
def test_ambiguous_fit_stops_before_dispatch(tmp_path, damage):
    out = tmp_path / "batch"
    sample = out / "one"
    source = tmp_path / "one.tif"
    _fit_outputs(sample)
    stats = sample / "fit_data_stats.json"
    if damage != "no-input":
        source.write_bytes(b"input")
    if damage != "no-analysis":
        (sample / "stats.json").write_text("{}")
    if damage in ("no-analysis", "no-input"):
        stats.unlink()
    elif damage == "truncated":
        stats.write_text('{"losses":')
    elif damage == "broken":
        stats.unlink()
        stats.symlink_to("missing")
    elif damage == "empty":
        (sample / "fitted_tif/density.tif").write_bytes(b"")
    elif damage == "zarr":
        (sample / "fitted.zarr").rmdir()
    else:
        (sample / f"fitted_tif/{damage}.tif").unlink()
    result = _batch(tmp_path, out, "other.tif", source)
    assert result.returncode != 0
    assert str(sample) in result.stderr and "fit_data" in result.stderr
    assert not (out / "other/logs").exists()
    assert not (sample / "logs").exists()


@pytest.mark.parametrize("damage", ["empty", "truncated", "array", "broken", "directory"])
@pytest.mark.parametrize("fit", ["absent", "interrupted", "complete"])
def test_invalid_analysis_stops_before_dispatch(tmp_path, damage, fit):
    out = tmp_path / "batch"
    sample = out / "one"
    sample.mkdir(parents=True)
    source = tmp_path / "one.tif"
    source.write_bytes(b"input")
    if fit == "complete":
        _fit_outputs(sample)
    elif fit == "interrupted":
        (sample / "fitted.zarr").mkdir()

    stats = sample / "stats.json"
    if damage == "broken":
        stats.symlink_to("missing")
    elif damage == "directory":
        stats.mkdir()
    else:
        stats.write_text({"empty": "", "truncated": '{"losses":', "array": "[]"}[damage])

    result = _batch(tmp_path, out, "other.tif", source)
    assert result.returncode != 0
    assert str(stats) in result.stderr
    assert not (out / "other/logs").exists()
    assert not (sample / "logs").exists()


def test_complete_fit_needs_no_original_input(tmp_path):
    out = tmp_path / "batch"
    sample = out / "one"
    _fit_outputs(sample)
    result = _batch(tmp_path, out, tmp_path / "one.tif")
    assert result.returncode != 0  # label worker stub
    assert b"fitted_to_unet_labels.py" in (sample / "logs/unet_labels.log").read_bytes()
    assert not (sample / "logs/fit_data.log").exists()


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("stage, marker", [
    ("prep1", None), ("prep2", None), ("fit", None), ("analyze", None),
    ("fit_data", None), ("unet_labels", None),
    ("fit_data", "stats.json"), ("unet_labels", "stats.json"),
    ("unet_labels", "complete"), ("fit_data", "interrupted"),
])
def test_log_alias_stops_entire_batch(tmp_path, stage, marker, reverse):
    out = tmp_path / "batch"
    sample = out / "one"
    first = tmp_path / "one_surface.tif"
    second = tmp_path / "two.tif"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    log = sample / "logs" / f"{stage}.log"
    log.parent.mkdir(parents=True)
    if marker == "complete":
        _fit_outputs(sample)
    elif marker == "interrupted":
        (sample / "stats.json").write_text("{}")
        (sample / "fitted_tif").mkdir()
        (sample / "fitted_tif/winding.tif").touch()
    elif marker:
        (sample / marker).write_text("{}")
    if reverse:
        os.link(second, log)
    else:
        log.symlink_to(os.path.relpath(second, log.parent))

    files = (second, first) if reverse else (first, second)
    result = _batch(tmp_path, out, *files)
    assert result.returncode != 0
    assert str(log) in result.stderr and str(second) in result.stderr
    assert not (sample / "work").exists()
    assert not (out / "two" / "logs").exists()
    assert second.read_bytes() == b"second"


@pytest.mark.parametrize("name, stage", [
    ("stats.json", "fit_data"), ("fit_data_stats.json", "unet_labels"),
])
@pytest.mark.parametrize("owner", ["self", "earlier", "later"])
def test_log_cannot_overwrite_checkpoint(tmp_path, name, stage, owner):
    out = tmp_path / "batch"
    sample = out / "one"
    log = sample / "logs" / f"{stage}.log"
    log.parent.mkdir(parents=True)
    checkpoint = (sample if owner == "self" else out / "two") / name
    if name == "fit_data_stats.json":
        _fit_outputs(checkpoint.parent)
    else:
        checkpoint.parent.mkdir(exist_ok=True)
        checkpoint.write_text('{"losses": {}}')
    original = checkpoint.read_bytes()
    if owner == "self":
        log.symlink_to(f"../{name}")
    else:
        # Even a completed sample can lose its stats to another worker.
        (checkpoint.parent / "unet_labels").mkdir()
        (checkpoint.parent / "unet_labels/validity.tif").touch()
        os.link(checkpoint, log)

    files = ("two.tif", "one.tif") if owner == "earlier" else ("one.tif", "two.tif")
    result = _batch(tmp_path, out, *files)
    assert result.returncode != 0
    assert str(log) in result.stderr and str(checkpoint) in result.stderr
    assert not (sample / "work").exists()
    assert not (out / "two/work").exists()
    assert checkpoint.read_bytes() == original


@pytest.mark.parametrize("name", ["stats.json", "fit_data_stats.json"])
def test_log_cannot_target_future_checkpoint(tmp_path, name):
    out = tmp_path / "batch"
    log = out / "one/logs/unet_labels.log"
    log.parent.mkdir(parents=True)
    # Both checkpoints can appear before the label worker opens the log.
    log.symlink_to(f"../work/../{name}")
    result = _batch(tmp_path, out, "one.tif")
    assert result.returncode != 0
    assert str(log) in result.stderr and name in result.stderr
    assert not (out / "one/work").exists()


def test_unused_and_unrelated_checkpoint_links_still_dispatch(tmp_path):
    out = tmp_path / "batch"
    logs = out / "one/logs"
    logs.mkdir(parents=True)
    checkpoint = out / "one/stats.json"
    checkpoint.write_text("{}")
    (logs / "prep1.log").symlink_to(checkpoint)
    other = tmp_path / "stats.json"
    (logs / "fit_data.log").symlink_to(other)
    result = _batch(tmp_path, out, "one.tif")
    assert result.returncode != 0  # fit_data worker stub
    assert b"lasagna_fit_data.py" in other.read_bytes()
    assert checkpoint.read_text() == "{}"


def test_log_link_through_new_work_dir_cannot_overwrite_own_input(tmp_path):
    source = tmp_path / "one.tif"
    source.write_bytes(b"original")
    out = tmp_path / "batch"
    log = out / "one/logs/prep1.log"
    log.parent.mkdir(parents=True)
    # The worker creates work/ before opening the log.
    log.symlink_to("../work/../../../one.tif")
    result = _batch(tmp_path, out, source)
    assert result.returncode != 0
    assert source.read_bytes() == b"original"
    assert str(log) in result.stderr


@pytest.mark.parametrize("marker, stage", [
    ("stats.json", "fit_data"), ("complete", "unet_labels"),
    ("unet_labels/validity.tif", None),
])
def test_resume_ignores_unused_log_links(tmp_path, marker, stage):
    out = tmp_path / "batch"
    sample = out / "one"
    source = tmp_path / "one.tif"
    source.write_bytes(b"original")
    logs = sample / "logs"
    logs.mkdir(parents=True)
    if marker == "complete":
        _fit_outputs(sample)
        (logs / "fit_data.log").symlink_to(source)
    elif stage:
        (sample / marker).write_text("{}")
    else:
        (sample / marker).parent.mkdir()
        (sample / "stats.json").write_text('{"losses":')
        # Even a broken validity link goes through check-only, without logs.
        (sample / marker).symlink_to("missing")
    (logs / "prep1.log").symlink_to(source)
    if stage:
        (logs / f"{stage}.log").write_bytes(b"old diagnostic")
    result = _batch(tmp_path, out, source)
    assert result.returncode != 0  # worker stub fails
    assert source.read_bytes() == b"original"
    if stage:
        assert b"--input" in (logs / f"{stage}.log").read_bytes()
    else:
        assert "--check-only" in result.stdout


def test_existing_logs_can_be_reused_with_missing_input(tmp_path):
    out = tmp_path / "batch"
    log = out / "one/logs/prep1.log"
    log.parent.mkdir(parents=True)
    other = tmp_path / "diagnostic"
    log.symlink_to(other)
    source = tmp_path / "one.tif"
    for _ in range(2):
        other.write_bytes(b"old")
        result = _batch(tmp_path, out, source)
        assert result.returncode != 0  # prep1 intentionally fails
        assert other.read_bytes().split(b"\0")[2] == os.fsencode(source)
        source.write_bytes(b"retry")
