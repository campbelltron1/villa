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
