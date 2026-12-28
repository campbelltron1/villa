"""Check predict3d provenance on rejected PHerc0211 reruns."""
import hashlib
import os
from pathlib import Path
import sys
import json
from unittest.mock import patch
from urllib.request import urlopen

import numpy as np
import torch
from vc_reader.reader import open_zarr, ZarrWriter

import gpu_pause
import preprocess_cos_omezarr as prep
from lasagna.inference_provenance import validate_portable_bundle


ROOT = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0211/representations/predictions/surfaces/20250821151803-surface-20260413222639-surface-m7-L0-th0.2.zarr/0/"
PINS = {
    ".zarray": "e94ae5d7a63dfbf5923a0030f3d2fe969383995acf02ffb60f73e72959e6319f",
    "45/18/10": "7342d6af995a818f913f9f3f537304cb10e2ee66964296ecb8d1e0f6bba6e2fe",
}


def read_crop(root):
    for key, pin in PINS.items():
        if os.environ.get("PHERC0211_LEVEL"):
            data = (Path(os.environ["PHERC0211_LEVEL"]) / key).read_bytes()
        else:
            with urlopen(ROOT + key, timeout=20) as response:
                data = response.read(600000)
        assert hashlib.sha256(data).hexdigest() == pin
        file = root / "real" / key
        file.parent.mkdir(exist_ok=True, parents=True)
        file.write_bytes(data)
    crop = open_zarr(root / "real", threads=1)[8704:8736, 3584:3616, 2048:2080]
    assert crop.shape == (32,) * 3 and np.count_nonzero(crop) == 3476
    return crop


def snapshot(bundle):
    return {p.relative_to(bundle): p.read_bytes() for p in bundle.rglob("*") if p.is_file()}


def expect_error(args, kind, fragment):
    try:
        prep.cli_main(args)
    except kind as exc:
        assert fragment in str(exc), exc
    else:
        raise AssertionError("expected rejection")


def check(root, mode, layout, output):
    bundle = root / (mode + "-" + layout)
    dest = bundle / output
    record = bundle / "inference.json"
    args = ["predict3d", "--input", str(root / "input"), "--base-ref", str(root / "input"),
            "--base-scale", "1", "--output", str(dest), "--output-format", layout,
            "--unet-checkpoint", str(root / "stub.pt"), "--tile-size", "8", "--overlap", "0",
            "--border", "0", "--cos-scaledown", "2", "--scaledown", "2", "--device", "cpu",
            "--ome-chunk", "8", "--input-io-threads", "1", "--input-cache-gib", "0",
            "--prefetch-workers", "1", "--flush-workers", "0", "--accumulator-workers", "0",
            "--levels", "4"]
    bad = args.copy()
    bad[bad.index("--base-ref") + 1] = str(root / "group.zarr")
    expect_error(bad, ValueError, "got group")
    assert json.loads(record.read_bytes())["status"] == "failed"
    assert prep.cli_main(args) == 0
    validate_portable_bundle(bundle)
    original = snapshot(bundle)
    assert any(p.name.isdigit() for p in original)
    for cause in ("group", "interrupt"):
        if cause == "group":
            expect_error(bad, ValueError, "got group")
        else:
            with patch.object(prep, "InputLevel", side_effect=KeyboardInterrupt):
                expect_error(args, KeyboardInterrupt, "")
        current = snapshot(bundle)
        changed = {p for p in original.keys() | current.keys() if original.get(p) != current.get(p)}
        status = json.loads(record.read_bytes())["status"]
        print("REJECT", mode, layout, cause, "changed", len(changed), "of", len(original), status)
        if mode == "before":
            assert changed == {Path("inference.json")}
            assert status == ("failed" if cause == "group" else "interrupted")
            expect_invalid(bundle)
            record.write_bytes(original[Path("inference.json")])
        else:
            assert not changed
        validate_portable_bundle(bundle)
    with patch.object(prep, "_cleanup_predict3d_temp_files", side_effect=RuntimeError("after start")):
        expect_error(args, RuntimeError, "after start")
    info = json.loads(record.read_bytes())
    assert info["status"] == "failed" and info["error"] == "RuntimeError"
    print("FAILURE", mode, layout, "fresh and started failures recorded")


def expect_invalid(bundle):
    try:
        validate_portable_bundle(bundle)
    except ValueError as exc:
        assert "inference status" in str(exc)
    else:
        raise AssertionError("unexpectedly valid")


def main(root, mode):
    assert mode in ("before", "after")
    source_hash = hashlib.sha256(Path(prep.__file__).read_bytes()).hexdigest()
    print("SOURCE", mode, source_hash)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    gpu_pause.gpu_pause_context = lambda: None
    prep.LasagnaCosPredict3DAdapter.load_model = lambda *a, **kw: lambda tile: tile.expand(-1, 8, -1, -1, -1)
    data = read_crop(root)
    source = ZarrWriter.create(root / "input", shape=data.shape, chunks=(8,)*3,
                               dtype="uint8", compressor=None, skip_empty=False)
    source[:] = data
    torch.save({}, root / "stub.pt")
    from vc_reader.reader import create_group
    create_group(root / "group.zarr")
    np.testing.assert_array_equal(open_zarr(root / "input", threads=1)[:], data)
    check(root, mode, "compact", "volume.zarr")
    check(root, mode, "legacy", "volume.lasagna.json")
    print("PASS", mode)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
