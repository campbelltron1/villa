"""Exercise predict3d's CPU tiling and packed output on a public PHerc0211 cutout."""
import hashlib
import os
from pathlib import Path
import sys
from urllib.request import urlopen

import numpy as np
import torch
from vc_reader.reader import open_zarr, ZarrWriter

import gpu_pause
import preprocess_cos_omezarr as prep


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


def run(root, name, crop):
    dest = root / name / "volume.zarr"
    args = ["predict3d", "--input", str(root / "input"), "--base-ref", str(root / "input"),
            "--base-scale", "1", "--output", str(dest), "--unet-checkpoint", str(root / "stub.pt"),
            "--tile-size", "8", "--overlap", "0", "--border", "0",
            "--cos-scaledown", "2", "--scaledown", "2", "--device", "cpu",
            "--ome-chunk", "8", "--input-io-threads", "1", "--input-cache-gib", "0",
            "--prefetch-workers", "1", "--flush-workers", "0", "--accumulator-workers", "0",
            "--levels", "4"]
    if crop is not None:
        args += ["--crop", *map(str, crop)]
    assert prep.cli_main(args) == 0
    packed = dest / "sd2" / "2"
    chunks = set(ZarrWriter.open(packed).stored_chunks())
    actual = open_zarr(packed, threads=1)[:]
    assert actual.shape == (4, 16, 16, 16), actual.shape
    print("OUTPUT", name, len(chunks), "chunks", np.count_nonzero(actual), "nonzero")
    return chunks, actual


def check(root, name, crop, reference, expected, *, old=False):
    chunks, actual = run(root, name, crop)
    target = np.zeros_like(reference)
    for _, z, y, x in expected:
        slab = np.s_[:, 8*z:8*z+8, 8*y:8*y+8, 8*x:8*x+8]
        target[slab] = reference[slab]
    wrong = int(np.count_nonzero(target != actual))
    print("CHECK", name, "chunks", len(chunks), "of", len(expected), "wrong", wrong,
          "of", len(expected)*4*8**3, flush=True)
    if old:
        assert chunks == {(0, 0, 0, 0)} and wrong == (len(expected)-1)*4*8**3
        np.testing.assert_array_equal(actual[:, :8, :8, :8], target[:, :8, :8, :8])
        assert np.all(actual[actual != target] == 0)
    else:
        assert chunks == expected
        np.testing.assert_array_equal(actual, target)


def main(root, mode):
    assert mode in ("before", "after")
    old = mode == "before"
    source_hash = hashlib.sha256(Path(prep.__file__).read_bytes()).hexdigest()
    assert source_hash == {"before": "128815f8361e5a562fb24ab17774ff9f8285fb4500997a8bdf945b89cd1eb8c8", "after": "ca0f0e1e840a33649ab45fce38614028f9414137f0435cd878d780d130cb5a48"}[mode]
    print("SOURCE", mode, source_hash)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    gpu_pause.gpu_pause_context = lambda: None
    # Use the real adapter with eight deterministic logits per input voxel.
    prep.LasagnaCosPredict3DAdapter.load_model = lambda *a, **kw: lambda tile: tile.expand(-1, 8, -1, -1, -1)
    data = read_crop(root)
    if old:
        source = ZarrWriter.create(root / "input", shape=data.shape, chunks=(8,)*3,
                                   dtype="uint8", compressor=None, skip_empty=False)
        source[:] = data
        torch.save({}, root / "stub.pt")
    np.testing.assert_array_equal(open_zarr(root / "input", threads=1)[:], data)
    all_chunks, reference = run(root, mode + "-full", None)
    assert len(all_chunks) == 8 and np.all(reference) and np.ptp(reference[0]) > 0
    if old:
        np.save(root / "reference.npy", reference)
    else:
        np.testing.assert_array_equal(np.load(root / "reference.npy"), reference)
    pair = {(0, 0, 0, 0), (0, 0, 0, 1)}
    check(root, mode + "-aligned", (32, 0, 0, 1, 1, 1), reference, {(0, 0, 0, 1)})
    for name, crop, indices in [
        ("cross", (31, 0, 0, 2, 1, 1), pair),
        ("odd", (0, 0, 0, 33, 1, 1), pair),
        ("xyz", (31, 31, 31, 2, 2, 2), all_chunks),
    ]:
        check(root, mode + "-" + name, crop, reference, indices, old=old)
        if not old:
            check(root, "before-" + name, crop, reference, indices)
            def pyramid(tag):
                path = root / (tag + "-" + name) / "volume.zarr" / "sd2" / "3"
                return open_zarr(path, threads=1)[:]
            np.testing.assert_array_equal(pyramid("before"), pyramid("after"))
            print("PYRAMID", name, "matches fresh output")

    if not old:
        bundle = root / "after-cross"

        def snapshot():
            return {f: f.read_bytes() for f in bundle.rglob("*") if f.is_file()}

        before = snapshot()
        for x, width in [(1, 0), (1, -1), (64, 1), (-3, 3)]:
            try:
                run(root, "after-cross", (x, 0, 0, width, 1, 1))
            except ValueError as error:
                assert "empty crop" in str(error)
            else:
                raise AssertionError("expected an empty crop")
            assert snapshot() == before
            print("REFUSED", x, width, "bundle unchanged")

    print("PASS", mode)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
