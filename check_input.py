"""Exercise CPU predict3d on a known fourfold subsample of a public surface array."""
import hashlib
import json
import os
from pathlib import Path
import sys
from urllib.request import urlopen

import numpy as np
import torch
from vc_reader.reader import open_zarr, ZarrWriter

import gpu_pause
import preprocess_cos_omezarr as prep
from lasagna.inference_provenance import validate_portable_bundle
from lasagna.lasagna_volume import LasagnaVolume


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


def invoke(root, tag, depth, layout, *, control=False, crop=False):
    dest = root / f"{tag}-{depth}-{layout}" / ("volume.zarr" if layout == "compact" else "volume.lasagna.json")
    source = root / f"input-{depth}"
    ref = source if control else root / f"base-{depth}"
    args = ["predict3d", "--input", str(source), "--base-ref", str(ref),
            "--output", str(dest), "--output-format", layout,
            "--unet-checkpoint", str(root / "stub.pt"), "--tile-size", "8", "--overlap", "0",
            "--border", "0", "--cos-scaledown", "1", "--scaledown", "1", "--device", "cpu",
            "--ome-chunk", "4" if crop else "8", "--input-io-threads", "1", "--input-cache-gib", "0",
            "--prefetch-workers", "1", "--flush-workers", "0", "--accumulator-workers", "0",
            "--levels", "4"]
    if control:
        args += ["--base-scale", "2"]
    if crop:
        args += ["--crop", "16", "16", "0", "16", "16", str(depth)]
    assert prep.cli_main(args) == 0
    validate_portable_bundle(dest.parent)
    vol = LasagnaVolume.load(dest)
    info = json.loads((dest.parent / "inference.json").read_text())
    factor = info["source_scale"]["source_to_base_factor"]
    level = vol.channel_group("cos")[0].scaledown
    assert vol.grad_mag_factor == 1.0 / factor
    assert info["status"] == "completed"
    channels = []
    for name in ("cos", "grad_mag", "nx", "ny"):
        group, idx = vol.channel_group(name)
        assert group.scaledown == level
        arr = open_zarr(vol.base_directory / group.zarr_path, threads=1)[:]
        channels.append(arr[idx] if arr.ndim == 4 else arr)
    return factor, level, np.stack(channels)


def check(root, mode, depth, layout, expected_shape):
    ref = root / f"ref-{depth}.npy"
    if mode == "before":
        if layout == "compact":
            # Original planner with an explicit, unambiguous stride-four base.
            scale, level, expected = invoke(root, "reference", depth, layout, control=True)
            assert (scale, level) == (4, 2) and expected.shape == expected_shape
            assert np.all(expected)
            np.save(ref, expected)
        try:
            scale, level, old = invoke(root, mode, depth, layout)
        except ValueError as exc:
            assert depth == 5 and "packed publication requires one complete aligned chunk" in str(exc)
            print("REFUSED", layout, depth, exc)
            return
        assert scale == {1: 1, 5: 2, 6: 3, 8: 4}[depth]
        print("BEFORE", layout, depth, "factor", scale, "level", level, "zero", np.count_nonzero(old == 0), "of", old.size)
        if depth == 1:
            assert level == 0 and old.size == 4096 and np.count_nonzero(old == 0) == 3840
        return
    reference = np.load(ref)
    scale, level, result = invoke(root, mode, depth, layout)
    assert (scale, level) == (4, 2)
    np.testing.assert_array_equal(result, reference)
    print("EXACT", layout, depth, "values", result.size, hashlib.sha256(result.tobytes()).hexdigest()[:12])
    if depth == 5:
        scale, level, repeat = invoke(root, mode, depth, layout)
        np.testing.assert_array_equal(repeat, reference)
        print("RESUME", layout, depth, repeat.size)
        scale, level, partial = invoke(root, "crop", depth, layout, crop=True)
        target = np.zeros_like(reference)
        target[:, :, 4:, 4:] = reference[:, :, 4:, 4:]
        np.testing.assert_array_equal(partial, target)
        print("CROP", layout, depth, np.count_nonzero(partial), "of", partial.size)
    if depth in (1, 6, 8):
        bundle = root / f"before-{depth}-{layout}"
        before = snapshot(bundle)
        if depth == 8:
            scale, level, existing = invoke(root, "before", depth, layout)
            np.testing.assert_array_equal(existing, reference)
            print("COMPATIBLE", layout, depth, existing.size)
        else:
            try:
                invoke(root, "before", depth, layout)
            except ValueError as exc:
                assert "input scale" in str(exc), exc
            else:
                raise AssertionError("stale scale was accepted")
            assert before and before == snapshot(bundle)
            validate_portable_bundle(bundle)
            print("STALE", layout, depth, len(before), "files unchanged")


def main(root, mode):
    src = Path("lasagna/preprocess_cos_omezarr.py")
    assert Path(prep.__file__).resolve() == src.resolve()
    print("SOURCE", mode, hashlib.sha256(src.read_bytes()).hexdigest())
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    gpu_pause.gpu_pause_context = lambda: None
    prep.LasagnaCosPredict3DAdapter.load_model = lambda *a, **kw: lambda tile: tile.expand(-1, 8, -1, -1, -1)
    if mode == "before":
        data = read_crop(root)
        torch.save({}, root / "stub.pt")
    for depth in (1, 5, 6, 8):
        if mode == "before":
            base = data[:depth].copy()
            for kind, arr in (("base", base), ("input", base[::4, ::4, ::4].copy())):
                path = root / f"{kind}-{depth}"
                writer = ZarrWriter.create(path, shape=arr.shape, chunks=(8,) * 3,
                                           dtype="uint8", compressor=None, skip_empty=False)
                writer[:] = arr
                np.testing.assert_array_equal(open_zarr(path, threads=1)[:], arr)
        for layout in ("compact", "legacy"):
            check(root, mode, depth, layout, (4, (depth + 3) // 4, 8, 8))
    print("PASS", mode)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
