"""Check predict3d worker settings on a public PHerc0211 surface crop."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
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


def run(root, mode):
    src = Path("lasagna/preprocess_cos_omezarr.py")
    assert Path(prep.__file__).resolve() == src.resolve()
    print("SOURCE", mode, hashlib.sha256(src.read_bytes()).hexdigest())
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    gpu_pause.gpu_pause_context = lambda: None
    loads = []

    def load(*args, **kwargs):
        loads.append(True)
        return lambda tile: tile.expand(-1, 8, -1, -1, -1)

    prep.LasagnaCosPredict3DAdapter.load_model = load
    source = root / "source"
    if mode == "before":
        crop = read_crop(root)[:24, :24, :24].copy()
        assert np.count_nonzero(crop)
        torch.save({"patch_size": 12}, root / "stub.pt")
        writer = ZarrWriter.create(source, shape=crop.shape, chunks=(8,) * 3,
                                   dtype="uint8", compressor=None, skip_empty=False)
        writer[:] = crop
        np.testing.assert_array_equal(open_zarr(source, threads=1)[:], crop)

    for layout, filename in (("compact", "volume.zarr"), ("legacy", "volume.lasagna.json")):
        def invoke(dest, slots, prefetch):
            args = ["predict3d", "--input", str(source), "--base-ref", str(source),
                    "--output", str(dest / filename), "--output-format", layout,
                    "--unet-checkpoint", str(root / "stub.pt"), "--device", "cpu",
                    "--tile-size", "12", "--overlap", "0", "--border", "0",
                    "--cos-scaledown", "4", "--scaledown", "4",
                    "--ome-chunk", "4", "--input-io-threads", "1", "--input-cache-gib", "0",
                    "--slots-per-gpu", str(slots), "--prefetch-workers", str(prefetch),
                    "--flush-workers", "0", "--accumulator-workers", "0", "--levels", "5"]
            assert prep.cli_main(args) == 0

        for slots, prefetch in ((1, 0), (2, 1), (3, 2)):
            folder = root / f"{mode}-{layout}-{slots}-{prefetch}"
            invoke(folder, slots, prefetch)
            record = json.loads((folder / "inference.json").read_text())
            assert record["inference"]["tile_size"] == 12 and record["status"] == "completed"
            validate_portable_bundle(folder)
            volume = LasagnaVolume.load(folder / filename)
            n = 0
            for name in ("cos", "grad_mag", "nx", "ny"):
                group, idx = volume.channel_group(name)
                arr = open_zarr(volume.base_directory / group.zarr_path, threads=1)[:]
                arr = arr[idx] if arr.ndim == 4 else arr
                scale = 4
                assert arr.shape == (24 // scale,) * 3 and 2 ** group.scaledown == scale
                ref = root / f"{layout}-{slots}-{prefetch}-{name}.npy"
                if mode == "before":
                    np.save(ref, arr)
                else:
                    np.testing.assert_array_equal(arr, np.load(ref))
                n += arr.size
            print("VALID", mode, layout, slots, prefetch, n)

        control = root / f"{mode}-{layout}-2-1"
        for field, slots, prefetch, bound in (
            ("slots_per_gpu", 0, 1, "> 0"),
            ("slots_per_gpu", -1, 1, "> 0"),
            ("prefetch_workers", 2, -1, ">= 0"),
        ):
            for retry in (False, True):
                dest = root / f"{mode}-{layout}-{slots}-{prefetch}-{retry}"
                if retry:
                    shutil.copytree(control, dest)
                    validate_portable_bundle(dest)
                before = snapshot(dest)
                loads.clear()
                err = io.StringIO()
                flag = "--" + field.replace("_", "-")
                try:
                    with contextlib.redirect_stderr(err):
                        invoke(dest, slots, prefetch)
                except SystemExit as exc:
                    assert exc.code == 2 and f"{flag} must be {bound}" in err.getvalue()
                    outcome = "rejected"
                except ValueError as exc:
                    assert str(exc) == f"{field} must be {bound}"
                    outcome = "late"
                else:
                    raise AssertionError("invalid worker count accepted")
                after = snapshot(dest)
                changed = sum(before.get(k) != after.get(k) for k in before.keys() | after.keys())
                doc = dest / "inference.json"
                status = json.loads(doc.read_text())["status"] if doc.exists() else "absent"
                print("CASE", mode, layout, slots, prefetch, "retry" if retry else "fresh",
                      outcome, len(loads), status, len(before), len(after), changed)
                if mode == "before":
                    assert outcome == "late" and loads and status == "failed" and changed
                    if retry:
                        assert before[Path("inference.json")] != doc.read_bytes()
                else:
                    assert outcome == "rejected" and not loads and before == after
                    if retry:
                        assert status == "completed"
                        validate_portable_bundle(dest)
                    else:
                        assert not dest.exists()
    print("PASS", mode)


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])
