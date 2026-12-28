"""Check predict3d output factors on a public PHerc0211 surface crop."""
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
        torch.save({}, root / "stub.pt")
        writer = ZarrWriter.create(source, shape=crop.shape, chunks=(8,) * 3,
                                   dtype="uint8", compressor=None, skip_empty=False)
        writer[:] = crop
        np.testing.assert_array_equal(open_zarr(source, threads=1)[:], crop)

    for layout, filename in (("compact", "volume.zarr"), ("legacy", "volume.lasagna.json")):
        def invoke(dest, cos, normal):
            args = ["predict3d", "--input", str(source), "--base-ref", str(source),
                    "--output", str(dest / filename), "--output-format", layout,
                    "--unet-checkpoint", str(root / "stub.pt"), "--device", "cpu",
                    "--tile-size", "12", "--overlap", "0", "--border", "0",
                    "--cos-scaledown", str(cos), "--scaledown", str(normal),
                    "--ome-chunk", "4", "--input-io-threads", "1", "--input-cache-gib", "0",
                    "--prefetch-workers", "1", "--flush-workers", "0", "--accumulator-workers", "0",
                    "--levels", "5"]
            assert prep.cli_main(args) == 0

        for cos, normal in ((4, 4), (2, 4), (1, 2)):
            folder = root / f"{mode}-{layout}-{cos}-{normal}"
            invoke(folder, cos, normal)
            validate_portable_bundle(folder)
            volume = LasagnaVolume.load(folder / filename)
            n = 0
            for name in ("cos", "grad_mag", "nx", "ny"):
                group, idx = volume.channel_group(name)
                arr = open_zarr(volume.base_directory / group.zarr_path, threads=1)[:]
                arr = arr[idx] if arr.ndim == 4 else arr
                scale = cos if name == "cos" else normal
                assert arr.shape == (24 // scale,) * 3 and 2 ** group.scaledown == scale
                ref = root / f"{layout}-{cos}-{normal}-{name}.npy"
                if mode == "before":
                    np.save(ref, arr)
                else:
                    np.testing.assert_array_equal(arr, np.load(ref))
                n += arr.size
            print("VALID", mode, layout, cos, normal, n)

        control = root / f"{mode}-{layout}-4-4"
        for flag in ("--cos-scaledown", "--scaledown"):
            for value in (3, 6, 0, -2):
                factors = (value, 4) if flag == "--cos-scaledown" else (4, value)
                for retry in (False, True):
                    dest = root / f"{mode}-{layout}-{flag}-{value}-{retry}"
                    if retry:
                        shutil.copytree(control, dest)
                        validate_portable_bundle(dest)
                    before = snapshot(dest)
                    loads.clear()
                    err = io.StringIO()
                    try:
                        with contextlib.redirect_stderr(err):
                            invoke(dest, *factors)
                        outcome = "accepted"
                    except SystemExit as exc:
                        assert exc.code == 2 and flag in err.getvalue() and "power of" in err.getvalue()
                        outcome = "rejected"
                    except KeyError as exc:
                        assert mode == "before" and layout == "legacy" and retry and value <= 0
                        outcome = "missing_level"
                    except (ValueError, RuntimeError) as exc:
                        outcome = str(exc).replace(" ", "_")[:68]
                    after = snapshot(dest)
                    changed = sum(before.get(k) != after.get(k) for k in before.keys() | after.keys())
                    doc = dest / "inference.json"
                    status = json.loads(doc.read_text())["status"] if doc.exists() else "absent"
                    print("CASE", mode, layout, flag, value, "retry" if retry else "fresh",
                          outcome, len(loads), status, len(before), len(after), changed)
                    if mode == "before":
                        if retry:
                            assert status == "failed" and changed and before[Path("inference.json")] != doc.read_bytes()
                        elif value > 0:
                            assert status == "failed" and loads and changed and "power_of_2" in outcome
                        else:
                            assert status == "completed" and outcome == "accepted"
                            field, channel = ("cos", "cos") if flag == "--cos-scaledown" else ("normal", "nx")
                            inference = json.loads(doc.read_text())["inference"]
                            assert inference[field + "_scaledown_factor_from_input"] == value
                            volume = LasagnaVolume.load(dest / filename)
                            group, _ = volume.channel_group(channel)
                            assert group.scaledown == 0
                            array = open_zarr(volume.base_directory / group.zarr_path, threads=1)
                            assert tuple(array.shape[-3:]) == crop.shape
                    else:
                        assert outcome == "rejected" and not loads and not changed
                        if retry:
                            assert status == "completed"
                            validate_portable_bundle(dest)
                        else:
                            assert not dest.exists()
    print("PASS", mode)


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])
