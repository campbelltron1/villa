"""Exercise predict3d pause and reader lifetimes on a public PHerc0211 crop."""
import hashlib
from contextlib import ExitStack
import os
from pathlib import Path
import sys
from unittest.mock import patch
from urllib.request import urlopen

import numpy as np
import torch
from vc_reader.reader import open_zarr, ZarrWriter

import gpu_pause
import preprocess_cos_omezarr as prep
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


class Expand(torch.nn.Module):
    def forward(self, tile):
        return tile.expand(-1, 8, -1, -1, -1)


def compare_output(root, mode, layout, owner, path):
    volume = LasagnaVolume.load(path)
    count = 0
    for name in ("cos", "grad_mag", "nx", "ny"):
        group, idx = volume.channel_group(name)
        arr = open_zarr(volume.base_directory / group.zarr_path, threads=1)[:]
        if arr.ndim == 4:
            arr = arr[idx]
        assert arr.shape == (6, 6, 6)
        reference = root / f"{layout}-{owner}-{name}.npy"
        if mode == "before":
            np.save(reference, arr)
        else:
            previous = np.load(reference)
            assert previous.dtype == arr.dtype
            np.testing.assert_array_equal(previous, arr)
        count += arr.size
    print("VALID", mode, layout, owner, count)


def exercise(root, mode, layout, owner, phase):
    from lasagna.compact_zarr import CompactOutputAdapter

    owned = owner == "owned"
    source = root / "source"
    name = "volume.zarr" if layout == "compact" else "volume.lasagna.json"
    output = root / f"{mode}-{layout}-{owner}-{phase}" / name
    fault = KeyboardInterrupt() if phase == "calibrate" else RuntimeError(phase)
    events = []

    class Pause:
        def __enter__(self):
            events.append("enter")
            if phase == "enter":
                raise fault
            return self

        def __exit__(self, typ, exc, tb):
            if phase == "ok":
                assert typ is exc is tb is None
            else:
                assert exc is fault and typ is type(fault) and tb is not None
            events.append("exit")

    with prep.InputLevel(str(source), threads=1, memory_cache=0) as level, ExitStack() as stack:
        def replace(obj, key, **kwargs):
            return stack.enter_context(patch.object(obj, key, **kwargs))

        def fail():
            events.append(phase)
            raise fault

        close_level = level.close

        def close():
            events.append("close")
            close_level()
            if phase == "close":
                raise fault

        replace(level, "close", new=close)
        factory = replace(prep, "InputLevel", return_value=level)
        replace(gpu_pause, "gpu_pause_context", new=Pause)
        replace(prep.LasagnaCosPredict3DAdapter, "load_model", return_value=Expand(),
                side_effect=fault if phase == "load" else None)
        if phase == "calibrate":
            replace(prep, "_calibrate_instance_norm", side_effect=fault)
        if phase == "distance":
            replace(prep, "_compute_pred_dt_slab", side_effect=lambda **kwargs: fail())
        if phase == "tiles":
            replace(prep, "run_tiled_inference_3d", side_effect=fault)
        if phase == "pyramid":
            if layout == "legacy":
                replace(prep, "build_product_omezarr_pyramids", side_effect=lambda **kwargs: fail())
            else:
                replace(CompactOutputAdapter, "build_pyramids", side_effect=lambda **kwargs: fail())
        try:
            prep.run_preprocess_3d(
                input_path=str(source), base_ref=str(source), output_path=str(output),
                input_level=None if owned else level, output_format=layout,
                unet3d_checkpoint="unused.pt", device="cpu", crop_xyzwhd=None, tile_size=12,
                overlap=0, border=0, calibrate_norm=phase == "calibrate",
                pred_dt_path=str(source) if phase == "distance" else None,
                cos_scaledown=4, scaledown=4, input_io_threads=1, input_cache_gib=0,
                prefetch_workers=1, flush_workers=0, accumulator_workers=0, ome_chunk=4, n_levels=5,
            )
        except BaseException as caught:
            if caught is not fault:
                raise
            assert phase != "ok"
        else:
            assert phase == "ok"
        assert factory.call_count == int(owned)
        exits, closes = events.count("exit"), events.count("close")
        print("CASE", mode, layout, owner, phase, events.count("enter"), exits, closes)
        assert events.count("enter") == 1
        assert exits == int(phase != "enter")
        assert closes == int(owned)
        if exits:
            assert events[-1] == "exit"
        if not owned:
            np.testing.assert_array_equal(level.reader[:], np.load(root / "crop.npy"))
        if phase in ("pyramid", "distance"):
            assert phase in events
            early_close = owned and (phase == "pyramid" or layout == "legacy")
            assert ("close" in events[:events.index(phase)]) == early_close
        if phase == "ok":
            compare_output(root, mode, layout, owner, output)


def setup_failure(root, mode, layout, owner, phase):
    from lasagna.compact_zarr import CompactOutputAdapter

    owned = owner == "owned"
    source = root / "source"
    name = "volume.zarr" if layout == "compact" else "volume.lasagna.json"
    output = root / f"{mode}-{layout}-{owner}-{phase}" / name
    fault = KeyboardInterrupt(phase) if phase == "callback" else OSError(phase)
    with prep.InputLevel(str(source), threads=1, memory_cache=0) as level, ExitStack() as stack:
        def replace(obj, key, **kwargs):
            return stack.enter_context(patch.object(obj, key, **kwargs))

        close = replace(level, "close", wraps=level.close)
        factory = replace(prep, "InputLevel", return_value=level)
        pause = replace(gpu_pause, "gpu_pause_context", side_effect=AssertionError("early pause"))
        if phase == "prepare":
            if layout == "compact":
                replace(CompactOutputAdapter, "prepare", side_effect=fault)
            else:
                replace(prep, "create_product_omezarr_groups", side_effect=fault)

        def output_start():
            if phase == "callback":
                raise fault

        try:
            prep.run_preprocess_3d(
                input_path=str(source), base_ref=str(source), output_path=str(output),
                input_level=None if owned else level, output_format=layout, on_output_start=output_start,
                unet3d_checkpoint="unused.pt", device="not-a-device" if phase == "device" else "cpu",
                crop_xyzwhd=(100, 100, 100, 2, 2, 2) if phase == "crop" else None,
                tile_size=12, overlap=0, border=0, cos_scaledown=4, scaledown=4, input_io_threads=1,
                input_cache_gib=0, prefetch_workers=1, flush_workers=0, accumulator_workers=0,
                ome_chunk=4, n_levels=5,
            )
        except BaseException as exc:
            if phase == "crop":
                assert isinstance(exc, ValueError) and "empty crop" in str(exc)
            elif phase == "device":
                assert isinstance(exc, (ValueError, RuntimeError)) and "not-a-device" in str(exc)
            else:
                assert exc is fault
        else:
            raise AssertionError(phase)
        assert not pause.called
        assert factory.call_count == int(owned)
        assert close.call_count == int(owned and mode == "fixed")
        if not owned:
            np.testing.assert_array_equal(level.reader[:], np.load(root / "crop.npy"))
        print("EARLY", mode, layout, owner, phase, factory.call_count, close.call_count, pause.call_count)


def main(root, mode):
    assert mode in ("before", "fixed") and __debug__
    src = Path("lasagna/preprocess_cos_omezarr.py")
    assert Path(prep.__file__).resolve() == src.resolve()
    print("SOURCE", mode, hashlib.sha256(src.read_bytes()).hexdigest())
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if mode == "before":
        crop = read_crop(root)[:24, :24, :24].copy()
        assert np.count_nonzero(crop)
        np.save(root / "crop.npy", crop)
        writer = ZarrWriter.create(root / "source", shape=crop.shape, chunks=(8,) * 3,
                                   dtype="uint8", compressor=None, skip_empty=False)
        writer[:] = crop
        np.testing.assert_array_equal(open_zarr(root / "source", threads=1)[:], crop)
    for layout in ("compact", "legacy"):
        for owner in ("owned", "borrowed"):
            for phase in ("crop", "device", "callback", "prepare"):
                setup_failure(root, mode, layout, owner, phase)
            for phase in ("enter", "load", "calibrate", "distance", "tiles", "close", "pyramid", "ok"):
                if phase == "close" and owner == "borrowed":
                    continue
                exercise(root, mode, layout, owner, phase)
    print("PASS", mode)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
