"""Check shallow prediction levels with a stub network and CPU stand-ins for GPU math."""
import ast
import json
import hashlib
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from urllib.request import urlopen

import numpy as np
from vc_reader.reader import open_zarr, ZarrWriter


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


def reference(crop):
    mask = crop > 0
    result = np.empty_like(crop)
    for sel, zero, sign in [(mask, 127, 1), (~mask, 128, -1)]:
        if not sel.any():
            continue
        if sel.all():
            result[:] = zero + sign * 48
            continue
        dist, _ = cKDTree(np.argwhere(~sel)).query(np.argwhere(sel), workers=1)
        result[sel] = zero + sign * np.rint(dist).clip(1, 48)
    return result


class Stream:
    def __init__(self, **kw):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def record(self):
        pass

    def wait_event(self, *args):
        pass

    def synchronize(self):
        pass


class Array(np.ndarray):
    def get(self, out):
        out[:] = self


cp = SimpleNamespace(
    cuda=SimpleNamespace(
        Stream=Stream,
        Device=lambda: SimpleNamespace(mem_info=(free_bytes, 0)),
        get_current_stream=Stream,
    ),
    round=np.round,
    clip=np.clip,
    uint8=np.uint8,
    where=lambda *a: np.where(*a).view(Array),
    asarray=np.copy,
    asnumpy=np.asarray,
    get_default_memory_pool=lambda: SimpleNamespace(free_all_blocks=lambda: None),
)

# Keep the spawned workers light. Use the actual reader and writer definitions
# for this checkout without importing Torch or the inference model in children.
def load(path, names):
    nodes = [n for n in ast.parse(path.read_bytes()).body
             if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(nodes) == len(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), globals())


src = Path("lasagna/preprocess_cos_omezarr.py")
load(src, {"_edt_reader_proc", "_edt_writer_proc"})
load(Path("lasagna/omezarr_pyramid.py"), {"invalidate_coarser_chunks"})
free_bytes = 2 * 28 * (8 + 2 * 48)**3


def check(root, mode, layout, depth, prediction):
    neural = str(root / f"neural-{depth}")
    source = str(root / f"pred-{depth}")
    dest_name = "volume.zarr" if layout == "compact" else "volume.lasagna.json"
    args = ["predict3d", "--input", neural, "--base-ref", neural,
            "--pred-dt", source, "--output", "", "--output-format", layout,
            "--unet-checkpoint", str(root / "stub.pt"), "--tile-size", "16", "--overlap", "0",
            "--border", "0", "--cos-scaledown", "4", "--scaledown", "4", "--device", "cpu",
            "--ome-chunk", "8", "--input-io-threads", "1", "--input-cache-gib", "0",
            "--prefetch-workers", "1", "--flush-workers", "0", "--accumulator-workers", "0",
            "--levels", "4"]
    stages = []
    markers = []

    def slab(**kw):
        assert kw["use_gpu"] and kw["scaledown"] == 1 and kw["ome_chunk"] == 8
        kw["read_workers"] = 1
        original_slab(**kw)
        assert not mp.active_children()
        path = Path(kw["output_omezarr_path"]) / kw["output_level_key"]
        stages.append(open_zarr(path, threads=1)[:])
        markers.append(json.loads((path.parent / ".zattrs").read_text())["pred_dt_builder"])

    prep._compute_pred_dt_slab = slab
    prior = root / f"before-{depth}-{layout}"
    if mode == "fixed" and depth == 6:
        # The old mapping used stride 3 but recorded the same integer ratio of 1.
        saved = snapshot(prior)
        assert saved
        args[args.index("--output") + 1] = str(prior / dest_name)
        try:
            prep.cli_main(args)
        except prep._PredDTIncompatible as exc:
            assert "incompatible pred_dt" in str(exc) and not stages and snapshot(prior) == saved
            print("STALE", layout, depth, len(saved), "unchanged files")
        else:
            raise AssertionError("resumed with a different stride")
    bundle = root / f"{mode}-{depth}-{layout}"
    dest = bundle / dest_name
    args[args.index("--output") + 1] = str(dest)
    assert not bundle.exists()
    if mode == "before" and depth in (1, 5):
        try:
            prep.cli_main(args)
        except prep._PredDTIncompatible as exc:
            assert "cannot cover" in str(exc) and not stages and not snapshot(bundle)
            print("REFUSED", layout, depth, exc)
        else:
            raise AssertionError("expected a false rejection")
        return
    assert prep.cli_main(args) == 0
    assert len(stages) == 1
    validate_portable_bundle(bundle)
    vol = LasagnaVolume.load(dest)
    group, idx = vol.channel_group("pred_dt")
    path = vol.base_directory / group.zarr_path
    arr = open_zarr(path, threads=1)[:]
    actual = arr[idx] if arr.ndim == 4 else arr
    expected = reference(prediction)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(stages[0], expected)
    markers.append(json.loads(((dest if layout == "compact" else path.parent) / ".zattrs").read_text())["pred_dt_builder"])
    assert len(markers) == 2
    corrected = mode == "fixed" and depth < 7
    for marker in markers:
        assert marker["scale"] == 1 and marker["level"] == 2
        assert marker.get("pred_sd") == (4 if corrected else None)
    print("RESULT", mode, layout, depth, actual.shape, actual.size, "exact", "stage+final")
    if mode == "fixed" and depth == 5:
        assert prep.cli_main(args) == 0
        validate_portable_bundle(bundle)
        resumed = open_zarr(path, threads=1)[:]
        np.testing.assert_array_equal(resumed, arr)
        print("RESUME", layout, depth, "unchanged array")


def main(root, mode):
    global prep, original_slab, LasagnaVolume, validate_portable_bundle, cKDTree
    import torch
    import gpu_pause
    import preprocess_cos_omezarr as prep
    from scipy import ndimage
    from scipy.spatial import cKDTree
    from lasagna.inference_provenance import validate_portable_bundle
    from lasagna.lasagna_volume import LasagnaVolume

    assert Path(prep.__file__).resolve() == src.resolve()
    print("SOURCE", mode, hashlib.sha256(src.read_bytes()).hexdigest())
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    gpu_pause.gpu_pause_context = lambda: None
    prep.LasagnaCosPredict3DAdapter.load_model = lambda *a, **kw: lambda tile: tile.expand(-1, 8, -1, -1, -1)
    prep._pred_dt_gpu = lambda device: True
    prep._HAS_CUPY, prep.cp, prep.cnd = True, cp, ndimage
    prep._edt_reader_proc, prep._edt_writer_proc = _edt_reader_proc, _edt_writer_proc
    original_slab = prep._compute_pred_dt_slab
    data = read_crop(root)
    if mode == "before":
        torch.save({}, root / "stub.pt")
    for depth in (1, 5, 6, 8):
        neural = data[:depth].copy()
        prediction = neural[::4, ::4, ::4].copy()
        for case, a in (("neural", neural), ("pred", prediction)):
            path = root / f"{case}-{depth}"
            if mode == "before":
                writer = ZarrWriter.create(path, shape=a.shape, chunks=(8,)*3,
                                           dtype="uint8", compressor=None, skip_empty=False)
                writer[:] = a
            np.testing.assert_array_equal(open_zarr(path, threads=1)[:], a)
            count = len(set(ZarrWriter.open(path).stored_chunks()))
            assert count == np.prod([(n + 7) // 8 for n in a.shape])
            print("INPUT", case, a.shape, count, "chunks", np.count_nonzero(a), "foreground")
        for layout in ("compact", "legacy"):
            check(root, mode, layout, depth, prediction)
    print("PASS", mode)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
