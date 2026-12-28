"""Check prediction grid coverage with a stub network and CPU stand-ins for GPU math."""
import ast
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


def check(root, mode, layout, case, prediction):
    coarse = case == "coarse"
    reduced = case == "reduced"
    cropped = case == "cropped"
    bundle = root / (case + "-" + layout)
    if mode == "fixed" and not coarse:
        bundle = root / ("fixed-" + bundle.name)
    dest = bundle / ("volume.zarr" if layout == "compact" else "volume.lasagna.json")
    neural = str(root / "neural")
    source = str(root / ("coarse" if reduced else case))
    args = ["predict3d", "--input", neural, "--base-ref", neural, "--base-scale", "1",
            "--pred-dt", source, "--output", str(dest), "--output-format", layout,
            "--unet-checkpoint", str(root / "stub.pt"), "--tile-size", "16", "--overlap", "0",
            "--border", "0", "--cos-scaledown", "2" if reduced else "1", "--scaledown", "1", "--device", "cpu",
            "--ome-chunk", "8", "--input-io-threads", "1", "--input-cache-gib", "0",
            "--prefetch-workers", "1", "--flush-workers", "0", "--accumulator-workers", "0",
            "--levels", "4"]
    if cropped:
        args += ["--crop", "16", "0", "0", "32", "64", "64"]
    before = snapshot(bundle)
    stages = []

    def slab(**kw):
        assert kw["use_gpu"] and kw["scaledown"] == 1 and kw["ome_chunk"] == 8
        kw["read_workers"] = 1
        original_slab(**kw)
        assert not mp.active_children()
        path = Path(kw["output_omezarr_path"]) / kw["output_level_key"]
        stages.append((len(set(ZarrWriter.open(path).stored_chunks())), open_zarr(path, threads=1)[:]))

    prep._compute_pred_dt_slab = slab
    if mode == "fixed" and coarse:
        assert before
        for destination in (dest, root / ("new-" + layout) / dest.name):
            target = destination.parent
            saved = snapshot(target)
            args[args.index("--output") + 1] = str(destination)
            try:
                prep.cli_main(args)
            except prep._PredDTIncompatible as exc:
                assert "pred-dt" in str(exc) and not stages and snapshot(target) == saved
                print("REFUSED", layout, len(saved), "unchanged files", exc)
            else:
                raise AssertionError("accepted a coarser grid")
        return
    assert not before and prep.cli_main(args) == 0
    assert len(stages) == 1
    count, stage = stages[0]
    validate_portable_bundle(bundle)
    vol = LasagnaVolume.load(dest)
    group, idx = vol.channel_group("pred_dt")
    path = vol.base_directory / group.zarr_path
    arr = open_zarr(path, threads=1)[:]
    actual = arr[idx] if arr.ndim == 4 else arr
    stored = len(set(ZarrWriter.open(path).stored_chunks()))
    zeros = int(np.count_nonzero(actual == 0))
    print("RESULT", mode, layout, case, "shape", actual.shape, "stage", count,
          "stored", stored, "zeros", zeros, "of", actual.size)
    size = 16 if reduced else 32
    assert stage.shape == actual.shape == (size,) * 3
    np.testing.assert_array_equal(actual, stage)
    expected = np.zeros_like(actual)
    if cropped:
        expected[:, :, 8:24] = reference(prediction)[:, :, 8:24]
    else:
        n = prediction.shape[0]
        expected[:n, :n, :n] = reference(prediction)
    np.testing.assert_array_equal(actual, expected)
    valid = int(np.count_nonzero(expected))
    assert count == valid // 512 and zeros == size**3 - valid
    assert stored == (64 if coarse and layout == "compact" else count)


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
    for case, a in (("neural", data), ("matched", data), ("coarse", data[::2, ::2, ::2].copy()),
                    ("cropped", data[:, :, :-1].copy())):
        path = root / case
        if mode == "before":
            writer = ZarrWriter.create(path, shape=a.shape, chunks=(8,)*3,
                                       dtype="uint8", compressor=None, skip_empty=False)
            writer[:] = a
        np.testing.assert_array_equal(open_zarr(path, threads=1)[:], a)
        count = len(set(ZarrWriter.open(path).stored_chunks()))
        assert count == np.prod([(n + 7) // 8 for n in a.shape])
        print("INPUT", case, a.shape, count, "chunks", np.count_nonzero(a), "foreground")
        if case == "neural":
            continue
        for layout in ("compact", "legacy"):
            check(root, mode, layout, case, a)
            if case == "coarse":
                check(root, mode, layout, "reduced", a)
    print("PASS", mode)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
