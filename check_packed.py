"""Check sparse prediction resumes using the CLI, a stub network and CPU stand-ins for GPU math."""
import ast
import hashlib
import json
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


def region(index):
    return tuple(slice(v * 8, v * 8 + 8) for v in index)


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


def run(root, mode, storage, layout, expected, omitted):
    source = root / storage
    output = "volume.zarr" if layout == "compact" else "volume.lasagna.json"
    fresh = mode in ("fresh", "repeat")
    bundle = root / (("fresh-" if fresh else "") + storage + "-" + layout)
    dest = bundle / output
    # Keep neural input fully stored. Only the external prediction layout varies.
    src = str(root / "dense")
    args = ["predict3d", "--input", src, "--base-ref", src, "--base-scale", "1",
            "--pred-dt", str(source), "--output", str(dest), "--output-format", layout,
            "--unet-checkpoint", str(root / "stub.pt"), "--tile-size", "16", "--overlap", "0",
            "--border", "0", "--cos-scaledown", "1", "--scaledown", "1", "--device", "cpu",
            "--ome-chunk", "8", "--input-io-threads", "1", "--input-cache-gib", "0",
            "--prefetch-workers", "1", "--flush-workers", "0", "--accumulator-workers", "0",
            "--levels", "4"]


    def read_channel():
        validate_portable_bundle(bundle)
        vol = LasagnaVolume.load(dest)
        group, idx = vol.channel_group("pred_dt")
        arr = open_zarr(vol.base_directory / group.zarr_path, threads=1)[:]
        return arr[idx] if arr.ndim == 4 else arr

    if mode in ("resume", "protected", "repeat"):
        original = snapshot(bundle)
        prior = read_channel()
    else:
        assert not dest.exists()
    staging = []

    def slab(**kw):
        assert kw["use_gpu"] and kw["scaledown"] == 1 and kw["ome_chunk"] == 8
        kw["read_workers"] = 1
        original_slab(**kw)
        assert not mp.active_children()
        path = Path(kw["output_omezarr_path"]) / kw["output_level_key"]
        staging.append(open_zarr(path, threads=1)[:])

    prep._compute_pred_dt_slab = slab
    try:
        code = prep.cli_main(args)
    except prep._PredDTIncompatible:
        assert mode == "protected" and layout == "compact"
        assert not staging and snapshot(bundle) == original
        np.testing.assert_array_equal(prior, read_channel())
        print("REFUSED", mode, storage, layout, len(original), "unchanged files")
        return
    assert (mode != "protected" or layout == "legacy") and code == 0
    actual = read_channel()
    assert len(staging) == 1
    if mode == "repeat":
        np.testing.assert_array_equal(prior, actual)
    if mode in ("fresh", "repeat") and layout == "compact":
        builder = json.loads((dest / ".zattrs").read_text())["pred_dt_builder"]
        assert builder["missing_chunks"] == "fill"
    diff = actual != expected
    print("RESULT", mode, storage, layout, "staging_errors", np.count_nonzero(staging[0] != expected),
          "published_errors", diff.sum(), "zeros", np.count_nonzero(actual == 0),
          "changed", np.count_nonzero(prior != actual) if mode in ("resume", "protected", "repeat") else "-")
    stale = np.where(omitted, 0, expected)
    np.testing.assert_array_equal(staging[0], stale if mode == "seed" else expected)
    np.testing.assert_array_equal(actual, stale if mode == "seed" or (
        mode == "resume" and layout == "compact") else expected)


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
    if mode == "seed":
        data = read_crop(root)
        torch.save({}, root / "stub.pt")
    else:
        data = open_zarr(root / "dense", threads=1)[:]
    expected = reference(data)
    assert expected.min() >= 80
    for storage in ("dense", "sparse"):
        source = root / storage
        if mode == "seed":
            writer = ZarrWriter.create(source, shape=data.shape, chunks=(8,)*3,
                                       dtype="uint8", compressor=None, skip_empty=storage == "sparse")
            writer[:] = data
        np.testing.assert_array_equal(open_zarr(source, threads=1)[:], data)
        stored = set(ZarrWriter.open(source).stored_chunks())
        omitted = np.zeros_like(data, dtype=bool)
        for idx in np.ndindex((4,)*3):
            assert (idx in stored) == (storage == "dense" or data[region(idx)].any())
            omitted[region(idx)] = idx not in stored
        print("INPUT", storage, len(stored), "of 64 chunks", omitted.sum(), "omitted voxels")
        for layout in ("compact", "legacy"):
            run(root, mode, storage, layout, expected, omitted)
    for layout, store in (("legacy", "volume_pred_dt.ome.zarr"), ("compact", "volume.zarr/sd1")):
        def read_pyramid(storage, level):
            prefix = "fresh-" if mode in ("fresh", "repeat") else ""
            bundle = root / (prefix + storage + "-" + layout)
            return open_zarr(bundle / store / str(level), threads=1)[:]

        diffs = [int(np.count_nonzero(read_pyramid("sparse", level) != read_pyramid("dense", level)))
                 for level in (1, 2, 3)]
        print("LEVELS", mode, layout, "dense vs sparse", diffs)
        if mode in ("fresh", "repeat") or (layout == "legacy" and mode != "seed"):
            assert not any(diffs)
    print("PASS", mode)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
