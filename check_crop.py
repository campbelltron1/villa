"""PHerc0211 predict3d crop replay. Run from the root of a pinned Villa checkout."""
import ast
import hashlib
import itertools
import math
import multiprocessing as mp
import os
from pathlib import Path
import cv2
import signal
import sys
import time
from types import SimpleNamespace
from typing import Mapping, Any
from urllib.request import urlopen

import numpy as np
from vc_reader.reader import open_zarr, ZarrWriter

ROOT = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0211/representations/predictions/surfaces/20250821151803-surface-20260413222639-surface-m7-L0-th0.2.zarr/0/"
PINS = {
    ".zarray": "e94ae5d7a63dfbf5923a0030f3d2fe969383995acf02ffb60f73e72959e6319f",
    "45/18/10": "7342d6af995a818f913f9f3f537304cb10e2ee66964296ecb8d1e0f6bba6e2fe",
}
dst = Path("lasagna")
src = dst / "preprocess_cos_omezarr.py"
digest = hashlib.sha256(src.read_bytes()).hexdigest()


before = "c66c12a0dd694143fc6918cfe96ec8fee879208914ee34e59673d9c69c4fafec"
after = "59635dbf4b964b5d8ca6a02101362db5e10f4bf4fdff6165709b3fa6d2324cdb"
assert digest in (before, after), digest
assert hashlib.sha256((dst / "pred_dt_encode.py").read_bytes()).hexdigest() == (
    "620768889419220cb9790d911edba64bec525cebf658547d643d36cc25eef079")
sys.path.insert(0, str(dst.resolve()))
from pred_dt_encode import encode_pred_dt


# Load just the relevant functions, unchanged, to keep CUDA and model
# dependencies out of the worker processes.
def load(src, names):
    module = ast.parse(src.read_bytes())
    funcs = [
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name in names.split()
    ]
    assert len(funcs) == len(names.split()), names
    exec(compile(ast.Module(body=funcs, type_ignores=[]), str(src), "exec"), globals())


load(
    dst / "tiled_predict3d.py",
    "_omezarr_level_shape _iter_chunk_origins_for_region _format_eta _eta_from_processed_rate _predict3d_tile_eta _predict3d_finalized_status _predict3d_overall_eta",
)
load(dst / "omezarr_pyramid.py", "invalidate_coarser_chunks")
load(src, "_edt_reader_proc _edt_writer_proc _compute_pred_dt_slab _finish_edt_writers "
          "_ds_end _downsample_pred_dt _cpu_pred_dt_block _cpu_pred_dt_slab")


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


_HAS_CUPY = True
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
if __name__ == "__main__":
    import preprocess_cos_omezarr as prep
    import gpu_pause
    import torch
    import edt as edt_mod
    from scipy import ndimage as cnd
    from scipy.spatial import cKDTree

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


def area(crop, scale):
    # Independent cell boundaries and rounding. OpenCV's uint8 2x2
    # fast path rounds half up. Other areas use round to nearest even.
    codes = reference(crop)
    shape = tuple((n + scale - 1) // scale for n in crop.shape)
    output = np.empty(shape, np.uint8)
    for i, j, k in np.ndindex(shape):
        cell = codes[i*scale, j*scale:(j+1)*scale, k*scale:(k+1)*scale]
        total = int(cell.sum())
        output[i, j, k] = ((total + 2)//4 if cell.shape == (2, 2)
                           else round(total/cell.size))
    return output


def replay(root, volume, name, base, crop, start, stop, *, scale=2, input_sd=1):
    # Base is geometry only. The actual values come from the public prediction.
    pred_shape = tuple((n+1)//2 for n in base)
    data = volume[tuple(slice(n) for n in pred_shape)]
    print("INPUT", name, "base", base, "pred", data.shape, "nonzero", np.count_nonzero(data),
          "crop", crop, "scale", scale, "input_sd", input_sd)
    chunk = 8
    for key, shape in [("base", base), ("pred", pred_shape)]:
        path = root / key
        if digest == before:
            w = ZarrWriter.create(path, shape=shape, chunks=(chunk,)*3,
                                  dtype="uint8", compressor=None, skip_empty=False)
            if key == "pred":
                w[:] = data
        reader = open_zarr(path, threads=1)
        assert tuple(reader.shape) == shape
        if key == "pred":
            np.testing.assert_array_equal(reader[:], data)

    level = int(math.log2(2*scale))
    region = tuple(slice(a,b) for a,b in zip(start,stop))
    expected = area(data, scale)
    assert expected.shape == _omezarr_level_shape(base, level)
    target = np.zeros_like(expected)
    target[region] = expected[region]
    origins = list(itertools.product(*(range(a,b,chunk) for a,b in zip(start,stop))))
    indices = {tuple(v//chunk for v in pos) for pos in origins}
    for backend in ("cpu", "gpu"):
        gpu = backend == "gpu"
        directory = root / (backend if digest == before else backend + "-fixed")
        directory.mkdir()
        dest = directory / "out.zarr"
        seen = {}

        def slab(**kw):
            assert kw["use_gpu"] == gpu and kw["scaledown"] == scale
            assert tuple(kw[f"out_{a}0"] for a in "zyx") == start
            assert tuple(kw[f"pred_{a}0"] for a in "zyx") == tuple(n*scale for n in start)
            seen["stop"] = tuple(kw[f"pred_{a}1"] for a in "zyx")
            _compute_pred_dt_slab(**kw, read_workers=1)
            assert not mp.active_children()
            staging = Path(kw["output_omezarr_path"]) / str(level)
            seen["saved"] = set(ZarrWriter.open(staging).stored_chunks())
            seen["values"] = open_zarr(staging, threads=1)[:]

        def publish(*args, output_adapter, products, output_regions_zyx, **kwargs):
            # Stub the network, not the packed writer. Supply nonzero placeholders
            # only for model channels. The adapter itself reads pred_dt from staging.
            assert all(output_regions_zyx[p.name] == (*start, *stop) for p in products)
            names = [c.name for p in output_adapter.by_level[level] for c in p.channels]
            seen["channel"] = names.index("pred_dt")
            for pos in origins:
                if output_adapter.product_chunk_complete(products[0], chunk_origin_zyx=pos):
                    continue
                size = tuple(min(chunk,n-o) for o,n in zip(pos,target.shape))
                items = [(p, {c.name: np.ones(size, np.uint8) for c in p.channels}) for p in products]
                output_adapter.write_products_chunk(items, chunk_origin_zyx=pos)

        prep._compute_pred_dt_slab = slab
        prep.run_tiled_inference_3d = publish
        prep._pred_dt_gpu = lambda device: gpu
        sd = str(2*scale//input_sd)
        args = ["predict3d", "--input", str(root / ("base" if input_sd == 1 else "pred")),
                "--base-ref", str(root / "base"), "--pred-dt", str(root / "pred"),
                "--output", str(dest), "--unet-checkpoint", str(root.parent / "stub.pt"),
                "--tile-size", "8", "--overlap", "0", "--border", "0",
                "--cos-scaledown", sd, "--scaledown", sd, "--device", "cpu",
                "--ome-chunk", str(chunk), "--input-io-threads", "1", "--input-cache-gib", "0"]
        at_risk = gpu and name in {"thin", "last", "unit"}
        if digest == after and at_risk:
            # Same prediction path, fresh process. Old packed data can survive a
            # retry because every packed chunk exists even with no staged data.
            previous = root / backend / "out.zarr"
            before_retry = {p: p.read_bytes() for p in previous.parent.rglob("*") if p.is_file()}
            assert previous / ".zattrs" in before_retry
            retry = list(args)
            retry[retry.index("--output")+1] = str(previous)
            try:
                prep.cli_main(retry)  # deliberately omit --crop
            except prep._PredDTIncompatible as exc:
                assert "incompatible pred_dt" in str(exc)
            else:
                raise AssertionError("stale packed store accepted")
            assert not seen
            assert before_retry == {p: p.read_bytes() for p in previous.parent.rglob("*") if p.is_file()}
            print("REFUSED", name, "old packed store unchanged")
        if crop is not None:
            args += ["--crop", *map(str, crop)]
        old = digest == before and gpu
        try:
            assert prep.cli_main(args) == 0
        except ValueError as e:
            assert old and name in {"explicit", "corner"} and "pred_y1=30 not aligned to 16" in str(e)
            print("CHECK", name, backend, "stop", seen["stop"], "error", str(e))
            continue
        packed = dest / f"sd{level}" / str(level)
        assert set(ZarrWriter.open(packed).stored_chunks()) == {(0,*i) for i in indices}
        actual = open_zarr(packed, threads=1)[:][seen["channel"]]
        assert not np.any(actual[target == 0])
        np.testing.assert_array_equal(actual, seen["values"])
        wrong = int(np.count_nonzero(target != actual))
        print("CHECK", name, backend, "stop", seen["stop"], "staged", len(seen["saved"]),
              "packed", len(indices), "values", target[region].size, "wrong", wrong)
        if old and at_risk:
            assert seen["saved"] < indices and wrong > 0
            assert np.count_nonzero(actual[region] == 0) == wrong
        else:
            assert seen["saved"] == indices
            assert seen["stop"] == tuple(min(n*scale,m) for n,m in zip(stop,pred_shape))
            np.testing.assert_array_equal(actual, target)
        if at_risk:
            assert prep.cli_main(args) == 0
            np.testing.assert_array_equal(open_zarr(packed, threads=1)[:][seen["channel"]], actual)
            print("RESUME", name, "wrong", wrong)


def check(root):
    global free_bytes
    print("SOURCE", digest)
    free_bytes = 2 * 28 * (32 + 2 * 48)**3
    # Substitute only the model and unneeded pyramid pass outside the EDT.
    if digest == before:
        torch.save({}, root / "stub.pt")
    gpu_pause.gpu_pause_context = lambda: None
    prep.LasagnaCosPredict3DAdapter.load_model = lambda *a, **k: None
    from lasagna.compact_zarr import CompactOutputAdapter
    CompactOutputAdapter.build_pyramids = lambda *a, **k: None
    data = read_crop(root)
    origin, middle = (0,)*3, (8,)*3
    odd = (63,61,57)
    cases = [
        ("implicit", odd, None, origin, (16,16,15), 2, 1),
        ("explicit", odd, (0,0,0,57,61,63), origin, (16,16,15), 2, 1),
        ("corner", odd, (41,39,35,1,1,1), middle, (16,16,15), 2, 1),
        ("thin", (63,33,33), (0,0,0,33,33,63), origin, (16,9,9), 2, 1),
        ("last", (63,33,64), (40,32,40,1,1,1), middle, (16,9,16), 2, 1),
        ("unit", (63,33,33), (32,32,32,1,1,1), (16,)*3, (24,17,17), 1, 1),
        ("inside", (64,)*3, (5,7,9,1,1,1), origin, middle, 2, 1),
        ("level1", odd, (41,39,35,1,1,1), middle, (16,16,15), 2, 2),
    ]
    for name, base, crop, start, stop, scale, down in cases:
        directory = root / name
        if digest == before:
            directory.mkdir()
        replay(directory, data, name, base, crop, start, stop, scale=scale, input_sd=down)
    print("PASS CLI crop mapping, staged and packed predictions")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O.")
    mp.set_start_method("spawn")
    signal.alarm(80)
    check(Path(sys.argv[1]))
