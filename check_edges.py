"""PHerc0211 partial-cell replay. Run from the root of a pinned Villa checkout."""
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
from tempfile import TemporaryDirectory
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


before = "32540c232189324448f957517f0bfd989e2ad4b473f03e1507d62f3852c1b5e1"
after = "c66c12a0dd694143fc6918cfe96ec8fee879208914ee34e59673d9c69c4fafec"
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


def replay(root, crop, scale, chunk, widths):
    global free_bytes
    level = int(math.log2(scale))
    expected = area(crop, scale)
    assert expected.shape == _omezarr_level_shape(crop.shape, level)
    chunks = (chunk,)*3
    indices = set(np.ndindex(tuple((n + chunk - 1)//chunk for n in expected.shape)))
    src = root / "pred"
    writer = ZarrWriter.create(src, shape=crop.shape, chunks=(8,)*3,
                               dtype="uint8", compressor=None, skip_empty=False)
    writer[:] = crop
    pred = open_zarr(src, threads=1)
    np.testing.assert_array_equal(pred[:], crop)
    print("INPUT", crop.shape, "nonzero", np.count_nonzero(crop), "scale", scale,
          "expected", expected.shape, expected.size, "chunks", len(indices))
    for width in ["CPU", *widths]:
        directory = root / str(width)
        directory.mkdir()
        dest = directory / str(level)
        out = ZarrWriter.create(dest, shape=expected.shape, chunks=chunks,
                                dtype="uint8", compressor=None)
        gpu = width != "CPU"
        side = width if gpu else chunk * scale
        free_bytes = 2 * 28 * (side + 2 * 48)**3
        progress = {}

        def run():
            progress.clear()
            _compute_pred_dt_slab(
                pred_zarr=pred, pred_path=str(src), output_level_arr=out,
                output_omezarr_path=str(directory), output_level_key=str(level),
                pred_z0=0, pred_y0=0, pred_x0=0, pred_z1=crop.shape[0],
                pred_y1=crop.shape[1], pred_x1=crop.shape[2],
                out_z0=0, out_y0=0, out_x0=0, scaledown=scale, overlap=48,
                ome_chunk=chunk, read_workers=1, progress=progress, use_gpu=gpu)
            assert not mp.active_children()
            return open_zarr(dest, threads=1)[:]

        actual = run()
        saved = set(ZarrWriter.open(dest).stored_chunks())
        # On a 17x17 core the final cells start new chunks. A floor-sized
        # resize of the entire plane never reaches them. A 16-wide core
        # leaves a one-pixel tail that the original max(1, ...) preserves.
        missing_tail = digest == before and width == 32 and crop.shape[1:] == (17, 17)
        if missing_tail:
            assert saved == {(0, 0, 0), (1, 0, 0)}
        else:
            assert saved == indices, (saved, indices)
        wrong = int(np.count_nonzero(actual != expected))
        zero = int(np.count_nonzero(actual == 0))
        work = math.prod((n + side - 1)//side for n in crop.shape)
        assert progress["edt_processed"] == work
        np.testing.assert_array_equal(run(), actual)
        if missing_tail:
            assert progress["edt_processed"] == 1 and not progress["edt_skipped"]
            assert set(ZarrWriter.open(dest).stored_chunks()) == saved
        else:
            assert progress["edt_skipped"] == work and not progress.get("edt_processed")
        print("CHECK", crop.shape, scale, width, "saved", len(saved),
              "wrong", wrong, "zero", zero, "nonzero_wrong", wrong-zero,
              "resume_skipped", progress["edt_skipped"])
        if digest == before and gpu and (crop.shape[1:] in [(31, 29), (28, 28)] or missing_tail):
            assert wrong > zero > 0
        else:
            np.testing.assert_array_equal(actual, expected)
            ZarrWriter.open(dest).remove_chunk(tuple(max(i) for i in zip(*indices)))
            np.testing.assert_array_equal(run(), expected)
            assert progress["edt_processed"] == 1
            assert set(ZarrWriter.open(dest).stored_chunks()) == indices


def check(root):
    print("SOURCE", digest)
    crop = read_crop(root)
    cases = [
        (crop, 2, 8, [16, 32]),
        (crop[:, :31, :29], 2, 8, [16, 32]),
        (crop[:, :17, :17], 2, 8, [16, 32]),
        (crop[:, :28, :28], 8, 4, [32]),
    ]
    for i, args in enumerate(cases):
        directory = root / str(i)
        directory.mkdir()
        replay(directory, *args)
    print("PASS reopened values, inventory, complete resumes and edge rewrites")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O.")
    mp.set_start_method("spawn")
    signal.alarm(60)
    with TemporaryDirectory() as td:
        check(Path(td))
