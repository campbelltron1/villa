"""PHerc0211 sparse prediction replay. Run from the root of a pinned Villa checkout."""
import ast
import hashlib
import itertools
import math
import multiprocessing as mp
import os
from pathlib import Path
import signal
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
from typing import Mapping, Any
from unittest.mock import patch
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


before = "5e503de0cd467d4ffbca7edcd262eddff4bbcfd2b01539a246569cc2b7982985"
after = "f610acba9997ad275062a03ff97e37ab43ebb6ba922c1992b14c4279f1e37ac6"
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
    "_iter_chunk_origins_for_region _format_eta _eta_from_processed_rate _predict3d_tile_eta _predict3d_finalized_status _predict3d_overall_eta",
)
load(dst / "omezarr_pyramid.py", "invalidate_coarser_chunks")
load(src, "_edt_reader_proc _edt_writer_proc _compute_pred_dt_slab"
     + (" _uniform_pred_dt_code" if digest == after else ""))


class DrainOnSentinel:
    # Keep #3195 separate. The writer exits on the existing FIFO sentinel,
    # the reader when its queue runs out. Do not cancel pending writes.
    def set(self):
        pass

    def is_set(self):
        return False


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

    cpu = Path(sys.argv[1])
    assert hashlib.sha256(cpu.read_bytes()).hexdigest() == (
        "cb86f733816e68406a4296f9e6f55238111b4e74f0e30e1eb1dd578dd0a48088")
    gpu_slab = _compute_pred_dt_slab
    load(cpu, "_ds_end _downsample_pred_dt _cpu_pred_dt_block _cpu_pred_dt_slab _compute_pred_dt_slab")
    cpu_slab = _compute_pred_dt_slab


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


def region(index):
    return tuple(slice(v * 8, v * 8 + 8) for v in index)


def replay(root, crop, sparse, widths):
    global free_bytes
    expected = reference(crop)
    chunks = (8,) * 3
    indices = set(np.ndindex(tuple(n // 8 for n in crop.shape)))
    source = root / ("sparse" if sparse else "explicit")
    writer = ZarrWriter.create(source, shape=crop.shape, chunks=chunks, dtype="uint8",
                               compressor=None, skip_empty=sparse)
    writer[:] = crop
    stored = set(ZarrWriter.open(source).stored_chunks())
    assert stored == {i for i in indices if not sparse or crop[region(i)].any()}
    pred = open_zarr(source, threads=1)
    np.testing.assert_array_equal(pred[:], crop)
    print("INPUT", source.name, crop.shape, len(stored), "of", len(indices),
          "decoded sha256", hashlib.sha256(pred[:].tobytes()).hexdigest())
    for width in widths:
        directory = source.parent / f"{source.name}-{width}"
        directory.mkdir()
        out = ZarrWriter.create(directory / "0", shape=crop.shape, chunks=chunks,
                                dtype="uint8", compressor=None)
        is_cpu = width == "CPU"
        side = 8 if is_cpu else width
        # Set the planner's memory threshold exactly at the desired side.
        free_bytes = 2 * 28 * (side + 2 * 48)**3
        progress = {}
        kwargs = dict(pred_zarr=pred, pred_path=str(source), output_level_arr=out,
                      output_omezarr_path=str(directory), output_level_key="0",
                      pred_z0=0, pred_y0=0, pred_x0=0, pred_z1=crop.shape[0],
                      pred_y1=crop.shape[1], pred_x1=crop.shape[2],
                      out_z0=0, out_y0=0, out_x0=0, scaledown=1, overlap=48,
                      ome_chunk=8, read_workers=1, progress=progress)
        with patch.object(mp, "Event", DrainOnSentinel):
            if is_cpu:
                cpu_slab(**kwargs, use_gpu=False)
            else:
                gpu_slab(**kwargs)
        assert not mp.active_children()
        count = side // 8
        present = {tuple(v // count for v in i) for i in stored}
        skipped = set()
        if digest == before and not is_cpu:
            skipped = {i for i in indices if tuple(v // count for v in i) not in present}
        saved = set(ZarrWriter.open(directory / "0").stored_chunks())
        assert saved == indices - skipped, (len(saved), len(skipped))
        assert progress["edt_skipped"] == len(skipped) // count**3
        assert progress.get("edt_processed", 0) == len(saved) // count**3
        actual = open_zarr(directory / "0", threads=1)[:]
        diff = actual != expected
        wrong = int(diff.sum())
        print("CHECK", source.name, width, "dispatched", progress.get("edt_processed", 0),
              "skipped", progress["edt_skipped"], "saved", len(saved), "wrong", wrong,
              "zero", int((actual == 0).sum()), "near", int((diff & (expected == 127)).sum()))
        if skipped:
            print("OMITTED expected", expected[diff].min(), "to", expected[diff].max(),
                  "closest ZYX", np.argwhere(diff & (expected == 127))[:1].tolist())
        assert wrong == 512 * len(skipped)
        for index in skipped:
            assert not actual[region(index)].any()
        if not skipped:
            progress.clear()
            if is_cpu:
                cpu_slab(**kwargs, use_gpu=False)
            else:
                gpu_slab(**kwargs)
            assert progress["edt_skipped"] == len(indices) // count**3
            assert not progress.get("edt_processed")
            np.testing.assert_array_equal(open_zarr(directory / "0", threads=1)[:], expected)


def check(root):
    print("SOURCE", digest)
    crop = read_crop(root)
    for sparse in (False, True):
        replay(root, crop, sparse, ["CPU", 8, 16, 32])
    # Cut a real empty 16-cube out of the same prediction. With no surface
    # anywhere in this volume even a window with the full halo is uniform.
    empty = crop[:16, 16:, 16:]
    assert not empty.any()
    if digest == after:
        (root / "empty").mkdir()
        for sparse in (False, True):
            replay(root / "empty", empty, sparse, ["CPU", 8])
        # A narrow cut crosses the radius. Some windows are empty and some
        # contain a surface, all in the same invocation of the slab builder.
        strip = open_zarr(root / "real", threads=1)[8640:8768, 3496:3504, 1968:1976]
        assert not strip[:88].any() and strip[88:96].any()
        (root / "strip").mkdir()
        replay(root / "strip", strip, True, ["CPU", 8])
    print("PASS inventory, reopened distances and complete-output resumes")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O.")
    mp.set_start_method("spawn")
    signal.alarm(60)
    with TemporaryDirectory() as td:
        check(Path(td))
