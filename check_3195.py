"""Reproduce the PHerc0211 pred_dt shutdown race from a Villa checkout.

Run python check_3195.py from the repo root on bf9ae14c3 or the proposed fix.
Requires Python 3.12, NumPy and vc_reader. Reads one public chunk and its
descriptor. Runs the original slab, reader and writer functions with spawn.
Simulated CuPy and streams isolate the queue. This does not test EDT math.
"""

import ast
import hashlib
import math
import multiprocessing as mp
from pathlib import Path
import os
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
run = {
    "128815f8361e5a562fb24ab17774ff9f8285fb4500997a8bdf945b89cd1eb8c8": "baseline",
    "45339b0e27034cff01fb1fae5d6c7187bb0bac6088b9741987dd3668771bf1b5": "patched",
}[digest]


# Load just the relevant functions, unchanged, to keep CUDA and model
# dependencies out of the worker processes.
def load(src, names):
    module = ast.parse(src.read_bytes())
    funcs = [
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name in names.split()
    ]
    assert len(funcs) == len(names.split())
    exec(compile(ast.Module(body=funcs, type_ignores=[]), str(src), "exec"), globals())


load(
    dst / "tiled_predict3d.py",
    "_iter_chunk_origins_for_region _format_eta _predict3d_finalized_status _predict3d_overall_eta",
)
load(dst / "omezarr_pyramid.py", "invalidate_coarser_chunks")
load(
    src,
    "_edt_reader_proc _edt_writer_proc _compute_pred_dt_slab"
    + (" _finish_edt_writers" if "def _finish_edt_writers(" in src.read_text() else ""),
)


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
        Device=lambda: SimpleNamespace(mem_info=(1024, 0)),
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
# Positive nonzero foreground/background values make lost or mixed slots visible.
cnd = SimpleNamespace(
    distance_transform_edt=lambda x: np.ones_like(x, dtype=np.float32)
)


def failed():
    raise SystemExit(23)


# Delay the first instruction of each writer until shutdown. This schedules
# a legal interleaving without relying on timers, sleeps or the speed of I/O.
class Controlled(mp.Process):
    def __init__(self, *, target, args):
        self.defer = target is _edt_writer_proc and mode in ("late", "error")
        if self.defer and mode == "error":
            target, args = failed, ()
        super().__init__(target=target, args=args)

    def start(self):
        if not self.defer:
            super().start()

    def join(self, *a, **kw):
        if self.defer:
            self.defer = False
            super().start()
        super().join(*a, **kw)


def exercise(label, workers, chunk, mode0, expected):
    global mode
    mode = mode0
    directory = zs / run / label
    directory.mkdir(parents=True, exist_ok=True)
    level = directory / "0"
    if not level.exists():
        ZarrWriter.create(
            level, shape=(64,) * 3, chunks=(chunk,) * 3, dtype="uint8", compressor=None
        )
    arr = ZarrWriter.open(level)
    n = (64 // chunk) ** 3
    before = len(arr.stored_chunks())
    try:
        with patch.object(mp, "Process", Controlled):
            _compute_pred_dt_slab(
                pred_zarr=pred,
                pred_path=str(zs / "real"),
                output_level_arr=arr,
                output_omezarr_path=str(directory),
                output_level_key="0",
                pred_z0=8704,
                pred_y0=3584,
                pred_x0=2048,
                pred_z1=8768,
                pred_y1=3648,
                pred_x1=2112,
                out_z0=0,
                out_y0=0,
                out_x0=0,
                scaledown=1,
                overlap=0,
                ome_chunk=chunk,
                read_workers=workers,
            )
    except RuntimeError as ex:
        if mode != "error" or not str(ex).endswith("exited with code 23"):
            raise
        assert run != "baseline" and not mp.active_children()
        print()
        print("RESULT", label, "raised", str(ex))
        return
    print()
    actual = open_zarr(level, threads=1)[:]
    saved = len(ZarrWriter.open(level).stored_chunks())
    print(
        "RESULT",
        label,
        workers,
        mode,
        "start",
        before,
        "stored",
        saved,
        "of",
        n,
        "correct",
        int((actual == expected).sum()),
        "of",
        expected.size,
        flush=True,
    )
    assert not mp.active_children()
    if run == "baseline":
        assert saved == 0 and not actual.any()
    else:
        assert mode != "error" and saved == n
        np.testing.assert_array_equal(actual, expected)


def check():
    global pred
    print("PHerc0211 level 0, ZYX (8704, 3584, 2048), 64^3 crop")
    print("CPU queue replay, binary values 127/128, real vc_reader I/O")
    print("Source", run, digest)
    for key, pin in PINS.items():
        with urlopen(ROOT + key, timeout=15) as response:
            data = response.read(600000)
        if hashlib.sha256(data).hexdigest() != pin:
            raise ValueError("Public input changed: " + key)
        path = zs / "real" / key
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)
    pred = open_zarr(zs / "real", threads=1)
    crop = pred[8704:8768, 3584:3648, 2048:2112]
    assert crop.shape == (64,) * 3 and np.count_nonzero(crop) == 44491
    expected = np.where(crop > 0, 128, 127).astype(np.uint8)
    for args in [
        ("one", 1, 32, "late"),
        ("two", 2, 32, "late"),
        ("bad", 1, 32, "error"),
    ]:
        exercise(*args, expected)
    if run != "baseline":
        exercise("ring", 2, 16, "concurrent", expected)
        (zs / run / "ring/0/3.3.3").rename(zs / run / "withheld")
        exercise("ring", 2, 16, "late", expected)
        exercise("ring", 2, 16, "late", expected)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so the assertions execute.")
    mp.set_start_method("spawn")
    with TemporaryDirectory() as td:
        zs = Path(td)
        check()
