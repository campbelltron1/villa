"""Check for stranded pred_dt workers on a 64³ crop of PHerc0211.

Run python check_worker_exit.py in the Villa repository with Python 3.12,
NumPy and vc_reader. Requires POSIX for the test-only safety deadline.
The reader, writer and slab code run with spawn. CPU stand-ins replace
CuPy, so this exercises IPC and resume, not CUDA or distance accuracy.
"""

import ast
import hashlib
import math
import multiprocessing as mp
import multiprocessing.shared_memory as shm
from pathlib import Path
import os
import queue
import signal
import sys
import threading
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
    "15c0634c1bbed1789697a8ee0efaa579b05d0d5cce0245d98acba75ab470d6aa": "after",
    "45339b0e27034cff01fb1fae5d6c7187bb0bac6088b9741987dd3668771bf1b5": "before",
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
    "_iter_chunk_origins_for_region _format_eta _eta_from_processed_rate _predict3d_tile_eta _predict3d_finalized_status _predict3d_overall_eta",
)
load(dst / "omezarr_pyramid.py", "invalidate_coarser_chunks")
load(
    src,
    "_edt_reader_proc _edt_writer_proc _compute_pred_dt_slab"
    + " _finish_edt_writers" + (" _next_edt_chunk _dispatch_edt_batches" if run == "after" else ""),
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


def stop_reader():
    raise SystemExit(17)


def stop_writer(*args):
    # Use the actual writer until it has returned two slots. Exit with the
    # third chunk in hand, before releasing that slot back to the reader.
    write_q = args[-3]
    receive = write_q.get
    count = 0

    def receive_or_fail():
        nonlocal count
        item = receive()
        count += 1
        if count == 3:
            raise SystemExit(23)
        return item

    write_q.get = receive_or_fail
    _edt_writer_proc(*args)


class Blocked(Exception):
    pass


def exercise(mode, directory, workers, expected):
    processes, buffers, queues = [], [], []
    native_memory, native_queue, native_process = shm.SharedMemory, mp.Queue, mp.Process
    existing = set(threading.enumerate())
    start = len(ZarrWriter.open(directory / "0").stored_chunks())
    progress = {}
    code = {"reader": 17, "writer": 23}.get(mode)
    message = "ok"

    def capture(**kw):
        obj = native_memory(**kw)
        if kw.get("create"):
            buffers.append(obj)
        return obj

    def process(*, target, args):
        if mode == "reader" and target is _edt_reader_proc:
            target, args = stop_reader, ()
        if mode == "writer" and target is _edt_writer_proc:
            target = stop_writer
        p = native_process(target=target, args=args)
        processes.append(p)
        return p

    def make_queue():
        q = native_queue()
        queues.append(q)
        # Only instrument the original parent's otherwise unbounded
        # ready_q.get(). Do not change the queue object sent to children.
        if run == "before" and len(queues) == 2:
            receive = q.get

            def bounded(*args, **kwargs):
                if args or kwargs:
                    return receive(*args, **kwargs)
                try:
                    return receive(timeout=2)
                except queue.Empty:
                    raise Blocked from None

            q.get = bounded
        return q

    def deadline(*_):
        raise TimeoutError("test safety deadline")

    def probe():
        found = 0
        for obj in buffers:
            try:
                handle = native_memory(name=obj.name)
            except FileNotFoundError:
                continue
            handle.close()
            found += 1
        return found

    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(15)
    try:
        with patch.object(mp, "Process", process), patch.object(mp, "Queue", make_queue), \
                patch.object(shm, "SharedMemory", capture):
            _compute_pred_dt_slab(
                pred_zarr=pred, pred_path=str(zs / "real"),
                output_level_arr=ZarrWriter.open(directory / "0"),
                output_omezarr_path=str(directory), output_level_key="0",
                pred_z0=8704, pred_y0=3584, pred_x0=2048,
                pred_z1=8768, pred_y1=3648, pred_x1=2112,
                out_z0=0, out_y0=0, out_x0=0, scaledown=1, overlap=0,
                ome_chunk=16, read_workers=workers, progress=progress,
            )
        assert code is None
    except Blocked:
        assert run == "before" and code is not None
        assert [p.exitcode for p in processes].count(code) == 1
        assert len(mp.active_children()) == 1 and probe() == 64
        message = f"2s wait expired, {mode} exit {code}, 1 peer and 64 buffers stranded"
    except RuntimeError as ex:
        assert run == "after" and code is not None
        assert f"pred_dt {mode} " in str(ex) and str(ex).endswith(f"code {code}")
        message = str(ex)
    finally:
        signal.alarm(0)
        if run == "before" or sys.exc_info()[0] is not None:
            for p in processes:
                if p.is_alive():
                    p.terminate()
                p.join(timeout=2)
            for obj in buffers:
                obj.close()
                try:
                    obj.unlink()
                except FileNotFoundError:
                    pass
        assert not mp.active_children() and probe() == 0 and len(buffers) == 64
        if run == "before":
            for q in queues:
                q.close()
                q.join_thread()
        for thread in set(threading.enumerate()) - existing:
            if thread.name == "QueueFeederThread":
                thread.join(timeout=2)
                assert not thread.is_alive(), "stranded queue feeder"

    saved = len(ZarrWriter.open(directory / "0").stored_chunks())
    done = int(progress.get("edt_processed", 0))
    print()
    print(f"RESULT {mode}: dispatched {done}, stored {start}->{saved}/64, {message}")
    if code is not None:
        assert saved == (2 if mode == "writer" else 0)
        if run == "before":
            assert done == (34 if mode == "writer" else 0)
    else:
        actual = open_zarr(directory / "0", threads=1)[:]
        assert done == 64 - start and saved == 64
        np.testing.assert_array_equal(actual, expected)
        print("MATCH", actual.size, "of", expected.size)


def check():
    global pred
    print("PHerc0211 level 0, ZYX (8704, 3584, 2048), 64^3 crop")
    print("Source", run, digest)
    for key, pin in PINS.items():
        path = zs / "real" / key
        if os.environ.get("PHERC0211_LEVEL"):
            data = (Path(os.environ["PHERC0211_LEVEL"]) / key).read_bytes()
        else:
            with urlopen(ROOT + key, timeout=15) as response:
                data = response.read(600000)
        assert hashlib.sha256(data).hexdigest() == pin
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)
    pred = open_zarr(zs / "real", threads=1)
    crop = pred[8704:8768, 3584:3648, 2048:2112]
    assert crop.shape == (64,) * 3 and np.count_nonzero(crop) == 44491
    expected = np.where(crop > 0, 128, 127).astype(np.uint8)
    for mode in ("writer", "reader"):
        directory = zs / mode
        directory.mkdir()
        ZarrWriter.create(directory / "0", shape=(64,) * 3, chunks=(16,) * 3,
                          dtype="uint8", compressor=None)
        exercise(mode, directory, 1, expected)
        if run == "after":
            exercise("resume", directory, 2, expected)
    print("CLEAN no active children, queue feeders or named buffers")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so the assertions execute.")
    mp.set_start_method("spawn")
    with TemporaryDirectory() as td:
        zs = Path(td)
        check()
