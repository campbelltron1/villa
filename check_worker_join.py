"""Replay a pred_dt worker dying while holding a lock on PHerc0211.

Run from the Villa root on CPython 3.12 POSIX with NumPy and vc_reader.
Uses spawn, real Zarr reads and writes, and CPU stand-ins for CuPy.
The receive hook and deadlines are used only to reproduce the fault.
"""

import ast
import hashlib
import math
import multiprocessing as mp
from multiprocessing.connection import wait
import multiprocessing.shared_memory as shm
from pathlib import Path
import os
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
    "15c0634c1bbed1789697a8ee0efaa579b05d0d5cce0245d98acba75ab470d6aa": "before",
    "5113319372fdb7d7a125defa829863897cce4f32512ff959c708dbe1fee0c14a": "after",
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
    " _finish_edt_writers _next_edt_chunk _dispatch_edt_batches"
    + (" _join_edt_workers" if run == "after" else ""),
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


def crash_in_get(dispatched, locked, peer_ready, *args):
    # CPython Queue.get calls _recv_bytes while holding its receive lock.
    # Save two chunks normally. On the third receive let the other writer
    # reach get, then simulate an abrupt exit without unwinding the lock.
    write_q = args[-3]
    receive = write_q._recv_bytes
    count = 0

    def receive_or_exit():
        nonlocal count
        count += 1
        if count == 3:
            assert dispatched.wait(8)
            locked.set()
            assert peer_ready.wait(8)
            print("LOCK exiting writer 2 inside get after dispatch", flush=True)
            os._exit(29)
        return receive()

    write_q._recv_bytes = receive_or_exit
    _edt_writer_proc(*args)


def first_writer(locked, peer_ready, *args):
    write_q = args[-3]
    receive = write_q.get

    def start_get():
        assert locked.wait(8)
        peer_ready.set()
        return receive()

    write_q.get = start_get
    _edt_writer_proc(*args)


def first_reader(queued, locked, *args):
    # Produce all eight chunks. The feeder thread can finish flushing
    # them even while this process waits for one last claim.
    ready_q = args[-2]
    put = ready_q.put

    def submit(item):
        put(item)
        if item[1] == len(args[1]) - 1:
            queued.set()
            assert locked.wait(8)

    ready_q.put = submit
    _edt_reader_proc(*args)


def crash_in_claim(dispatched, locked, queued, *args):
    assert queued.wait(8)
    counter = args[-1]

    class LastClaim:
        def get_lock(self):
            return counter.get_lock()

        @property
        def value(self):
            assert counter.value == len(args[1])
            locked.set()
            assert dispatched.wait(8)
            print("LOCK exiting reader 2 inside final claim after dispatch", flush=True)
            os._exit(31)

    _edt_reader_proc(*args[:-1], LastClaim())


class Blocked(Exception):
    pass


def exercise(mode, directory, expected):
    crash = mode != "resume"
    code = {"reader": 31, "writer": 29}.get(mode)
    peers, buffers, queues = [], [], []
    dispatched, locked, partner = mp.Event(), mp.Event(), mp.Event()
    native_memory, native_queue, native_process = shm.SharedMemory, mp.Queue, mp.Process
    existing = set(threading.enumerate())
    start = len(ZarrWriter.open(directory / "0").stored_chunks())
    progress = {}
    message = "ok"

    def capture(**kw):
        obj = native_memory(**kw)
        if kw.get("create"):
            buffers.append(obj)
        return obj

    def process(*, target, args):
        if mode == "writer" and target is _edt_writer_proc:
            pair = first_writer, crash_in_get
        elif mode == "reader" and target is _edt_reader_proc:
            pair = first_reader, crash_in_claim
        else:
            return native_process(target=target, args=args)

        if peers:
            target, args = pair[1], (dispatched, locked, partner, *args)
        else:
            events = (locked, partner) if mode == "writer" else (partner, locked)
            target, args = pair[0], (*events, *args)
        if run == "before" and not peers:
            p = BoundedJoin(target=target, args=args)
        else:
            p = native_process(target=target, args=args)
        if run == "before" and peers:
            peers[0].failed = p
            peers[0].code = code
            peers[0].lock = queues[2]._rlock if mode == "writer" else args[-1].get_lock()
        peers.append(p)
        return p

    def make_queue():
        q = native_queue()
        queues.append(q)
        if crash and len(queues) == 3:
            put = q.put
            markers = 0

            def record(item):
                nonlocal markers
                put(item)
                if item is None:
                    markers += 1
                    if markers == 2:
                        dispatched.set()

            q.put = record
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
    signal.alarm(20)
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
                ome_chunk=32, read_workers=2, progress=progress,
            )
        assert not crash
    except Blocked:
        assert crash and run == "before"
        message = f"first join blocked for 2s after {mode} 2 exited with code {code}"
    except RuntimeError as ex:
        assert crash and run == "after"
        assert str(ex) == f"pred_dt {mode} {peers[1].pid} exited with code {code}"
        message = str(ex)
    finally:
        signal.alarm(0)
        if sys.exc_info()[0] is not None:
            for p in mp.active_children():
                p.kill()
                p.join(timeout=2)
            for obj in buffers:
                obj.close()
                try:
                    obj.unlink()
                except FileNotFoundError:
                    pass
        assert not mp.active_children() and probe() == 0 and len(buffers) == 64
        for thread in set(threading.enumerate()) - existing:
            if thread.name == "QueueFeederThread":
                thread.join(timeout=2)
                assert not thread.is_alive(), "stranded queue feeder"
    saved = len(ZarrWriter.open(directory / "0").stored_chunks())
    done = int(progress.get("edt_processed", 0))
    print()
    print(f"RESULT {mode} dispatched {done}, stored {start}->{saved}/8, {message}")
    assert done == 8 - start
    if crash:
        assert [p.exitcode for p in peers] == [-signal.SIGTERM, code]
        assert start == 0 and partner.is_set()
        if mode == "writer":
            assert saved == 2
    else:
        assert saved == 8
        actual = open_zarr(directory / "0", threads=1)[:]
        np.testing.assert_array_equal(actual, expected)
        print("MATCH", actual.size, "of", expected.size)


class BoundedJoin(mp.Process):
    # Bound only the old parent's unconditional join. Its exception path
    # still owns cleanup, including the timed joins it already uses.
    def join(self, timeout=None):
        if timeout is not None:
            return super().join(timeout)
        failed = self.failed
        assert wait([failed.sentinel], timeout=8)
        failed.join(timeout=2)
        assert failed.exitcode == self.code and not self.lock.acquire(False)
        super().join(timeout=2)
        if self.is_alive():
            raise Blocked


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
        ZarrWriter.create(directory / "0", shape=(64,) * 3, chunks=(32,) * 3,
                          dtype="uint8", compressor=None)
        exercise(mode, directory, expected)
        if run == "after":
            if len(ZarrWriter.open(directory / "0").stored_chunks()) < 8:
                exercise("resume", directory, expected)
            else:
                actual = open_zarr(directory / "0", threads=1)[:]
                np.testing.assert_array_equal(actual, expected)
                print("MATCH", actual.size, "of", expected.size)
    print("CLEAN no active children, queue feeders or named buffers")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so the assertions execute.")
    mp.set_start_method("spawn")
    with TemporaryDirectory() as td:
        zs = Path(td)
        check()
