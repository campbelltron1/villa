"""Paired render timings, see README.md (macOS). usage: bench.py WORKDIR setup|prewarm|run CELL [first_repeat last_repeat]"""
import argparse
import hashlib, json, os, shutil, subprocess, time
from pathlib import Path

import numpy as np
from vc_object_store import ObjectStore

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("workdir", type=Path)
parser.add_argument("mode", choices=("setup", "prewarm", "run"))
parser.add_argument("cell")
parser.add_argument("repeats", nargs="*", type=int)
parser.add_argument("--methods", choices=("ABC", "ABCD", "ABDE"), default="ABC")
args = parser.parse_args()
if len(args.repeats) != (2 if args.mode == "run" else 0):
    parser.error("only run requires first_repeat last_repeat")
W, MODE, CELL, METHODS = args.workdir.resolve(), args.mode, args.cell, args.methods
BUILDS = dict(A="main", B="pr", C="pr", D="cat", E="comb")
S3 = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
# sample dir, volume uuid, volume URL, max region side
CELLS = {
    "c0172": ("PHerc0172", "20241024131838", S3 + "PHerc0172/volumes/20241024131838-7.910um-53keV-masked.zarr", 2048),
    "c0332": ("PHerc0332", "20231117143551",
              "https://data.aws.ash2txt.org/samples/PHerc0332/volumes/20231117143551-7.910um-53keV-masked.zarr", 2048),
    "c0800": ("PHerc0800", "20250521135224", S3 + "PHerc0800/volumes/20250521135224-8.640um-1.2m-116keV-masked.zarr", 2048),
}
SAMPLE, VOLUME, URL, SIDE = CELLS[CELL]
D = W / "work" / ("" if METHODS == "ABC" else METHODS) / CELL
STORE = D / "render.vcobj"
STEPS = ["base", "nudge", "undo1", "brush", "undo2", "large", "undo3"]
REVISION = "immutable-v1"


def setup():
    import tifffile
    D.mkdir(parents=True, exist_ok=False)
    src = W / "data" / SAMPLE
    points = np.stack([tifffile.imread(src / f"{a}.tif") for a in "xyz"], -1).astype("<f4")
    scale = json.loads((src / "meta.json").read_text())["scale"]
    rows, cols = points.shape[:2]
    full_w, full_h = round(cols / scale[0]), round(rows / scale[1])
    cw, ch = min(SIDE, full_w), min(SIDE, full_h)
    cx, cy = (full_w - cw) // 2, (full_h - ch) // 2
    with ObjectStore.create(str(STORE), author="compare") as db:
        uid = db.upsert_object(dict(kind="surface", name="mesh",
                                    meta=dict(coordinates=dict(volume_uuid=VOLUME, scale_factor=1))))
        db.put_geometry(uid, dict(kind="surface", attributes=dict(scale=[float(scale[0]), float(scale[1])]),
                                  arrays=[dict(name="points", dtype="<f4", shape=list(points.shape),
                                               data=points.tobytes())]))
    # Edits, see README.md. Vertex coordinates = render pixels * scale.
    valid = np.isfinite(points).all(-1) & (points[..., 2] > 0)
    normal = np.zeros_like(points)
    ok = np.zeros(valid.shape, bool)
    ok[1:-1, 1:-1] = (valid[1:-1, 1:-1] & valid[1:-1, 2:] & valid[1:-1, :-2] & valid[2:, 1:-1] & valid[:-2, 1:-1])
    n = np.cross(points[1:-1, 2:] - points[1:-1, :-2], points[2:, 1:-1] - points[:-2, 1:-1])
    length = np.linalg.norm(n, axis=-1, keepdims=True)
    normal[1:-1, 1:-1] = np.divide(n, length, out=np.zeros_like(n), where=length > 0)
    ok &= np.linalg.norm(normal, axis=-1) > 0.5
    yy, xx = np.mgrid[0:rows, 0:cols]
    sx, sy = scale
    centre = ((cy + ch / 2) * sy, (cx + cw / 2) * sx)
    ys, xs = np.nonzero(ok)
    k = np.argmin((ys - centre[0]) ** 2 + (xs - centre[1]) ** 2)
    weights = {}
    w = np.zeros((rows, cols)); w[ys[k], xs[k]] = 1.5
    weights["nudge"] = w
    d = np.hypot(yy - (cy + ch / 3) * sy, xx - (cx + cw / 3) * sx)
    weights["brush"] = np.where(d < 5, 4 * 0.5 * (1 + np.cos(np.pi * d / 5)), 0)
    top, bottom = (cy + ch / 2) * sy, (cy + ch) * sy
    left, right = (cx + cw / 2) * sx, (cx + cw) * sx
    edge = np.minimum(np.minimum(yy - top, bottom - yy), np.minimum(xx - left, right - xx))
    t = np.clip(edge / 5, 0, 1)
    weights["large"] = 3 * 0.5 * (1 - np.cos(np.pi * t))
    arrays, info = {"original": points}, {}
    for name, w in weights.items():
        w = w * ok
        r = np.nonzero(w.any(1))[0]; c = np.nonzero(w.any(0))[0]
        assert len(r), name
        arrays[name] = (points + normal * w[..., None]).astype("<f4")
        info[name] = dict(rect=[int(r[0]), int(c[0]), int(r[-1] - r[0] + 1), int(c[-1] - c[0] + 1)],
                          vertices=int((w > 0).sum()), peak=float(w.max()))
    np.savez(D / "geometry.npz", **arrays)
    cell = dict(uid=uid, full=[full_w, full_h], crop=[cx, cy, cw, ch], grid=[rows, cols], scale=scale,
                valid_fraction=float(valid.mean()), edits=info)
    (D / "cell.json").write_text(json.dumps(cell, indent=1))
    print(json.dumps(cell))


def set_geometry(cell, step):
    arrays = np.load(D / "geometry.npz")
    if step == "base":
        return
    name = step if not step.startswith("undo") else ["nudge", "brush", "large"][int(step[-1]) - 1]
    values = arrays["original"] if step.startswith("undo") else arrays[name]
    r, c, h, w = cell["edits"][name]["rect"]
    with ObjectStore.open(str(STORE), author="compare") as db:
        db.edit_geometry_rectangle(cell["uid"], "points", r, c, h, w, values[r:r + h, c:c + w].tobytes(),
                                   db.object(cell["uid"])["version"])


def restore(cell):
    """Put the original points back (start of a repeat), whatever the last run left."""
    arrays = np.load(D / "geometry.npz")
    rows, cols = cell["grid"]
    with ObjectStore.open(str(STORE), author="compare") as db:
        db.edit_geometry_rectangle(cell["uid"], "points", 0, 0, rows, cols, arrays["original"].tobytes(),
                                   db.object(cell["uid"])["version"])


def environment():
    config = D / "config"
    config.mkdir(exist_ok=True)
    (config / "cache.json").write_text(json.dumps({"version": 1, "root": str(D / "ct")}))
    (D / "ct").mkdir(exist_ok=True)
    (W / "cache/catalog").mkdir(parents=True, exist_ok=True)
    (W / "tmp").mkdir(exist_ok=True)
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", VC3D_CONFIG_DIR=str(config),
               VC_READER_CACHE_DIR=str(W / "cache/catalog"), TMPDIR=str(W / "tmp"))
    for k in ("VC3D_PUBLICATION_ATTEMPT", "VC3D_RENDER_VOLUME_REVISION"):
        env.pop(k, None)
    return env


def tree_stats(path):
    files = [p for p in path.rglob("*") if p.is_file()]
    return len(files), sum(p.stat().st_size for p in files)


def load_snapshot():
    swap = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout.split()
    free = subprocess.run(["memory_pressure", "-Q"], capture_output=True, text=True).stdout.rsplit(" ", 1)[-1].strip()
    return dict(load=[round(x, 2) for x in os.getloadavg()], swap_used=swap[5], free=free)


def render(cell, method, out, env):
    build = W / "build" / BUILDS[method]
    cx, cy, cw, ch = cell["crop"]
    if [cw, ch] == cell["full"]:
        cx = cy = cw = ch = 0  # whole segment: no crop arguments
    cmd = [str(build / "render_once"), str(STORE), cell["uid"], URL, VOLUME, str(out),
           REVISION if method == "C" else "-", str(cx), str(cy), str(cw), str(ch), "4"]
    for f in (W / "cache/catalog").glob("*"):
        os.utime(f)
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    (D / "last-render.log").write_text(proc.stderr)
    for log in (W / "tmp").glob("vc_render_tifxyz_*"):
        log.unlink()
    if proc.returncode:
        raise SystemExit(f"RENDER FAILED {method} rc={proc.returncode}\n{proc.stderr[-3000:]}")
    return json.loads(proc.stdout.strip().splitlines()[-1])["seconds"]


def manifest(path):
    out = {}
    for p in sorted(path.rglob("*")):
        if p.is_file():
            with open(p, "rb") as fh:
                out[p.relative_to(path).as_posix()] = hashlib.file_digest(fh, "sha256").hexdigest()
    return out


def remove(out):
    shutil.rmtree(out, ignore_errors=True)
    for extra in out.parent.glob(out.name + ".*"):
        shutil.rmtree(extra) if extra.is_dir() else extra.unlink()


def middle_slice(path):
    import zarr
    a = zarr.open_array(str(path / "0"), mode="r")
    return np.asarray(a[a.shape[0] // 2])


def prewarm():
    cell = json.loads((D / "cell.json").read_text())
    env = environment()
    out = D / "warm.zarr"
    restore(cell)
    for step in ["base", "nudge", "undo1", "brush", "undo2", "large", "undo3"]:
        if step.startswith("undo"):
            set_geometry(cell, step)
            continue
        set_geometry(cell, step)
        for method in ("A", "C" if "C" in METHODS else "E"):
            remove(out)
            before = tree_stats(D / "ct")
            sec = render(cell, method, out, env)
            after = tree_stats(D / "ct")
            print(f"warm {step} {method} {sec:.2f}s ct_files {before[0]}->{after[0]} ct_MB {after[1] / 1e6:.0f}", flush=True)
    remove(out)


def run(first, last):
    cell = json.loads((D / "cell.json").read_text())
    env = environment()
    results = D / "results.jsonl"
    outs = {m: D / f"{m}.zarr" for m in METHODS}
    for rep in range(first, last + 1):
        restore(cell)
        for out in outs.values():
            remove(out)
        order = METHODS if rep % 2 else METHODS[::-1]
        for step in STEPS:
            set_geometry(cell, step)
            recs, sums = {}, {}
            for method in order:
                out = outs[method]
                if method != "C":
                    remove(out)
                load = load_snapshot()
                before = tree_stats(D / "ct")
                started = time.time()
                sec = render(cell, method, out, env)
                ended = time.time()
                after = tree_stats(D / "ct")
                recs[method] = dict(started=started, ended=ended, cell=CELL, repeat=rep, step=step, method=method, order=order, seconds=sec,
                                    new_ct_files=after[0] - before[0], **load)
                sums[method] = manifest(out)
                log = (D / "last-render.log").read_text()
                if rep == first and step == "base" and method == "A":
                    (D / "base-A.log").write_text(log)
                if method == "C":
                    receipt = json.loads(Path(str(out) + ".publication.json").read_text())
                    marker = Path(str(out) + ".accepted.sha256").read_text().strip()
                    assert marker == hashlib.sha256(Path(str(out) + ".publication.json").read_bytes()).hexdigest()
                    recs[method].update(inherited=len(receipt["inherited"]), tiles=len(receipt["tile_sha256"]))
                    if rep == first and step in ("brush", "large"):
                        (D / f"receipt-{step}.json").write_text(json.dumps(
                            dict(inherited=receipt["inherited"], tiles=sorted(receipt["tile_sha256"]))))
            digest = {m: hashlib.sha256(json.dumps(s, sort_keys=True).encode()).hexdigest() for m, s in sums.items()}
            equal = bool(sums["A"]) and all(s == sums["A"] for s in sums.values())
            for method in METHODS:
                recs[method].update(files=len(sums[method]), tree_sha256=digest[method], equal_to_A=sums[method] == sums["A"])
            with open(results, "a") as fh:
                for method in order:
                    fh.write(json.dumps(recs[method]) + "\n")
            reuse = f" reuse {recs['C']['inherited']}/{recs['C']['tiles']}" if "C" in METHODS else ""
            print(f"rep {rep} {step:6s} " + " ".join(f"{m}={recs[m]['seconds']:.2f}s" for m in METHODS)
                  + f"{reuse} equal={equal} load {recs['A']['load'][0]}",
                  flush=True)
            if not equal:
                diff = {m: sorted(k for k in set(sums["A"]) | set(sums[m]) if sums["A"].get(k) != sums[m].get(k))[:20]
                        for m in METHODS[1:]}
                (D / "MISMATCH.json").write_text(json.dumps(dict(repeat=rep, step=step, diff=diff), indent=1))
                raise SystemExit("HASH MISMATCH - outputs kept, stopping")
            if "C" in METHODS and rep == first and step in ("base", "brush", "large"):
                np.savez_compressed(D / f"panel-{step}.npz", full=middle_slice(outs["A"]), incremental=middle_slice(outs["C"]))
    for out in outs.values():
        remove(out)


if MODE == "setup":
    setup()
elif MODE == "prewarm":
    prewarm()
else:
    run(*args.repeats)
