# Releasing the predict3d GPU pause on errors

When predict3d interrupts training, a failed prediction can leave the previous
GPU owner paused. The old error handler covered tiled inference alone.
This change keeps the pause until both the external distance stage and the
pyramids finish. It releases the model and locally opened input at the end
of tiled inference, including when setup fails. A caller that supplies an
input keeps ownership.

## Run the comparison

Start at the root of a Villa clone with the Lasagna dependencies, including
PyTorch and vc_reader. The runner uses temporary Git archives.

```bash
git fetch https://github.com/campbelltron1/villa.git refs/heads/lasagna-predict3d-pause-cleanup
git fetch https://github.com/campbelltron1/villa.git refs/heads/lasagna-predict3d-pause-cleanup-proof
proof_dir=$(mktemp -d)
git archive FETCH_HEAD | tar -xf - -C "$proof_dir"
bash "$proof_dir/reproduce.sh"
```

The script compares `ae0cf095af3005deb64f68b4844af0387eb60f87` with its
parent `583a11aa0c5ccdb2b9bc2a772b2a6bb52c100519`. Set `PYTHON` to choose
the interpreter and leave assertions enabled. It verifies two public
PHerc0211 surface objects by SHA-256 and uses 24 voxels per axis starting at
ZYX (8704, 3584, 2048). To use a local copy, point `PHERC0211_LEVEL` at the
directory containing the metadata and chunk.

## What the check measures

The 30 cases per revision cover compact and legacy output with owned and
borrowed readers. They inject failures during pause entry, model loading,
calibration, distance calculation, tiling, reader close and pyramid building.
The calibration failure is a KeyboardInterrupt. Every failure must propagate
the original exception. The harness closes any readers left open by the run.

- The original code exited 8 of 26 successfully entered pauses. The patch
  exited all 26, once each. The four failed entries received no exit call.
- Calls closed 9 of 16 owned readers before the patch and 16 after it.
  All 14 borrowed readers were still readable. The compact distance stage
  ran before input release and the legacy stage ran after it.
- In four successful runs, all 3,456 values across cos, grad_mag, nx and ny
  matched the original arrays exactly, including dtype.

A stand-in records the pause protocol without contacting a training process.
The successful runs use CPU tiling, a module that expands the input into
eight channels and real Zarr output. This checks cleanup and output parity.
It does not test a live GPU owner, CUDA execution or learned model accuracy.
A successful comparison ends with `PASS fixed`.
