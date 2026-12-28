# Reject misaligned Lasagna tiles before a run starts

A predict3d retry with the wrong tile size, stride or border can mark a
completed run as failed. The original check runs after loading the model
and opening the output. The fix shares the runner's divisibility check with
the command line and the Python entry point. The CLI uses the same tile
size for validation, provenance and inference, including when the size
comes from the checkpoint.

## Reproduce

Use a Villa checkout with the Lasagna test dependencies, including PyTorch
and vc_reader. Run these commands at its root. The check uses temporary Git
archives and leaves the working tree untouched.

```bash
git fetch https://github.com/campbelltron1/villa.git refs/heads/lasagna-predict3d-tile-geometry
git fetch https://github.com/campbelltron1/villa.git refs/heads/lasagna-predict3d-tile-geometry-proof
proof_dir=$(mktemp -d)
git archive FETCH_HEAD | tar -xf - -C "$proof_dir"
bash "$proof_dir/reproduce.sh"
```

The script compares `b9abdacc13c2086bc2d462fea26457c58609bc0e` with its
parent `c82f1a99488f2143cff24b4feeeb8143bcfa3f22`. It checks SHA-256 for
two public PHerc0211 surface objects, then reads a 24 × 24 × 24 crop at
ZYX (8704, 3584, 2048). To use a local copy, set `PHERC0211_LEVEL` to the
directory containing the pinned metadata and chunk. Set `PYTHON` to choose
an interpreter and leave assertions enabled.

The CPU fixture expands the input into eight channels in place of learned
model outputs. It exercises tiling, reductions, Zarr writers, provenance
and portable bundle validation. It makes no prediction quality or
accelerator performance measurement.

## Observed on arm64 macOS

Both factors were 4. The invalid (tile size, overlap, border) cases were
(10, 2, 0), (12, 2, 0) and (12, 4, 2), plus (10, 2, 0) with the tile size
read from the checkpoint. Each ran on a new path and a separate copy of a
completed run, in compact and legacy formats.

- All eight original retries changed completed records to failed. Legacy
  retries also added a backup. With the fix all 320 files across the copies
  remained byte-identical and all bundles passed validation.
- Eight original fresh runs wrote 8 or 22 files before failing. The same
  calls with the fix created no output directory.
- All 16 invalid calls now exit with code 2 before loading the model.
- For the six valid runs at factors (4, 4), (2, 4) and (4, 2), all 17,280
  values matched across cos, grad_mag, nx and ny. These include tiles sized
  from the checkpoint and tiles with overlap.

A successful check ends with `PASS fixed`.
