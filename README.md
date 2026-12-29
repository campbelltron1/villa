# Protect completed predict3d runs from incompatible calibration retries

Norm calibration is unsupported when the cooperative runner manages CUDA
devices. A retry used to open the output and request GPU ownership before
reporting the incompatibility. The CLI then marked the run as failed.
The patch rejects the combination before either side effect and preserves
the existing error message for Python callers.

## Reproduce

Use a Villa checkout with the Lasagna test dependencies, including PyTorch
and vc_reader. Run these commands at its root. The check uses temporary Git
archives and leaves the working tree untouched.

```bash
git fetch https://github.com/campbelltron1/villa.git refs/heads/lasagna-predict3d-cooperative-calibration
git fetch https://github.com/campbelltron1/villa.git refs/heads/lasagna-predict3d-cooperative-calibration-proof
proof_dir=$(mktemp -d)
git archive FETCH_HEAD | tar -xf - -C "$proof_dir"
bash "$proof_dir/reproduce.sh"
```

The script compares `f310ca9fa5d7e18c63558b9c4fa879725fe5ccd0` with its
parent `583a11aa0c5ccdb2b9bc2a772b2a6bb52c100519`. It checks SHA-256 for
two public PHerc0211 surface objects, then reads a 24 × 24 × 24 crop at
ZYX (8704, 3584, 2048). To use a local copy, set `PHERC0211_LEVEL` to the
directory containing the pinned metadata and chunk. Set `PYTHON` to choose
an interpreter and leave assertions enabled.

The fixture uses a CPU module that expands input into eight channels and
has no normalization layers. It exercises tiling, reductions, Zarr writes,
provenance and bundle validation. CUDA discovery is simulated and a counter
stands in for GPU ownership. No CUDA execution, learned weights or accuracy
measurements are involved.

## Checks

The script sets LASAGNA_COOPERATIVE=1 and requests --calibrate-norm with
automatic CUDA selection, --device cuda:0, --devices all and an explicit
two-device list. Each case uses a fresh destination and a copy of a
completed run for both compact and legacy layouts.

- Before the patch all eight retries changed the status to failed.
  Legacy retries also added a backup. The eight fresh requests left 8 or
  22 files. All 16 requested GPU ownership.
- With the patch all 16 requests raise ValueError without requesting GPU
  ownership or loading a model. The eight completed bundles still validate
  and all 320 files are byte-identical. No fresh output directory appears.
- Explicit CPU, automatic CPU fallback and unmanaged CPU calibration runs
  complete in both layouts. The 5,184 values across cos, grad_mag, nx and ny
  match the original outputs exactly.

A successful check ends with `PASS fixed`.
