# Protect completed Lasagna runs from invalid output scales

With either `--cos-scaledown 3` or `--scaledown 3`, the original
`predict3d` can load the model and write output before the first pyramid
reduction fails. On a retry, this can replace a completed inference record
with a failure. Zero and negative values silently produced full-resolution
data while the record kept the supplied number.

[The change](https://github.com/campbelltron1/villa/commit/458a8d7a78a1e6a3dca058ee559e366ad76fc322)
checks both factors before opening the run. Use 1 for full resolution.
The Lasagna cos/normal adapter has native stride 1, so each factor must be
a positive power of two. The shared runner and other adapters are unchanged.

## Run the check

Start in a Villa clone with the Lasagna test environment, including PyTorch
and vc_reader. Fetch the two branches and extract this check into a new
directory. The working tree stays untouched.

```bash
git fetch https://github.com/campbelltron1/villa.git refs/heads/lasagna-predict3d-output-scale
git fetch https://github.com/campbelltron1/villa.git refs/heads/lasagna-predict3d-output-scale-proof
proof_dir=$(mktemp -d)
git archive FETCH_HEAD | tar -xf - -C "$proof_dir"
bash "$proof_dir/reproduce.sh"
```

The script compares the fix with its parent `c82f1a99488f2143cff24b4feeeb8143bcfa3f22`.
It checks SHA-256 for the metadata and one public PHerc0211 surface chunk,
then uses a 24 × 24 × 24 crop starting at ZYX (8704, 3584, 2048). To run
offline, set `PHERC0211_LEVEL` to a copy of level 0 with the two pinned
objects. Set `PYTHON` to select an interpreter and leave assertions enabled.

The CPU fixture replaces the checkpoint model with a deterministic expansion
of each input tile. It exercises the real tile planner, reductions, Zarr
writers, portable validation and provenance. It does not measure learned
model quality or accelerator performance.

## Observed on arm64 macOS

Each layout (compact and legacy) used 12-voxel tiles, no overlap and no
border. One factor changed at a time while the other stayed at 4.
Each retry used a separate copy of a completed run at factors (4, 4).

| Check | Original | With validation |
| --- | --- | --- |
| 8 fresh runs with 3 or 6 | Failed after writing 8 to 22 files | No output directory |
| 8 fresh runs with 0 or −2 | Completed with a misleading factor | No output directory |
| 16 invalid retries | All 16 records changed to failed | All 640 files across the copies stayed byte-identical |
| 6 valid runs with (4, 4), (2, 4) or (1, 2) | 44,496 reference values | All 44,496 matched across cos, grad_mag, nx and ny |

All 32 invalid calls exited with code 2 and named the failing option before
loading the model. The script ends with `PASS fixed` when all checks pass.
