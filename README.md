# Check prediction coverage before writing a Lasagna volume

With a 16³ surface prediction and a 32³ cos grid, both exports completed and
passed bundle validation. Only the first 16³ output voxels had distances.
The remaining 28,672 voxels (87.5%) were zero, the code for missing data.
The compact store even had all 64 chunks. Counting files alone misses this.

The GPU planner rounded the number of prediction voxels per output voxel
up to one when the ratio was below one. The distance writer has no upsampling
step. [The patch](https://github.com/campbelltron1/villa/commit/a9a90dc5bd18d37f39eb953865511420becead1e)
checks the ratio and each axis of the chunk-rounded output before starting
publication. A shorter source can still serve a crop within its bounds.
For an affected export, start a new output with a finer prediction or increase
`--cos-scaledown` if the coarser resolution is appropriate.

## What the replay checks

The fixture uses a 32³ crop of the public PHerc0211 surface prediction at
ZYX (8704, 3584, 2048). All input chunks are explicitly stored, including
zero chunks. A separate copy supplies the neural input, with a stub model.
The simulated base is 64³ (`--base-scale 1`). A stride of two on all axes
gives the 16³ prediction. Output chunks are 8³.

| Prediction | Requested cos extent | Before | With the patch |
|---|---|---|---|
| 32³ | 32³ | All distances correct | Same |
| 16³ | 32³ | 8 staging chunks, 8 legacy chunks, 64 compact chunks, 28,672 missing values in each export | Refused before writing |
| 16³ | 16³ using `--cos-scaledown 2` | All 4,096 correct | Same |
| 32 × 32 × 31 | X [8, 24) on the 32³ grid | All 16,384 requested voxels correct | Same |

The replay checks every decoded value against a nearest-neighbor distance
reference. The cropped control expects zero outside the requested interval.
On the invalid input, the patched CLI writes no files at fresh destinations
and preserves every byte of the old exports (81 compact and 329 legacy files).
The patch does not repair existing data.

## Reproduce

The patch applies directly on [#3122](https://github.com/ScrollPrize/villa/pull/3122).
To isolate grid coverage, the CLI comparison uses the same
[combined branch](https://github.com/campbelltron1/villa/commit/0c65f889d583199d86b6664adf8aa442f152818e)
on both sides, including the boolean mask encoder from
[#3071](https://github.com/ScrollPrize/villa/pull/3071) and writer shutdown
from [#3196](https://github.com/ScrollPrize/villa/pull/3196).
It runs the planner, spawned readers and writers, channel packing and
pyramid generation. NumPy and SciPy stand in for GPU math. This checks a
controlled example and does not measure CUDA performance or how often
mismatched grids occur in practice.

From a Villa clone with Git supporting `merge-tree --write-tree` and a
Lasagna environment including vc_reader, PyTorch, NumPy, SciPy and OpenCV,
run the following commands. Set `PYTHON` to the desired interpreter if needed.
The script downloads one public chunk plus its metadata and checks their
SHA-256 digests. For offline use set `PHERC0211_LEVEL` to a local copy
of level 0 containing `.zarray` and `45/18/10`.

```bash
fork=https://github.com/campbelltron1/villa.git
git fetch "$fork" refs/heads/lasagna-packed-pred-dt-resume
git fetch "$fork" refs/heads/lasagna-pred-dt-grid-coverage
git fetch "$fork" refs/heads/lasagna-pred-dt-grid-coverage-proof
proof=$(mktemp -d)
git archive FETCH_HEAD | tar -xf - -C "$proof"
bash "$proof/reproduce.sh"
```

## Combining with the partial-cell crop patch

If also applying [the crop change](https://github.com/campbelltron1/villa/commit/7e857bbdf24874f307626b450cc4f5465dbf4dc3),
apply `after-crop.patch` to the combined tree. It updates one test expectation.
With 30 prediction rows at two rows per cos cell, only 15 output rows
are covered. The test requests 16 after chunk rounding. This combination
now refuses that case before the slab writer. The other two boundary cases
still exercise the original writer bounds.
