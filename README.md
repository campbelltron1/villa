# Reproduce a false pred_dt coverage error on shallow volumes

A surface prediction sampled every fourth voxel from a 5 × 32 × 32
volume has shape 2 × 8 × 8. The second slice represents the last base
slice. Rounding the Z ratio alone gives 2, so the CuPy planner used to
reject that exact level even when the requested output was also 2 × 8 × 8.

[The change](https://github.com/campbelltron1/villa/commit/e71bb3e71cf94cece14770d4c071d1708fa85a21)
checks all three dimensions against the pyramid before falling back to the
approximate GPU mapping. It keeps the coverage checks, including for a
prediction coarser than the output. CPU registration requirements are unchanged.

## What the replay checks

A 32³ crop of the public PHerc0211 surface prediction at ZYX
(8704, 3584, 2048) supplies both a dense input and a separate strided
prediction. Each example takes the first N slices. The base matches the
input shape and both output scales are four. Both compact and legacy
exports must satisfy the following checks.

| Base depth | Before | With the change |
|---|---|---|
| 1 | Rejected before output | 64 exact distance values |
| 5 | Rejected before output | 128 exact values, unchanged on resume |
| 6 | 128 exact values on this full crop, inferred stride 3 | 128 exact values, stride 4, old output protected |
| 8 | 128 exact values | 128 exact values |

At depth 6 both strides give an integer ratio of one prediction cell per
output cell. They can still give different crop offsets. A corrected GPU
stride is recorded in the resume marker. Retrying the previous export
leaves all 9 compact files and 32 legacy files unchanged. Use a fresh
output path when this check fails.

The replay runs the CLI, GPU planner, spawned readers and writers, pyramid
generation and bundle validation. It checks both staging and final distances
against a nearest-neighbor reference. A stub network supplies the neural
channels and SciPy and NumPy stand in for CUDA math. This exercises the
shape and resume decisions without measuring GPU kernels or performance.

## Reproduce

From the root of a Villa clone with Git supporting `merge-tree --write-tree`
and a Lasagna environment including vc_reader, PyTorch, NumPy, SciPy and
OpenCV, run the commands below. Set `PYTHON` to choose an interpreter.
The replay verifies SHA-256 digests for one public chunk and its metadata.
For offline use set `PHERC0211_LEVEL` to a local level 0 containing
`.zarray` and `45/18/10`.

```bash
fork=https://github.com/campbelltron1/villa.git
git fetch "$fork" refs/heads/lasagna-packed-pred-dt-resume
git fetch "$fork" refs/heads/lasagna-pred-dt-exact-level
git fetch "$fork" refs/heads/lasagna-pred-dt-exact-level-proof
proof=$(mktemp -d)
git archive FETCH_HEAD | tar -xf - -C "$proof"
bash "$proof/reproduce.sh"
```

The source branch builds on the
[coverage check](https://github.com/campbelltron1/villa/commit/a9a90dc5bd18d37f39eb953865511420becead1e).
Both sides of this replay also include the same
[packed resume branch](https://github.com/campbelltron1/villa/commit/0c65f889d583199d86b6664adf8aa442f152818e)
with the mask encoder from [#3071](https://github.com/ScrollPrize/villa/pull/3071)
and writer shutdown from [#3196](https://github.com/ScrollPrize/villa/pull/3196).
The two branches touch adjacent lines where the resume marker is built.
`after-packed.patch` adds the corrected stride before creating the separate
staging and packed markers. The script uses a temporary index and checks
both tree IDs before running the comparison.
