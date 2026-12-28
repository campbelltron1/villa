# Packed distances after a sparse prediction resume

A corrected distance array in staging can coexist with incorrect values in the
published volume. The compact writer treats an existing multichannel chunk as
complete. On a retry, it keeps the old distance bytes even when the distance
builder has filled all the holes in staging.

This is an integration case for [#3122](https://github.com/ScrollPrize/villa/pull/3122),
[#3071](https://github.com/ScrollPrize/villa/pull/3071) and
[#3196](https://github.com/ScrollPrize/villa/pull/3196), with the
[boolean mask marker](https://github.com/campbelltron1/villa/commit/15d00797b20b1fcf145cbe932b8fa147de1a0c8f)
and the [sparse prediction change](https://github.com/campbelltron1/villa/commit/29128d8191365b2630d8c923268ff32ef2e96323).
It assumes missing prediction chunks represent the Zarr fill value.

[The fix](https://github.com/campbelltron1/villa/commit/0c65f889d583199d86b6664adf8aa442f152818e)
marks compact GPU stores with `"missing_chunks": "fill"` in `pred_dt_builder`.
Apply it with the sparse planner. Use a fresh output path for older compact
GPU stores, including ones built from dense inputs. The old marker cannot
distinguish them. CPU, staging and legacy markers stay compatible.

## Reproduction

From the root of a Villa clone with the Lasagna dependencies, including
vc_reader, NumPy, SciPy and PyTorch, run the following commands. The script
fetches one public chunk and its metadata and verifies both SHA-256 digests.
For offline use, set `PHERC0211_LEVEL` to a copy of level 0 containing
`.zarray` and `45/18/10`. Set `PYTHON` to the interpreter if needed.

```bash
git fetch https://github.com/campbelltron1/villa.git refs/heads/lasagna-packed-pred-dt-resume
git fetch https://github.com/campbelltron1/villa.git refs/heads/lasagna-packed-pred-dt-resume-proof
proof=$(mktemp -d)
git archive FETCH_HEAD | tar -xf - -C "$proof"
bash "$proof/reproduce.sh"
```

## What to check

The input is a 32³ PHerc0211 level 0 prediction crop at ZYX (8704, 3584, 2048).
The neural input is fully stored in every run. Only the external prediction
layout changes. Both copies decode identically, with 3,476 foreground voxels.
One has 64 chunks of 8³ and the other omits 33 all-zero chunks. The reference
uses nearest opposite-class voxels from a SciPy KD-tree.

| Run on sparse prediction | Distance errors before packing | Compact errors after reopening | Legacy errors after reopening |
| --- | ---: | ---: | ---: |
| Original planner, 388ec53e6 | 16,896 | 16,896 | 16,896 |
| Retry with sparse planning, a225ca9a8 | 0 | 16,896 | 0 |
| Fresh output with guard, 0c65f889d | 0 | 0 | 0 |
| Retry of that fresh output | 0 | 0 | 0 |

After the first retry the compact arrays still differed from the dense control
at 16,896, 2,112 and 264 entries on the three stored levels. The guarded retry
refused the two old compact bundles before staging and left 81 files in each
byte-for-byte unchanged. Legacy retries succeeded. Fresh runs and their retries
matched across both input layouts at all three levels.

The script uses the actual CLI, planner, spawned readers and writers, packed
publication, pyramid generation and portable bundle validation. It uses a stub
network and forces the GPU planner to 8³ cores with a 48-voxel halo. NumPy and
SciPy stand in for CuPy and its EDT on CPU. This tests scheduling and resume
semantics. It does not measure CUDA execution, model accuracy, the frequency
of skipped cores, or behavior where the neural input itself lacks coverage.
