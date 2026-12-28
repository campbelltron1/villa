# Explicit crops can leave zeros in packed Lasagna distances

[Patch](https://github.com/campbelltron1/villa/compare/b41b5bef5501d9c197cd3ed0e8e70e754e551a52...7e857bbdf24874f307626b450cc4f5465dbf4dc3) on top of the [partial-cell writer change](https://github.com/campbelltron1/villa/compare/5cda6729010aae62612b038872a23524c76ff016...b41b5bef5501d9c197cd3ed0e8e70e754e551a52). This fixes the bounds passed to the writer. The error occurs even when the writer handles partial cells correctly.

For an explicit crop, the GPU path divides the expanded input stop by the prediction scale and rounds down in X and Y. A base extent of 33 at scale 2 has 17 prediction cells. Stopping at 16 passes the alignment check but drops the only cell in the final chunk. The packed writer reads zeros from missing staging chunks, and a retry sees a complete packed store. A base extent of 61 instead gives a stop of 30 and an alignment error. Omitting the crop on the same volume works.

The patch maps the rounded output region back to prediction coordinates, as CPU does, when the prediction matches an exact power-of-two level up to the output level. It preserves the previous handling of approximate shapes and non-dyadic scales. Use a fresh output for an old GPU compact store if the last partial prediction cell can start a new chunk. Such stores now get a version 4 marker. The old marker cannot distinguish affected crops from healthy runs of the same geometry, even on an uncropped retry.

## PHerc0211 reproduction

Public level 0 surface predictions starting at ZYX (8704, 3584, 2048), copied into independent dense arrays. Base dimensions model a grid twice as fine as these predictions. This controls the boundary geometry without estimating its frequency on full scrolls. Output chunks are 8 per axis. Except for the unit-scale case, each output cell spans two prediction cells per axis.

| Case | Base ZYX | Original staging / packed chunks | Original wrong distances | Patched wrong distances |
| --- | --- | ---: | ---: | ---: |
| No crop | 63 × 61 × 57 | 8 / 8 | 0 of 3,840 | 0 |
| Explicit full extent | 63 × 61 × 57 | Alignment error | No output | 0 of 3,840 |
| Nonzero corner | 63 × 61 × 57 | Alignment error | No output | 0 of 448 |
| Thin edges | 63 × 33 × 33 | 2 / 8 | 272 of 1,296 | 0 |
| Last row | 63 × 33 × 64 | 0 / 1 | 64 of 64 | 0 |
| Unit scale | 63 × 33 × 33 | 0 / 1 | 8 of 8 | 0 |

All wrong codes were zero and survived a retry. The patched CLI refused all three old packed stores on an uncropped retry, leaving their contents byte-for-byte unchanged. Fresh outputs were exact on retry. Interior and level 1 input controls matched, as did all eight CPU cases. The reference calculates nearest opposite-class distances with a KD-tree, samples Z and averages each XY cell independently. The check also compares the saved chunk indices and verifies no values outside the requested output chunks.

The test runs the predict3d CLI, crop expansion, EDT planner, spawned readers and writers, and compact channel publication. It substitutes nonzero model channels for neural inference, skips pyramid building and uses SciPy for CUDA EDT with a simulated memory limit. It does not test CUDA hardware, a trained model or pyramid generation. Only the dense prediction values come from the scroll.

## Run

From a Villa clone with the four commits in [reproduce.sh](reproduce.sh) available locally and a configured Git identity, run `PYTHON=python bash /path/to/reproduce.sh` in a Lasagna environment with CPU PyTorch, edt, SciPy, OpenCV and vc_reader. Use a current Git with merge-tree --write-tree. The script creates local Git objects and temporary source trees without changing your checkout. It applies the same encoder (#3071) and writer shutdown (#3196) to both revisions, checks the source and prediction hashes, and reuses the exact same prediction paths for the resume checks. It downloads the public array metadata and one chunk. Set PHERC0211_LEVEL to a local copy of that level for offline use.

The patch alone has 27 passing targeted tests. On the combined tree, apply [after-3196-test.patch](after-3196-test.patch) to remove the old stop-event argument in the earlier writer test. The combined selection had 33 passes and one CuPy skip on macOS arm64. The CLI replay does not require this test-only adjustment.
