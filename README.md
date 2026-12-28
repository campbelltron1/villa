# Missing predict3d chunks on a downsampled input

A base crop of X [31, 33) touches two input voxels at half resolution, indices 15 and 16. With another factor of two for the output and chunks eight voxels across, they are in different chunks. The wrapper rounded the offset and width down separately, so the command succeeded after writing only the first chunk. This happens before model inference and does not require a distance channel.

[The change](https://github.com/campbelltron1/villa/commit/a7644ee22d4e7eda27cdb29f9c4728ed4a74536b) clips the base interval, floors its start and rounds its exclusive end up. A crop with no overlap or a nonpositive extent now fails before it can replace a completed run's provenance. The existing inference scale estimate and the later expansion to whole output chunks are unchanged.

## PHerc0211 replay

The input is a 32³ cut from public PHerc0211 surface predictions starting at ZYX (8704, 3584, 2048), including 3,476 nonzero voxels. The script verifies hashes of the public metadata and chunk and reads them through vc_reader. It uses the cut as an input one level below a controlled 64³ base grid. The output has four channels on a 16³ grid. Expectations come from the named chunks in a whole-volume run with identical settings. All other chunks must remain absent.

| Base crop | Original chunks | Incorrect channel values | Patched chunks | Incorrect values on fresh run / resume |
|---|---:|---:|---:|---:|
| X [32, 33), Y and Z [0, 1) | 1/1 | 0 of 2,048 | 1/1 | 0 / control only |
| X [31, 33), Y and Z [0, 1) | 1/2 | 2,048 of 4,096 | 2/2 | 0 / 0 |
| X [0, 33), Y and Z [0, 1) | 1/2 | 2,048 of 4,096 | 2/2 | 0 / 0 |
| X, Y and Z [31, 33) | 1/8 | 14,336 of 16,384 | 8/8 | 0 / 0 |

The missing values all read as zero. The patched command also filled the omissions when rerun on the original stores, with the next pyramid level identical to fresh output. Four invalid crops left all files unchanged. The full-volume arrays matched between revisions.

The replay runs the actual predict3d CLI, CPU tiling, channel conversion, compact writes, resume and pyramid pass. It supplies a deterministic model that repeats the input as eight logits and disables GPU pausing. The controlled geometry and model isolate coverage. This does not measure model quality, GPU performance or how often the issue occurs.

## Reproduce

In a Villa clone with the [fix](https://github.com/campbelltron1/villa/tree/lasagna-predict3d-level-crop) and parent c82f1a994 available, run `PYTHON=python bash /path/to/reproduce.sh` with both files from this proof directory together. Use a Lasagna environment with CPU PyTorch and vc_reader. The script extracts both Lasagna trees into temporary directories, verifies their source hashes, and reuses the same input, checkpoint and output paths for retries. It fetches one public chunk and metadata. For offline execution set PHERC0211_LEVEL to a local copy of that level containing .zarray and 45/18/10.

On macOS arm64 the regression selection passed 27 tests and 11 subtests. From the fixed checkout in the same environment run

```sh
PYTHONPATH="$PWD/lasagna:$PWD:${PYTHONPATH:-}" python -m pytest --noconftest -q lasagna/tests/test_preprocess_cos_omezarr.py -k 'predict3d or crop'
```
