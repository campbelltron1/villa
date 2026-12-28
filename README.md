# Partial XY cells in Lasagna’s prediction distance writer

The GPU pipeline uses a host process to downsample and write its encoded distances. On an odd-width plane, resizing to the floor of the width divided by the scale stretches all cells in that core and can leave an empty border. The output grid rounds up, so the last cell needs its own average of the remaining pixels. Changing the target to a ceiling alone would still move the other cell boundaries.

The [patch on the CPU branch](https://github.com/campbelltron1/villa/compare/5cda6729010aae62612b038872a23524c76ff016...b41b5bef5501d9c197cd3ed0e8e70e754e551a52) shares its existing sampler with the GPU writer. It rejects version 2 GPU resumes when either XY dimension has a remainder at the requested scale. Start a fresh output in that case. The CPU marker and aligned GPU marker stay unchanged.

## PHerc0211 replay

These are dense cuts of the public level 0 surface prediction starting at ZYX (8704, 3584, 2048). Each cut is an independent input volume. The coordinate is inside the scroll volume. The experiment tests real prediction values under controlled boundary conditions, without estimating how often the failure occurs on whole scrolls.

| Input ZYX | Scale | EDT width | Saved chunks before | Wrong before | Of which zero | Wrong after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 × 32 × 32 | 2 | 16 or 32 | 8/8 | 0 | 0 | 0 |
| 32 × 31 × 29 | 2 | 16 | 8/8 | 1,297 | 480 | 0 |
| 32 × 31 × 29 | 2 | 32 | 8/8 | 2,127 | 480 | 0 |
| 32 × 17 × 17 | 2 | 16 | 8/8 | 0 | 0 | 0 |
| 32 × 17 × 17 | 2 | 32 | 2/8 | 864 | 272 | 0 |
| 32 × 28 × 28 | 8 | 32 | 1/1 | 54 | 28 | 0 |

At 31 × 29, resuming skipped all the work despite the errors. At 17 × 17 and width 32, resuming repeated the work and still missed the six edge chunks. Width 16 left a separate one-pixel tail that the old writer handled correctly. All patched outputs stored every chunk, skipped completed work and reconstructed the far corner after removing that chunk from the temporary copy. The CPU path agreed throughout.

The reference finds the nearest opposite-class voxel with SciPy cKDTree, encodes the distance, samples Z and averages each XY cell independently with the OpenCV uint8 tie rules. The replay runs the planner, spawned reader and writer, shared memory and actual Zarr stores. It uses NumPy and SciPy in place of CUDA, with a 48-voxel halo and a controlled free-memory value. Output chunks are 8³ at scale 2 and 4³ at scale 8. It does not run model inference or measure GPU performance.

## Reproduction

Save [check_edges.py](check_edges.py) and [reproduce.sh](reproduce.sh) together outside a Villa clone. From its root, use a Python environment with NumPy, SciPy, OpenCV, edt and vc_reader. Use a recent Git with merge-tree support and a configured local author. The script combines [the CPU branch](https://github.com/ScrollPrize/villa/pull/3122) with [the encoder](https://github.com/ScrollPrize/villa/pull/3071) and [the writer drain change](https://github.com/ScrollPrize/villa/pull/3196) on both sides to isolate sampling. It creates local Git objects without switching branches or updating any branch ref.

```sh
git fetch https://github.com/ScrollPrize/villa.git refs/pull/3071/head refs/pull/3122/head refs/pull/3196/head
git fetch https://github.com/campbelltron1/villa.git refs/heads/lasagna-pred-dt-partial-cells
bash ../reproduce.sh
```

The script uses pinned commits and checks the merged preprocessing module, encoder and two public S3 objects by SHA-256. To run offline, point PHERC0211_LEVEL at the local level containing .zarray and 45/18/10. Tested on macOS arm64 with Python 3.14, NumPy 2.5.5, SciPy 1.18.1 and OpenCV 5.1.0.

The patch’s standalone writer test calls the signature in #3122. If #3196 lands first, apply [the test-only adjustment](after-3196-test.patch) to remove the obsolete stop event from the call. The replay already uses the combined pipeline directly.
