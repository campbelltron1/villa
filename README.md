# A missing prediction chunk can be one voxel from a surface

The same PHerc0211 prediction produced different distance fields when the Zarr writer omitted all-zero chunks. The [slab planner in #3071](https://github.com/ScrollPrize/villa/blob/b7531c6e379a518501e7f0b15318969f3904eb31/lasagna/preprocess_cos_omezarr.py#L827-L854) checks the stored chunks inside the core before it reads the halo. The outside of a surface should have codes from 80 through 127. If a core gets skipped, reopening the output gives the fill value 0 instead.

## Reopened output on a 32³ crop

At level 0, ZYX (8704, 3584, 2048), the crop contains 3,476 predicted surface voxels. Using 8³ chunks, the explicit store has 64 chunks and the sparse store has 31. The two decode byte for byte identically. The output chunk size stays at 8³, scale is 1 and overlap is 48. Only the memory value supplied to the planner varies.

| EDT core width | Sparse output chunks stored before | Incorrect zeros before | Incorrect values after |
| --- | ---: | ---: | ---: |
| 8 | 31/64 | 16,896 | 0 |
| 16 | 48/64 | 8,192 | 0 |
| 32 | 64/64 | 0 | 0 |

The omitted codes ranged from 104 to 127. At crop coordinate (0, 16, 30) the expected code was 127. Both smaller widths returned 0 there. Explicit input matched at every width. The [#3122 CPU path](https://github.com/ScrollPrize/villa/blob/5cda6729010aae62612b038872a23524c76ff016/lasagna/preprocess_cos_omezarr.py#L816-L875) matched both inputs at all 32,768 positions.

The [candidate change](https://github.com/campbelltron1/villa/compare/b7531c6e379a518501e7f0b15318969f3904eb31...29128d8191365b2630d8c923268ff32ef2e96323) treats absent chunks as the Zarr fill, as the CPU path does. It schedules incomplete output and checks the decoded window including the halo. A uniform window gives 80 for background or 175 for foreground without uploading it or calling EDT. Mixed windows use the existing encoder. This adds a host scan and can increase I/O and output storage for sparse inputs. The interpretation of missing chunks matters if a dataset uses them to indicate unknown coverage.

After the change, both input layouts wrote all 64 chunks and the completed stores resumed without any further dispatch. A separate empty 16³ cut wrote all 4,096 codes as 80 even when zero input chunks were stored. A 128 × 8 × 8 cut spanning empty and mixed windows matched all 8,192 reference codes.

## Reproduce

Save [check_sparse.py](check_sparse.py) outside the checkout. From a Villa clone, fetch the CPU source and the two revisions to test. Use two fresh worktree paths.

```sh
git fetch https://github.com/ScrollPrize/villa.git refs/pull/3122/head
git show 5cda6729010aae62612b038872a23524c76ff016:lasagna/preprocess_cos_omezarr.py > ../cpu-3122.py
git fetch https://github.com/campbelltron1/villa.git refs/heads/lasagna-pred-dt-sparse-fill
git worktree add --detach ../sparse-before b7531c6e379a518501e7f0b15318969f3904eb31
git worktree add --detach ../sparse-after 29128d8191365b2630d8c923268ff32ef2e96323
(cd ../sparse-before && python ../check_sparse.py ../cpu-3122.py)
(cd ../sparse-after && python ../check_sparse.py ../cpu-3122.py)
```

Tested on macOS arm64 with CPython 3.14, NumPy, SciPy, edt and vc_reader. The script checks the slab sources, encoder and two public S3 objects by SHA-256. Set PHERC0211_LEVEL to a local level containing `.zarray` and `45/18/10` for offline use. Temporary stores are removed on exit. A POSIX alarm bounds the run.

The script loads the relevant functions from each source, runs the planner, spawns one reader and one writer, then checks stored coordinates and reopened values against nearest opposite-class distances from a SciPy cKDTree. NumPy and SciPy stand in for CuPy and cupyx. To isolate [the writer shutdown race](https://github.com/ScrollPrize/villa/pull/3196), the test lets the writer drain to the existing queue sentinel. These are controlled small tiles on real data. The replay does not measure CUDA execution, default tile sizes on a device, whole-scroll incidence, throughput or downstream fitting quality.
