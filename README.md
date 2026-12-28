# Check the input scale of shallow Lasagna predictions

A 1 × 32 × 32 volume is still one slice deep after sampling every fourth
voxel. In both compact and legacy output the original planner chose level
zero. It wrote 256 channel values into space for 4,096. The resulting
bundle passed portable validation with the other 3,840 values zero.

[The change](https://github.com/campbelltron1/villa/commit/3d333776f85fb7b2d2ebb47f592a6d5c5886a237)
uses the first exact pyramid shape across Z, Y and X in the planner and
inference record. Shapes outside that pyramid retain the old depth estimate.
Only corrected input strides need a new store attribute. Use a fresh output
path if an existing store uses the old scale.

## Reproduce

Run from a Villa clone with the Lasagna test environment, PyTorch, and
vc_reader available. Set PYTHON to select the interpreter. This reads the
public PHerc0211 surface prediction metadata and one chunk, verifying both
SHA-256 digests. For offline use set PHERC0211_LEVEL to the level directory
containing `.zarray` and `45/18/10`.

```bash
fork=https://github.com/campbelltron1/villa.git
git fetch "$fork" refs/heads/lasagna-predict3d-input-scale
git fetch "$fork" refs/heads/lasagna-predict3d-input-scale-proof
proof=$(mktemp -d)
git archive FETCH_HEAD | tar -xf - -C "$proof"
bash "$proof/reproduce.sh"
```

The dense base comes from ZYX (8704, 3584, 2048) with depths 1, 5, 6 and 8
and 32 × 32 in plane. The input is every fourth voxel along each axis.
The CPU model stub repeats the input into eight logits. This checks planning,
tiling, export and resume behavior. It makes no claim about model quality.

The control runs the parent commit with the subsampled array as its own
base reference and `--base-scale 2`. Its padded base has an unambiguous
stride of four. The comparison uses the real dense shape as the base
reference and checks all four native channels against that control.
Expect eight EXACT rows totaling 3,584 values, two crop checks, two
successful corrected reruns and two compatible old outputs. Four STALE
rows check that rejecting an incompatible retry preserves every byte.
Depth six is important because both strides three and four round to level
two, even though their gradient units and crop coordinates differ.

## Combining branches

The replay above needs only the input-scale branch. To apply the change on
top of a second branch, start with the tree from merging that branch with
the [parent](https://github.com/ScrollPrize/villa/commit/c82f1a99488f2143cff24b4feeeb8143bcfa3f22).
Apply only the corresponding patch with `git apply --index`.

- `after-resume.patch` uses [#3107](https://github.com/ScrollPrize/villa/pull/3107)
  at a87446fad and its existing preflight error handling for store attributes.
- `after-crop.patch` preserves the empty crop check on the
  [crop branch](https://github.com/campbelltron1/villa/commit/a7644ee22d4e7eda27cdb29f9c4728ed4a74536b).
- `after-pred.patch` keeps the separate prediction distance checks on the
  [pred_dt branch](https://github.com/campbelltron1/villa/commit/e71bb3e71cf94cece14770d4c071d1708fa85a21).

Each patch is an alternative to the input-scale commit on its specified
base. The [failure logging change](https://github.com/ScrollPrize/villa/pull/3126)
at 3a574aea0 merges directly.
