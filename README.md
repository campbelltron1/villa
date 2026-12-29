# Who closes a predict3d input when setup fails?

A direct Python call to `run_preprocess_3d` can open its own input level.
An invalid crop, an invalid device, an interrupted output callback or an
output setup error used to bypass cleanup. A long-lived caller could keep
readers open after catching these errors. The CLI supplies its own reader
and remains responsible for closing it.

## Reproduce

Run these commands at the root of a Villa clone with the Lasagna dependencies,
including PyTorch and vc_reader. Set `PYTHON` to select an interpreter. Leave
Python assertions enabled.

```bash
git fetch https://github.com/campbelltron1/villa.git refs/heads/lasagna-predict3d-input-lifetime
git fetch https://github.com/campbelltron1/villa.git refs/heads/lasagna-predict3d-input-lifetime-proof
proof_dir=$(mktemp -d)
git archive FETCH_HEAD | tar -xf - -C "$proof_dir"
bash "$proof_dir/reproduce.sh"
```

The script compares `693323015c528c2f882f7e3394647802e56e2cc5` with
`e02ebf95fd4ff3bc1915d8a899f28015eaf4a909` in temporary Git archives. It checks the
SHA-256 of two public PHerc0211 surface prediction objects, then takes a 24³
crop at ZYX (8704, 3584, 2048). For an offline run, set `PHERC0211_LEVEL` to
the directory containing the pinned `.zarray` and `45/18/10` chunk.

## What to check

The `EARLY` rows end with counts of opens, closes and pause requests. Across
compact and legacy layouts the parent closed 0 of 8 internally opened readers
before the harness cleaned them up. The fix closed 8 of 8 exactly once.
All 8 caller-supplied readers stayed open and readable in each revision.
No setup failure requested a pause. Callback and preparation faults are
injected and must reach the caller unchanged.

The remaining 30 cases per revision exercise inference, pause and cleanup.
Reader release still precedes the legacy distance transform and pyramid
construction. All 26 successful pause entries had matching exits. Four CPU
runs produced identical arrays for cos, grad_mag, nx and ny, totaling 3,456
values. The model expands the input into eight channels. The run uses real
tiling and Zarr output, a simulated pause context and no live GPU or training
process. It checks output stability only.

The final line should read `PASS fixed`.
