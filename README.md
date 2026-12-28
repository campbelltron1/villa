# Preserve completed Lasagna runs on invalid worker counts

A predict3d retry with zero slots per GPU or a negative prefetch worker
count can turn a completed run into a failed one. The tiled runner detects
the error after the output is open. This change checks the same bounds
before the CLI or Python entry point reads the checkpoint. Zero prefetch
workers still selects automatic scheduling.

## Reproduce

Use a Villa checkout with the Lasagna test dependencies, including PyTorch
and vc_reader. Run these commands at its root. The check uses temporary Git
archives and leaves the working tree untouched.

```bash
git fetch https://github.com/campbelltron1/villa.git refs/heads/lasagna-predict3d-worker-validation
git fetch https://github.com/campbelltron1/villa.git refs/heads/lasagna-predict3d-worker-validation-proof
proof_dir=$(mktemp -d)
git archive FETCH_HEAD | tar -xf - -C "$proof_dir"
bash "$proof_dir/reproduce.sh"
```

The script compares `db26a3f23f70fe89ad52ef0be0506b7b11c647a5` with its
parent `c82f1a99488f2143cff24b4feeeb8143bcfa3f22`. It checks SHA-256 for
two public PHerc0211 surface objects, then reads a 24 × 24 × 24 crop at
ZYX (8704, 3584, 2048). To use a local copy, set `PHERC0211_LEVEL` to the
directory containing the pinned metadata and chunk. Set `PYTHON` to choose
an interpreter and leave assertions enabled.

The CPU fixture expands the input into eight channels in place of learned
model outputs. It exercises real tiling, reductions, Zarr writes, provenance
and bundle validation. It does not evaluate model quality or GPU execution.

## Observed results

The script tests slot counts of 0 and -1 and a prefetch worker count of -1.
It runs each case on a fresh path and on a separate copy of a completed run,
in both compact and legacy layouts.

- Before the change all six retries changed the completed record to failed.
  A legacy retry also created a backup. The six fresh runs left 8 or 22 files.
- With the change all 12 calls exit with code 2 before loading a model. The
  six completed bundles pass validation with all 240 files byte-identical.
  None of the fresh paths exists after the call.
- For valid (slots, prefetch) settings of (1, 0), (2, 1) and (3, 2), all
  5,184 values across cos, grad_mag, nx and ny matched the original outputs.

A successful check ends with `PASS fixed`.
