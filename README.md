# Keep a completed prediction usable after a rejected retry

An existing prediction can become unreadable to the portable bundle validator when a new invocation of `predict3d` fails to open its input or receives a group where `--base-ref` requires an array. The failure handler used to replace `inference.json` even if the new invocation had never started writing output.

[The patch](https://github.com/campbelltron1/villa/commit/1390f78c0590296c106a5124b93ffbb8eab74969) tracks whether the invocation has published its running record. Before then it preserves a completed record and leaves unreadable or nonregular entries alone. New destinations and incomplete JSON objects still receive diagnostics. After output starts, the new invocation owns the record and failures still mark it failed or interrupted. A rejected command still raises its original error.

## PHerc0211 replay

The script checks a public 32³ cutout of PHerc0211 surface predictions at ZYX (8704, 3584, 2048), with 3,476 nonzero voxels. It checks the SHA-256 of the public level metadata and chunk, then runs the CPU CLI with a deterministic substitute model that repeats the input into eight logits. The base grid is a controlled 64³. This tests the CLI, file writes and portable bundle validator. It does not evaluate a trained model or measure GPU performance.

For each layout the script completes a run, validates it, then retries once with an invalid base reference and once with a simulated keyboard interrupt while opening the input. It compares every file with the completed run after each rejection. On the parent revision the script restores the original record after confirming each failure so the next check starts with the same completed output.

| Layout | Files | Invalid base, files changed | Interrupted open, files changed |
| --- | ---: | ---: | ---: |
| Compact, parent | 16 | 1 | 1 |
| Compact, patched | 16 | 0 | 0 |
| Legacy, parent | 54 | 1 | 1 |
| Legacy, patched | 54 | 0 | 0 |

All four parent retries changed only `inference.json` and failed validation. All four patched retries kept the bundle valid. Separate controls check failure reporting on a fresh destination and after output begins.

The change only covers errors before the running record is written. On the parent and the patch alone a conflicting compact cosine scale is detected later. [Villa #3107](https://github.com/ScrollPrize/villa/pull/3107) checks the native level before publication. Applying both changes requires keeping the additional resume arguments and using `on_output_start=start_output`.

## Run the check

In a Villa clone containing [the fix](https://github.com/campbelltron1/villa/tree/lasagna-predict3d-preserve-completed) and parent c82f1a994, use a Lasagna environment with CPU PyTorch and vc_reader. Keep both scripts together. Run `PYTHON=python bash /path/to/reproduce.sh` from the clone. This extracts the two Lasagna trees into separate temporary directories. For offline execution set PHERC0211_LEVEL to the local Zarr level directory containing .zarray and 45/18/10.

For the regression tests in the patched checkout run

```sh
PYTHONPATH="$PWD/lasagna:$PWD:${PYTHONPATH:-}" python -m pytest --noconftest -q lasagna/tests/test_preprocess_cos_omezarr.py lasagna/tests/test_inference_provenance.py -k 'predict3d or inference_provenance'
```
