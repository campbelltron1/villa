# GPU owner recovery during predict3d

The [predict3d cleanup change](https://github.com/campbelltron1/villa/tree/ae0cf095af3005deb64f68b4844af0387eb60f87)
pairs every successful pause entry with an exit. The GPU pause manager also
needs to resume the previous owner if its server fails to start or close.
Python skips the exit method when entry fails. A close error used to skip
the resume call. Reusing the same context could also resume a stale owner.

## Reproduce

In a Villa clone with the Lasagna dependencies, including PyTorch and
vc_reader, run the following from the repository root.

```bash
git fetch https://github.com/campbelltron1/villa.git refs/heads/lasagna-predict3d-pause-recovery
git fetch https://github.com/campbelltron1/villa.git refs/heads/lasagna-predict3d-pause-recovery-proof
proof_dir=$(mktemp -d)
git archive FETCH_HEAD | tar -xf - -C "$proof_dir"
bash "$proof_dir/reproduce.sh"
```

The script compares `693323015c528c2f882f7e3394647802e56e2cc5` with its parent
`ae0cf095af3005deb64f68b4844af0387eb60f87` in temporary Git archives.
Set `PYTHON` to choose the interpreter and leave assertions enabled.
The script verifies SHA-256 for two public PHerc0211 surface objects.
Set `PHERC0211_LEVEL` to the directory containing the pinned metadata
and chunk to run offline.

## Results

Using the same 24 × 24 × 24 crop at ZYX (8704, 3584, 2048), the check
runs the pause manager with a simulated owner, client and local server.
It injects errors at server startup, model load, calibration, distance
calculation, tiling, reader close, pyramid construction and server close.
Each original exception must reach the caller. Cases cover both layouts
and both reader ownership modes. Reader close errors apply only to owned
readers.

- The earlier version sent 26 resume requests for 34 acknowledged pauses.
  All eight misses came from server startup or close failures.
- The combined change sent exactly one resume per acknowledged pause in
  all 34 cases. Borrowed readers remained readable.
- Four successful CPU runs produced identical arrays for cos, grad_mag, nx
  and ny, totaling 3,456 values. The model expands the input to eight channels.
  The test uses real tiling and Zarr output. It exercises no live sockets,
  training process or GPU and makes no claim about accuracy.

The comparison ends with `PASS fixed`. The branch also includes unit tests
for reusing a context when the next owner is absent or already paused.
The [first comparison](https://github.com/campbelltron1/villa/tree/92fabd3fdfb129407d7dd5f5ed9fdcbdcce8088f)
covers the separate predict3d call-site changes.
