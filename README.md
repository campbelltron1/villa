# Recover from a pred_dt worker exit during dispatch

What happens if a writer dies before the last batch reaches the GPU? With 32 slots and 64 chunks, the reader needs slots returned by a writer. If the only writer exits after returning two slots, dispatch runs out of inputs at chunk 34. The final join cannot report the failure because the parent is still waiting for input.

This replay uses the public PHerc0211 surface prediction, level 0, chunk 45/18/10. It checks the descriptor and chunk digests and reads a 64³ crop starting at ZYX (8704, 3584, 2048). The crop has 44,491 foreground voxels. It runs the slab code with real spawned processes, shared memory and vc_reader. The CPU stand-ins map background and foreground to 127 and 128. This isolates queue handling and resume. It does not test EDT accuracy, CUDA, or the full CLI.

## Observed on Apple silicon with Python 3.12

| Injected exit | Before | After | Resume with two readers and two writers |
| --- | --- | --- | --- |
| Writer exits with code 23 on its third item | 34 dispatched, 2 saved | Error names the writer and code 23 | 62 dispatched, 64 saved |
| Reader exits with code 17 at startup | 0 dispatched, 0 saved | Error names the reader and code 17 | 64 dispatched, 64 saved |

Before the change, the harness interrupted the unbounded wait after two seconds on an empty queue. It verified the failed process had exited and found one peer and 64 shared memory buffers still present. It then cleaned them up. With the change, the slab released its resources before returning the error. Neither case left any live children, queue feeder threads or named buffers. Both resumed arrays matched all 262,144 expected values.

## Reproduce

Save [check_worker_exit.py](check_worker_exit.py) outside a Villa checkout. From the repository root, run the command below on each revision. Use a POSIX system with Python 3.12, NumPy, vc_reader and access to the public S3 bucket. An optional PHERC0211_LEVEL environment variable can point to the same local level with .zarray and 45/18/10. The script verifies the input and source digests.

```sh
python /path/to/check_worker_exit.py
```

The baseline is [0764db3e8](https://github.com/campbelltron1/villa/tree/0764db3e84098eba03c29b98c65db638e4b2f8d7). The [follow-up](https://github.com/campbelltron1/villa/commit/076dd94d336731cd589fb47e9026b8d0f66883e4) is 076dd94d3.
