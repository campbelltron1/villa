# A pred_dt worker can exit while a peer waits for its lock

All eight chunks have reached the write queue, and both stop markers have been sent. What if the second writer dies inside `Queue.get()`? The first writer can be stuck waiting for the queue lock. A parent that joins the first writer before checking the second never gets to report the error. Readers share a similar lock when they check for more work.

The [change](https://github.com/campbelltron1/villa/compare/bdb0288a4707dc8ec8c7ee4d2f5b377892b72739...0b4f1e313c34f37d6b839f82f4b92e63663b42cc) waits for any process in each group to finish. Writers still drain before the reader joins. A failed process triggers cleanup of the remaining workers. There is no time limit on healthy writes.

## Results on macOS arm64

| Injected exit after 8 of 8 chunks dispatched | [Before](https://github.com/campbelltron1/villa/tree/bdb0288a4707dc8ec8c7ee4d2f5b377892b72739) | [After](https://github.com/campbelltron1/villa/tree/0b4f1e313c34f37d6b839f82f4b92e63663b42cc) |
| --- | --- | --- |
| Second writer, while receiving its third item | First join blocked, 2 chunks stored | Error named writer and code 29. Resume wrote the remaining 6 chunks. |
| Second reader, while checking the final work index | First join blocked, 8 chunks stored | Error named reader and code 31. All 8 chunks were already stored. |

The test waits for the failed process to exit, verifies the lock is still held, then interrupts the old join if it stays blocked for two seconds. That exception lets the old slab clean up. The patched code reports the error on its own. The script checks that the blocked peer was terminated, all 64 shared memory names were released, and no child or queue feeder remained. Both final arrays matched all 262,144 expected values.

## Reproduce

Save [check_worker_join.py](check_worker_join.py) outside a Villa checkout. Run it from the root of each revision above with POSIX CPython 3.12, NumPy and vc_reader available. The run here used Python 3.12.15 and NumPy 2.5.5. The script verifies the source and inputs. It uses a CPython queue hook for fault injection and a POSIX alarm as a test deadline.

```sh
python /path/to/check_worker_join.py
```

The script reads the public PHerc0211 surface prediction at level 0, ZYX (8704, 3584, 2048), using a 64³ crop with 44,491 foreground voxels. Set `PHERC0211_LEVEL` to a local level containing `.zarray` and `45/18/10` to run offline. The output goes to a temporary directory. The test uses real spawned processes and vc_reader. CPU stand-ins map background and foreground to 127 and 128 to check chunk placement and resume. It does not test CUDA, distance accuracy, the full CLI or a worker that stays alive indefinitely.
