# Resuming a distance channel across the GPU mask change

When the [CPU distance builder](https://github.com/ScrollPrize/villa/pull/3122) and
[mask correction](https://github.com/ScrollPrize/villa/pull/3071) are combined, both
versions of the GPU calculation identify their output as `cupy-main-u8`, version 2.
A complete chunk can pass preflight even though it was generated with the earlier
mask inversion. The [two-file change](https://github.com/campbelltron1/villa/commit/15d00797b20b1fcf145cbe932b8fa147de1a0c8f)
uses `cupy-bool` for the corrected encoder. Apply it only with both changes present.
Keep CPU `edt` version 3. For any existing GPU output labelled `cupy-main-u8`,
choose a fresh path. That label alone cannot distinguish a previously combined build
that already computed correct values.

## Reproduce

Run from a Villa clone with the Lasagna dependencies and both fork branches available.
Use a temporary directory for the three proof files.

```sh
git fetch https://github.com/campbelltron1/villa.git refs/heads/lasagna-pred-dt-encoding-resume
git fetch https://github.com/campbelltron1/villa.git refs/heads/lasagna-pred-dt-encoding-resume-proof
proof=$(mktemp -d)
git archive FETCH_HEAD | tar -xf - -C "$proof"
bash "$proof/reproduce.sh"
```

The script compares a clean merge of 5cda67290 and b7531c6e3 (cb6c54bba)
with 15d00797b. It downloads two hash-checked public objects for a 32³
PHerc0211 surface prediction starting at ZYX (8704, 3584, 2048), with
3,476 positive voxels. The crop is also the input to a deterministic
eight-channel stub. Set PYTHON to select the interpreter.

| Stored layout | Before | After | Files unchanged after rejection |
| --- | --- | --- | ---: |
| Compact | Reached output callback | Rejected | 81 |
| Legacy | Reached output callback | Rejected | 392 |

The replay evaluates the original unsigned-byte expressions and the corrected
boolean helper using NumPy and SciPy on CPU. They differed at 29,266 of 32,768
voxels. The no-target case in the old transform is implementation dependent.
These counts describe the SciPy comparison only.

For each layout the script forces GPU backend selection, seeds the old marker and
the SciPy result in place of the slab calculation, and reopens the distance channel
to check every code. The real preflight runs up to the output callback, where the
test stops a permitted resume before it writes. On the fixed revision the CLI
also rejects the old store. The script compares every file by relative path and
bytes and validates the portable bundle. The regression test exercises compatible
CPU and GPU markers. No CUDA kernels, throughput or model accuracy were tested.

Tested on arm64 macOS with Python 3.14.10, NumPy 2.5.5, SciPy 1.18.1,
PyTorch 2.15.0 and edt 3.1.2.
