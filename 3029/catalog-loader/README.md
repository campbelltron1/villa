# Reproducing the catalog loader checks

The four native catalog and source tests do not compile `store_metadata.cpp`. The [probe](cache_probe.cpp) includes the resolved file so it can call the reader's actual `catalogManifest` with a tiny local catalog. It checks whether the two reader modes share a cached manifest, notice a replacement and handle a missing file. It opens no volume.

## Run

From this directory, use Git 2.30+ and Python 3.9+. Choose a fresh output directory for each run.

```sh
work=$(mktemp -d)
python3 reproduce.py --fetch "$work/villa" "$work/check"
```

This fetches six pinned commits from ScrollPrize/villa and the Git blobs for `vc_reader` (about 10 MiB packed in the reference fetch). It reconstructs both source trees and checks the Git tree IDs and the exported bytes. It does no native build. For a local repository containing the six commits, omit `--fetch` and pass its path as the first argument. The script uses a private Git index and leaves the checkout alone.

To build and run the checks, use the same local repository with a new output path.

```sh
python3 reproduce.py --run "$work/villa" "$work/native"
```

This needs CMake 3.22+, Make, a C++20 compiler, and the CMake packages for Boost, concurrentqueue, nlohmann_json, curl, zlib and SQLite. The build uses one job, CPU only, with Python bindings and the full reader disabled. Allow loopback connections for the native catalog cache test. The runner gives the probe an empty temporary cache and directs HTTPS to an unused loopback port. Run it through the script to keep your normal cache untouched.

## Source and resolution

The [script](reproduce.py) reconstructs only `vc_reader`. Start with [main at 1ad413dc2](https://github.com/ScrollPrize/villa/commit/1ad413dc22b717e515e61c127a7864cf0bd17e91). Its reader tree matches the merge base with [#2955 at b816f2e3b](https://github.com/ScrollPrize/villa/pull/2955), so the script can apply the reader diff directly.

* **Pair.** Keep #2955's `store_metadata.cpp` when adding [#3029 at fa7d7cd65](https://github.com/ScrollPrize/villa/pull/3029). This keeps the shared catalog cache. The only reader files that differ from #2955 are `include/vc_reader/file_ownership.hpp` and `tests/cpp/test_native_source_documents.cpp`.
* **Trio.** Add [#3150 at f4347c3e7](https://github.com/ScrollPrize/villa/pull/3150). Skip its change to `catalog.hpp` because main already has the same `omeZarrVcd3d` declaration. This also keeps #2955's cache API.

| Directory | Expected vc_reader tree | Files |
|---|---|---:|
| pair | `94078911adb11eeceafb716b938ba7daeecdb832` | 834 |
| trio | `fbdff0416d3318ae2b0650a4021a5ce0f885ac03` | 834 |

## What was verified

A fresh fetch reproduced both trees on macOS arm64. Every exported file matched an independent local merge of the same revisions. This checks source resolution only. The four native tests do not exercise the source documents test, the full reader or rendering.

The [earlier inputs and native results](https://github.com/campbelltron1/villa/tree/caea33c51e1d4e426a9ec30bad2849cd38ee0246/3029/catalog-loader) use main at `c8f498097` and #2955 at `f6bba0b5e`. To reproduce those results, run the commands above from that revision in a fresh directory.

## Check HTTP cache revalidation

With an installed `vc_reader` Python binding, run this separate diagnostic from here.
It uses a temporary cache and a loopback server. Allow direct connections to
`127.0.0.1` if you use a proxy.

```sh
python3 revalidate.py /path/to/villa/vc_reader/tests/fixtures/training/catalog.json
```

The server alternates between the PHerc0009B fixture (A) and a copy with segment
`20250919125754` removed (B). The first case interrupts a gzip download of B.
The probe reports whether the reader retries automatically or warns and needs
another load. Both paths must send A's ETag again, accept a 304 without rewriting
the cached catalog and serve the next read without another request.

The other two cases download B in full, then switch the server back to A.
For a tagged B, the server first replies to a conditional request with a 304
that omits the ETag. The reader must keep B's file and tag, update the check
time and send B's tag again when A returns. For an untagged B, the reader
must discard A's old tag and make the next request unconditionally.

Both cases should restore the segment. `stale B after 304` means the reader
sent A's tag while it had B on disk and kept the wrong catalog. By default
the script reports that outcome and exits successfully. Add `--strict` to
make it exit with status 1 if the segment is still missing.

### Check a cache left by an earlier reader

A reader that drops obsolete tags on new downloads can still inherit B on
disk with A's tag. Run the upgrade check independently of the download check.

```sh
python3 revalidate.py --legacy --strict /path/to/villa/vc_reader/tests/fixtures/training/catalog.json
```

The probe seeds two expired temporary caches. Both contain B. One has A's
tag and the control has no tag. A malformed response must warn and leave
the cached files untouched. The next ordinary load can restore A with an
unconditional GET. Sending A's tag instead gets a 304 and leaves B on disk.
The probe also checks that a subsequent refresh sends A's tag, the 304
keeps the file in place and fresh reads make no requests.

The control must always recover. Omit `--strict` to report a stale legacy
cache without failing the command. If your reader shows this problem, pass
a new, empty `cache_dir` to `Catalog.load` while online and reuse that
directory after a successful download. The probe never edits your cache.

### Check invalid 304 responses

```sh
python3 revalidate.py --invalid-304 --strict /path/to/villa/vc_reader/tests/fixtures/training/catalog.json
```

The loopback server deliberately sends a 304 even when the reader sent no
validator or the response names a different catalog. With an empty cache,
the load must fail. With expired B on disk, the reader should warn, return
B without updating its check time or tag, then fetch A on the next ordinary
load. A valid conditional 304 without an ETag should still make B fresh.

`marked B fresh` on any of the three invalid responses means the next
ordinary load skipped the server. If the report also says `refresh kept B`,
the reader sent A's tag for B. Even a forced refresh then missed segment
`20250919125754`. Use a new cache directory as above. Omit `--strict` to
report all cases without failing on accepted invalid responses.

### Check a moving catalog URL

```sh
python3 redirects.py --strict /path/to/villa/vc_reader/tests/fixtures/training/catalog.json
```

The loopback server changes where `/current.json` points. The old file
lacks segment `20250919125754`. The new file contains it. Each file has
its own revision counter, so both can have ETag `"1"`. The server returns
304 only when the request tag matches the file it actually serves.

The probe compares `refresh=True` with a cold load of the same URL. It also
checks the cached bytes and a fresh read without network traffic. A 304
followed by a missing segment means the reader reused the previous file.
The controls keep the destination fixed or give the new file a different
tag. Omit `--strict` to see the results without failing on stale refreshes.
