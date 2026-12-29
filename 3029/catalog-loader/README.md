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

The [script](reproduce.py) applies only the `vc_reader` changes to [main at c8f498097](https://github.com/ScrollPrize/villa/commit/c8f498097390750cf514c4029281f332ed863a15). For the one shared loader file, it keeps [#2955](https://github.com/ScrollPrize/villa/pull/2955)'s `loadCatalogIntoCache` implementation when applying [#3029](https://github.com/ScrollPrize/villa/pull/3029). The second tree adds [#3150](https://github.com/ScrollPrize/villa/pull/3150). All other changes from each of these PRs within `vc_reader` are included.

| Directory | PRs | Expected vc_reader tree |
|---|---|---|
| pair | 2955, 3029 | `78828883869cd0c9f56335d944252cdf81db5114` |
| trio | 2955, 3029, 3150 | `8fb04071a3ee8520761e2d3d6aa95512b3d9afd0` |

## Reference results

On December 27, 2026, each tree passed `test_native_catalog`, `test_native_catalog_parse`, `test_native_catalog_cache` and `test_native_sources` on macOS arm64 with AppleClang 17 at `-O0`. The trio alone ran the probe. All [seven checks](probe.expected) passed. After an atomic rename, both modes saw the new sample, the original handle still held the old sample, and removing the file left no stale offline result.

A second run on December 30, 2026 used `reproduce.py --run` on macOS arm64 with AppleClang 17 at `-O0` and a local copy of the six pinned commits. The script verified 833 files in each tree. All four tests ran and passed on each tree with no skips. On the trio, the CMake-built probe produced the seven lines in [probe.expected](probe.expected) byte for byte.

Linux remains untested. These checks cover catalog behavior only. They do not measure rendering speed or test the full reader.
