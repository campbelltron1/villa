# Render comparison for villa PR #3029

For #2955 and the combined build, see the [two catalog sessions, per-render records and checker](catalog/). The default commands below still run the original three methods.

Times one saved-surface render through VC3D's `CommandLineToolRunner`, from `execute()` to `toolFinished`, for three methods on the same stored geometry:

- **A:** the renderer and runner at the merge base, `f182f60bde29`.
- **B:** the PR head, `fa7d7cd65ae3`, with no CT revision set (no reuse).
- **C:** the PR head with an immutable CT revision set (chunk reuse).

A/B is the catalog-open change. B/C is reuse. Each repeat renders a first export, then a one-vertex edit, a brush edit and a 25% edit, each followed by an undo. A, B and C must match file for file (SHA-256, every pyramid level) or the run stops.

## Data

Rule: scrolls with a tifxyz segment on a 7.5 to 10 um volume, in sample ID order, taking the segment with the lower-median width x height. The rendered region is the centre, at most 2048 x 2048, with 33 slices. `catalog_select.py` prints the picks. The catalog can change, so `fetch.py` pins the segments used: PHerc0172 `20251207123912`, PHerc0332 `20240711124827` and PHerc0800 `20251028220042`.

`results/` has the raw timings, including PHerc0841. That scroll used a stored 1,100 x 1,100 fixture that these scripts do not rebuild.

## Run (macOS, Apple silicon)

Needs Homebrew Qt 6, OpenCV, Boost, libomp, Eigen, SQLite, OpenSSL and nlohmann-json, plus a Python environment with villa's `vc_object_store`, `numpy`, `tifffile`, `zarr` and `Pillow`.

    W=$PWD/work-dir; mkdir -p "$W/data"
    bash build.sh /path/to/villa "$W"      # the clone must contain both commits
    curl -o metadata.json.gz https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/metadata.json
    python fetch.py metadata.json.gz "$W/data"
    for c in c0800 c0332 c0172; do
      python bench.py "$W" setup $c
      python bench.py "$W" prewarm $c      # untimed, downloads the CT it needs
      python bench.py "$W" run $c 1 4      # repeats 1 to 4
    done
    python summarize.py "$W"               # TABLE.md, summary.json, panels/

Checked on 24 Dec 2026 by fetching the surfaces again and running setup, warm-up and one repeat for PHerc0800 with these scripts: all files matched and the reuse counts were the same as in `results/`. That check used binaries that were already built. `build.sh` is a tidied copy of the original build script and has not been run in this form.

The machine should be otherwise idle. Memory pressure slowed 26 of the 462 published renders.
