# Reproducing the #2955 render comparison

Run `python3 catalog/check.py` from [render-comparison](..) to check both December 24 sessions. It reads the included timing records using only the Python standard library. No build, volume download or GPU is needed.

| Time ratio, median over 18 edit and undo steps | [Session 1](ABCD.jsonl) | [Session 2](ABDE.jsonl) |
|---|---:|---:|
| Base / #2955 (A/D) | 1.592 | 1.844 |
| Base / #3029 full (A/B) | 1.393 | 1.513 |
| #2955 / #3029 full (D/B) | 0.855 | 0.820 |
| Base / combined (A/E) | — | 1.807 |
| Combined / #2955 (E/D) | — | 1.072 |

Each entry is a ratio of elapsed seconds. For example, 0.820 means #2955 took 82% as long as #3029 with reuse off. Compare methods **within** a column. These were two sessions on one busy Apple silicon Mac with cached CT, 33 layers, four render threads and no ThinLTO.

## What the records show

Each session covers PHerc0800, PHerc0332 and PHerc0172. Each of six repeats starts with an export, then a one-vertex edit, a brush edit and a 25% edit, each followed by an undo. The runner alternates forward and reverse method order by repeat. The checker verifies all 504 records per session, including the initial exports. For timing, it excludes initial exports, pairs times within each repeat, takes the median of the six ratios at each step, then the median of the 18 step medians.

The runner compares every file by relative path and SHA-256, including all pyramid levels. Each row retains the file count, the SHA-256 of that sorted JSON manifest and the original comparison flag. The checker verifies these recorded digests across methods and repeats, including that undo restores the initial output. It also checks that the CT cache file count stayed constant. The output volumes themselves are not included.

The JSONL files retain the original per-render seconds and omit machine telemetry and timestamps. The added `slowed` flag marks a macOS background-priority event for the renderer during the run, with a one-second margin on either side. The checker also prints a sensitivity check dropping a whole four-method group whenever any method was flagged. That leaves 65 of 108 edit/undo groups in session 1 and 59 in session 2. The E/D ratio moves from 1.072 to 1.020, so the data do not isolate a cost from the renderer itself.

## Run a new comparison

Use the [parent directory's dependencies](../README.md#run-macos-apple-silicon), Python 3.11 or newer and a fresh working directory. Run from `3029/render-comparison`. The Villa clone must have all three commits in [build.sh](../build.sh). If necessary, fetch the two PR heads from ScrollPrize/villa first.

| Method | Source | CT revision |
|---|---|---|
| A | Common base `f182f60bde29` | Off |
| B | #3029 `fa7d7cd65ae3` | Off |
| C | Same executable as B | Immutable, reuse enabled |
| D | #2955 `f6bba0b5e6f2` | Off |
| E | #3029 with all five files changed by #2955 taken from D, including `store_metadata.cpp` | Off |

```bash
set -eu
V=/path/to/villa
W="$(mktemp -d)"
JOBS=1 bash build.sh "$V" "$W" catalog
curl -fL -o "$W/metadata.json.gz" https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/metadata.json
python3 fetch.py "$W/metadata.json.gz" "$W/data"
checks="$PWD/catalog/surfaces.sha256"
(cd "$W/data" && shasum -a 256 -c "$checks")

for methods in ABCD ABDE; do
  for cell in c0800 c0332 c0172; do
    python3 bench.py "$W" setup "$cell" --methods "$methods"
    python3 bench.py "$W" prewarm "$cell" --methods "$methods"
    for rep in 1 2 3 4 5 6; do
      python3 bench.py "$W" run "$cell" "$rep" "$rep" --methods "$methods"
    done
  done
done
python3 catalog/check.py "$W"
```

Prewarming downloads CT data. The surface checksums cover the twelve inputs read by setup. Remote catalog and CT contents can change. Each session writes separate results under `$W/work/METHODS/CELL`. A fresh run reports all repeats only, since the historical priority flags apply only to the archived runs.

For this release the four source exports were compared file by file with the original build inputs. Setup regenerated the original geometry arrays on all three surfaces. The updated driver was tested with stand-in render commands. The timings above are from the original runs. The packaged build and full renders have not been rerun.
