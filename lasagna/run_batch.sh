#!/usr/bin/env bash
# run_batch.sh — Run the full lasagna pipeline on all matching label TIFFs.
#
# Usage:
#   ./run_batch.sh <output_root> <input_tifs...>
#
# Example:
#   ./run_batch.sh ./batch_output ../kaggle_dataset/labels/sample_*_surface.tif
#
# Sample names (basename without .tif and optional _surface) must be unique
# within the batch. Before starting workers, the launcher creates the sample
# directories and checks that no sample path passes through another sample,
# even via symlinks. Keep input TIFFs and links used to reach them outside
# all sample directories. Logs written by this run must not link to any
# input TIFF or either stats file, including stats this batch will create.
# A rejected batch can leave empty directories.
# Without final labels, any existing stats.json or fit_data_stats.json must
# contain a JSON object. Resume at label conversion only after fit_data wrote
# its stats and all four TIFFs. An interrupted export needs stats.json and
# the original input to repeat step 5. Inspect conflicting outputs first.
# Each sample gets its own output directory:
#   <output_root>/sample_00033/
#     ├── winding.zarr
#     ├── normals.zarr
#     ├── work/           (intermediate files from prep2)
#     ├── fit_output/     (model.pt, snapshots)
#     ├── vis/            (OBJ/MTL/PNG visualization)
#     ├── stats.json      (analysis results)
#     ├── fitted.zarr     (dense normal/winding/validity/density volumes)
#     ├── fitted_tif/     (same as fitted.zarr but as multi-layer TIFs)
#     ├── fit_data_stats.json (written after the fitted volumes)
#     ├── unet_labels/    (UNet training labels: cos, grad_mag, dir_{z,y,x}, validity)
#     └── logs/
#         ├── prep1.log
#         ├── prep2.log
#         ├── fit.log
#         ├── analyze.log
#         ├── fit_data.log
#         └── unet_labels.log

set -euo pipefail

# --- Configuration -----------------------------------------------------------
MAX_JOBS=4
OMP_THREADS=1          # threads per vc_ngrids/vc_gen_normalgrids call
SRC="${SRC:-$(cd "$(dirname "$0")/.." && pwd)}"

# --- Args ---------------------------------------------------------------------
if [[ $# -lt 2 || -z "$1" ]]; then
    echo "Usage: $0 <output_root> <input_tifs...>"
    echo "  e.g. $0 ./batch_output ../kaggle_dataset/labels/sample_*_surface.tif"
    exit 1
fi

OUTPUT_ROOT="$1"; shift

# Set the caller's label directly so even trailing newlines survive.
set_sample_label() {
    local base="${1##*/}"
    base="${base%.tif}"
    label="${base%_surface}"
}

# Validate the whole batch before any worker can write or skip a sample.
labels=()
for input_tif in "$@"; do
    set_sample_label "$input_tif"
    if [[ -z "$label" || "$label" == . || "$label" == .. ]]; then
        printf 'Invalid sample directory for %q\n' "$input_tif" >&2
        exit 1
    fi
    labels+=("$label")
done

# Pass the original paths on fd 3 so the names and paths together cannot
# exceed the argument size limit. Keep stdin for the Python script.
printf '%s\0' "$@" | python3 -IS - "$OUTPUT_ROOT" "${labels[@]}" 3<&0 <<'PYTHON'
import json
import os
import sys
from pathlib import Path
from stat import S_ISLNK

root, *labels = sys.argv[1:]
stats_names = ("stats.json", "fit_data_stats.json")
with os.fdopen(3, "rb") as stream:
    inputs = stream.read().split(b"\0")
if len(inputs) != len(labels) + 1 or inputs.pop() != b"":
    sys.exit("Incomplete batch input list")

# Catch repeated names before creating anything. Keep the macOS ASCII case check.
names = set()
for label in labels:
    key = os.fsencode(label)
    if sys.platform == "darwin":
        key = key.lower()
    if key in names:
        sys.exit(f"Duplicate sample directory: {label!r}")
    names.add(key)

# Let the output filesystem resolve symlinks and Unicode spelling differences.
destinations = {}
for label in labels:
    path = os.path.join(root, label)
    try:
        os.makedirs(path, exist_ok=True)
        stat = os.stat(path)
    except OSError as exc:
        sys.exit(f"Cannot prepare sample directory: {exc}")
    key = stat.st_dev, stat.st_ino
    if key in destinations:
        sys.exit(f"Duplicate sample directory: {label!r} and {destinations[key]!r}")
    destinations[key] = label


def check_route(source, own_label=None):
    # Resolving just the final path would miss a link inside a store that
    # another worker replaces. Follow each link from its containing directory.
    pending = list(reversed(Path(source).absolute().parts))
    parent = Path()
    while pending:
        path = parent / pending.pop()
        info = path.lstat()
        if S_ISLNK(info.st_mode):
            pending.extend(reversed(Path(os.readlink(path)).parts))
            continue
        label = destinations.get((info.st_dev, info.st_ino))
        if label is not None and label != own_label:
            kind = "Input" if own_label is None else "Sample directory"
            sys.exit(f"{kind} {source!r} and sample directory {os.path.join(root, label)!r} overlap")
        parent = path


def has_stats(path, stage):
    if not os.path.lexists(path):
        return False
    try:
        valid = path.is_file() and isinstance(json.loads(path.read_text()), dict)
    except (ValueError, RecursionError):
        valid = False
    if not valid:
        sys.exit(f"Invalid {stage} results at {path}. Inspect the export before retrying.")
    return True


def pending_logs(sample, source):
    # Match run_sample's resume checks, including a broken validity link.
    if os.path.lexists(sample / "unet_labels/validity.tif"):
        return ()

    # Training filters fitted samples using the analysis stats when present.
    analyzed = has_stats(sample / "stats.json", "analysis")

    # fit_data writes winding.tif second, then validity, density and finally
    # the stats. Never overwrite an apparently finished but inconsistent fit.
    store = sample / "fitted.zarr"
    tifs = sample / "fitted_tif"
    if has_stats(sample / "fit_data_stats.json", "fit_data"):
        if not store.is_dir():
            sys.exit(f"Missing fit_data store {store}. Inspect the export before retrying.")
        for name in ("normal", "winding", "validity", "density"):
            path = tifs / f"{name}.tif"
            if not path.is_file() or not path.stat().st_size:
                sys.exit(f"Missing or empty fit_data output {path}. Inspect the export before retrying.")
        return ("unet_labels",)

    if os.path.lexists(store) or os.path.lexists(tifs):
        if not analyzed or not os.path.isfile(source):
            sys.exit(f"Incomplete fit_data export in {sample}. Retrying step 5 requires "
                     f"{sample / 'stats.json'} and input {source!r}.")
    if analyzed:
        return ("fit_data", "unet_labels")
    return ("prep1", "prep2", "fit", "analyze", "fit_data", "unet_labels")


def check_log(log, protected_files):
    # Resolve links through e.g. work/.. even before mkdir -p.
    target = Path(os.path.realpath(log))
    try:
        info = target.stat()
    except FileNotFoundError:
        # A later stage can open the log after an earlier one wrote stats.
        # No inode yet, so check the sample directory and filename.
        name = target.name.lower() if sys.platform == "darwin" else target.name
        if name not in stats_names or not target.parent.is_dir():
            return
        parent = target.parent.stat()
        if (parent.st_dev, parent.st_ino) in destinations:
            sys.exit(f"Log {str(log)!r} would overwrite checkpoint {str(target)!r}")
        return
    protected = protected_files.get((info.st_dev, info.st_ino))
    if protected is not None:
        sys.exit(f"Log {str(log)!r} would overwrite {protected}")


try:
    # Shell redirection truncates the file before the stage can check it.
    # Include checkpoints of other workers, even those only checking labels.
    protected_files = {}
    for label in labels:
        sample = Path(root) / label
        check_route(os.path.join(root, label), label)
        for name in stats_names:
            path = sample / name
            if path.is_file():
                info = path.stat()
                protected_files[info.st_dev, info.st_ino] = f"checkpoint {str(path)!r}"

    for source in map(os.fsdecode, inputs):
        # Resuming a completed sample does not require its original TIFF.
        try:
            info = os.stat(source)
        except FileNotFoundError:
            continue
        check_route(source)
        protected_files[info.st_dev, info.st_ino] = f"input {source!r}"

    for label, source in zip(labels, map(os.fsdecode, inputs)):
        sample = Path(root) / label
        stages = pending_logs(sample, source)
        if not os.path.lexists(sample / "logs"):
            continue
        for stage in stages:
            check_log(sample / "logs" / f"{stage}.log", protected_files)
except OSError as exc:
    sys.exit(f"Cannot check batch path: {exc}")
PYTHON

# Ensure vc tools are on PATH
export PATH="$PATH:${SRC}/volume-cartographer/build/bin/"
export OMP_NUM_THREADS="$OMP_THREADS"

echo "Found $# samples to process (max $MAX_JOBS parallel)."

# --- Per-sample pipeline function ---------------------------------------------
run_sample() {
    local output_root="$1"
    local input_tif="$2"
    local label
    set_sample_label "$input_tif"

    local outdir="${output_root}/${label}"
    local logdir="${outdir}/logs"
    mkdir -p -- "$logdir" "${outdir}/work"

    # Skip logic: three-tier
    local marker="${outdir}/unet_labels/validity.tif"
    if [[ -e "$marker" || -L "$marker" ]]; then
        python "${SRC}/lasagna/fitted_to_unet_labels.py" --check-only \
            --input "${outdir}/fitted.zarr" \
            --output-dir "${outdir}/unet_labels" || {
                echo "[${label}] FAILED at unet_labels. Inspect or move the existing labels before retrying." >&2
                return 1
            }
        echo "[${label}] already complete (unet_labels done), skipping."
        return 0
    fi

    if [[ -f "${outdir}/fit_data_stats.json" ]]; then
        echo "[${label}] steps 1-5 done, running unet_labels only..."
        # Jump straight to step 6
        echo "[${label}] Step 6/6: unet_labels"
        python "${SRC}/lasagna/fitted_to_unet_labels.py" \
            --input "${outdir}/fitted.zarr" \
            --output-dir "${outdir}/unet_labels" \
            > "${logdir}/unet_labels.log" 2>&1 || {
                echo "[${label}] FAILED at unet_labels"; return 1
            }
        echo "[${label}] Done."
        return 0
    fi

    if [[ -f "${outdir}/stats.json" ]]; then
        echo "[${label}] steps 1-4 done, running fit_data + unet_labels..."
        # Jump straight to step 5
        echo "[${label}] Step 5/6: fit_data"
        python "${SRC}/lasagna/lasagna_fit_data.py" \
            --model "${outdir}/fit_output/model_final.pt" \
            --input "${outdir}/normals.zarr" \
            --output "${outdir}/fitted.zarr" \
            --tif-output "${outdir}/fitted_tif" \
            --normal-vis-dir "${outdir}/normal_vis" \
            --labels "$input_tif" \
            --stats-json "${outdir}/fit_data_stats.json" \
            > "${logdir}/fit_data.log" 2>&1 || {
                echo "[${label}] FAILED at fit_data"; return 1
            }
        echo "[${label}] Step 6/6: unet_labels"
        python "${SRC}/lasagna/fitted_to_unet_labels.py" \
            --input "${outdir}/fitted.zarr" \
            --output-dir "${outdir}/unet_labels" \
            > "${logdir}/unet_labels.log" 2>&1 || {
                echo "[${label}] FAILED at unet_labels"; return 1
            }
        echo "[${label}] Done."
        return 0
    fi

    echo "[${label}] Starting pipeline..."

    # Step 1: prep1 — labels_to_winding_volume
    echo "[${label}] Step 1/6: winding volume"
    python "${SRC}/lasagna/labels_to_winding_volume.py" \
        --input "$input_tif" \
        --output "${outdir}/winding.zarr" \
        > "${logdir}/prep1.log" 2>&1 || {
            echo "[${label}] FAILED at prep1"; return 1
        }

    # Step 2: prep2 — labels_to_lasagna_normals
    echo "[${label}] Step 2/6: lasagna normals"
    python "${SRC}/lasagna/labels_to_lasagna_normals.py" \
        --input "$input_tif" \
        --work-dir "${outdir}/work" \
        --output "${outdir}/normals.zarr" \
        > "${logdir}/prep2.log" 2>&1 || {
            echo "[${label}] FAILED at prep2"; return 1
        }

    # Step 3: fit
    echo "[${label}] Step 3/6: fit"
    python "${SRC}/lasagna/fit.py" \
        "${SRC}/lasagna/vc3d_configs/vc3d_labels_3d_straight.json" \
        --input "${outdir}/normals.zarr" \
        --seed 150 150 150 \
        --model-w 1000 --model-h 1000 \
        --depth 20 \
        --out-dir "${outdir}/fit_output" \
        --model-output "${outdir}/fit_output/model.pt" \
        --winding-volume "${outdir}/winding.zarr" \
        --normal-mask-zero 1 \
        --erode-valid-mask 4 \
        --no-pyramid-d \
        > "${logdir}/fit.log" 2>&1 || {
            echo "[${label}] FAILED at fit"; return 1
        }

    # Step 4: analyze (vis + stats)
    echo "[${label}] Step 4/6: analyze"
    python "${SRC}/lasagna/lasagna_analyze.py" \
        --model "${outdir}/fit_output/model.pt" \
        --input "${outdir}/normals.zarr" \
        --output-dir "${outdir}/vis" \
        --stats-json "${outdir}/stats.json" \
        --winding-volume "${outdir}/winding.zarr" \
        --erode-valid-mask 4 \
        > "${logdir}/analyze.log" 2>&1 || {
            echo "[${label}] FAILED at analyze"; return 1
        }

    # Step 5: fit_data — dense volumes + TIFs + normal vis
    echo "[${label}] Step 5/6: fit_data"
    python "${SRC}/lasagna/lasagna_fit_data.py" \
        --model "${outdir}/fit_output/model_final.pt" \
        --input "${outdir}/normals.zarr" \
        --output "${outdir}/fitted.zarr" \
        --tif-output "${outdir}/fitted_tif" \
        --normal-vis-dir "${outdir}/normal_vis" \
        --labels "$input_tif" \
        --stats-json "${outdir}/fit_data_stats.json" \
        > "${logdir}/fit_data.log" 2>&1 || {
            echo "[${label}] FAILED at fit_data"; return 1
        }

    # Step 6: unet_labels — convert fitted.zarr to UNet training labels
    echo "[${label}] Step 6/6: unet_labels"
    python "${SRC}/lasagna/fitted_to_unet_labels.py" \
        --input "${outdir}/fitted.zarr" \
        --output-dir "${outdir}/unet_labels" \
        > "${logdir}/unet_labels.log" 2>&1 || {
            echo "[${label}] FAILED at unet_labels"; return 1
        }

    echo "[${label}] Done."
}
export -f run_sample set_sample_label
export SRC OMP_NUM_THREADS

# --- Run in parallel ----------------------------------------------------------
printf '%s\0' "$@" | xargs -0 -n 1 -P "$MAX_JOBS" bash -c 'run_sample "$@"' _ "$OUTPUT_ROOT"

echo "All done. Results in: $OUTPUT_ROOT"
