#!/usr/bin/env bash
# From a Villa clone containing the fix and its parent.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
base=c82f1a99488f2143cff24b4feeeb8143bcfa3f22
fix=a7644ee22d4e7eda27cdb29f9c4728ed4a74536b
test "$(git rev-parse "$fix^")" = "$base"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir "$tmp/volumes"
for mode in before after; do
    rev=$base
    if [ "$mode" = after ]; then rev=$fix; fi
    mkdir "$tmp/$mode"
    git archive "$rev" lasagna | tar -xf - -C "$tmp/$mode"
    (
        cd "$tmp/$mode"
        export PYTHONPATH="$PWD/lasagna:$PWD:${PYTHONPATH:-}"
        "${PYTHON:-python}" -Bu "$here/check_level.py" "$tmp/volumes" "$mode"
    )
done
