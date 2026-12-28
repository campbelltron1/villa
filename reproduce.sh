#!/usr/bin/env bash
# From a Villa clone containing the fix and its parent.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
base=c82f1a99488f2143cff24b4feeeb8143bcfa3f22
fix=1390f78c0590296c106a5124b93ffbb8eab74969
test "$(git rev-parse "$fix^")" = "$base"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for mode in before after; do
    rev=$base
    if [ "$mode" = after ]; then rev=$fix; fi
    mkdir "$tmp/$mode" "$tmp/$mode-data"
    git archive "$rev" lasagna | tar -xf - -C "$tmp/$mode"
    (
        cd "$tmp/$mode"
        export PYTHONPATH="$PWD/lasagna:$PWD:${PYTHONPATH:-}"
        "${PYTHON:-python}" -Bu "$here/check_preflight.py" "$tmp/$mode-data" "$mode"
    )
done
