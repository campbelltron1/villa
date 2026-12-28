#!/usr/bin/env bash
# Run from a Villa clone with the grid fix and packed resume branches fetched.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
base=0c65f889d583199d86b6664adf8aa442f152818e
patch=a9a90dc5bd18d37f39eb953865511420becead1e
test "$(git rev-parse "$patch^")" = 5cda6729010aae62612b038872a23524c76ff016
fixed=$(git merge-tree --write-tree "$base" "$patch")
test "$fixed" = a007e4004606699c87e0dc277a7273ba1a425ab8
mkdir "$tmp/data"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHON_CPU_COUNT=1
for mode in before fixed; do
    rev=$base
    if [ "$mode" = fixed ]; then rev=$fixed; fi
    mkdir "$tmp/$mode"
    git archive "$rev" lasagna | tar -xf - -C "$tmp/$mode"
    (
        cd "$tmp/$mode"
        export PYTHONPATH="$PWD/lasagna:$PWD:${PYTHONPATH:-}"
        "${PYTHON:-python}" -Bu "$here/check_grid.py" "$tmp/data" "$mode"
    )
done
