#!/usr/bin/env bash
# Run from a Villa clone with the exact level and packed resume branches fetched.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
base=0c65f889d583199d86b6664adf8aa442f152818e
patch=e71bb3e71cf94cece14770d4c071d1708fa85a21
parent=$(git rev-parse "$patch^")
test "$parent" = a9a90dc5bd18d37f39eb953865511420becead1e
before=$(git merge-tree --write-tree "$base" "$parent")
test "$before" = a007e4004606699c87e0dc277a7273ba1a425ab8
# The packed branch tracks two stores. Insert the stride before the pair is made.
fixed=$(
    export GIT_INDEX_FILE="$tmp/index"
    git read-tree "$before"
    git apply --cached "$here/after-packed.patch"
    git write-tree
)
test "$fixed" = 9b587ba52a651aabc23f64e843f951c8ae161d4f
mkdir "$tmp/data"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHON_CPU_COUNT=1
for mode in before fixed; do
    rev=$before
    if [ "$mode" = fixed ]; then rev=$fixed; fi
    mkdir "$tmp/$mode"
    git archive "$rev" lasagna | tar -xf - -C "$tmp/$mode"
    (
        cd "$tmp/$mode"
        export PYTHONPATH="$PWD/lasagna:$PWD:${PYTHONPATH:-}"
        "${PYTHON:-python}" -Bu "$here/check_level.py" "$tmp/data" "$mode"
    )
done
