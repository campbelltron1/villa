#!/usr/bin/env bash
# Run from a Villa clone containing this branch.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
fixed=db26a3f23f70fe89ad52ef0be0506b7b11c647a5
before=$(git rev-parse "$fixed^")
test "$before" = c82f1a99488f2143cff24b4feeeb8143bcfa3f22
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
        "${PYTHON:-python}" -Bu "$here/check_output.py" "$tmp/data" "$mode"
    )
done
