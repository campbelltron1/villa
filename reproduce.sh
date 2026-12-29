#!/usr/bin/env bash
# Run from a Villa clone containing this branch.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
fixed=e02ebf95fd4ff3bc1915d8a899f28015eaf4a909
before=$(git rev-parse "$fixed^")
test "$before" = 693323015c528c2f882f7e3394647802e56e2cc5
mkdir "$tmp/data"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHON_CPU_COUNT=1
for mode in before fixed; do
    rev=$before
    if [ "$mode" = fixed ]; then rev=$fixed; fi
    mkdir -p "$tmp/$mode/lasagna"
    git archive "$rev:lasagna" | tar -xf - -C "$tmp/$mode/lasagna"
    (
        cd "$tmp/$mode"
        export PYTHONPATH="$PWD/lasagna:$PWD:${PYTHONPATH:-}"
        "${PYTHON:-python}" -Bu "$here/check_output.py" "$tmp/data" "$mode"
    )
done
