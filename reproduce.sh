#!/usr/bin/env bash
# Run from a Villa clone containing this branch.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
fixed=f310ca9fa5d7e18c63558b9c4fa879725fe5ccd0
before=$(git rev-parse "$fixed^")
test "$before" = 583a11aa0c5ccdb2b9bc2a772b2a6bb52c100519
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
