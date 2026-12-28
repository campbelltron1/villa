#!/usr/bin/env bash
# Run from a Villa clone with the integration branch fetched.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
seed=388ec53e6b6dbadc903f356faae73629b45737cf
resume=a225ca9a87f3411d62cd106e01fe2e1dec68eecc
fixed=0c65f889d583199d86b6664adf8aa442f152818e
test "$(git rev-parse "$fixed^")" = "$resume"
test "$(git rev-parse "$resume^1")" = "$seed"
test "$(git rev-parse "$resume^2")" = 29128d8191365b2630d8c923268ff32ef2e96323
test "$(git rev-parse "$seed^1")" = 15d00797b20b1fcf145cbe932b8fa147de1a0c8f
test "$(git rev-parse "$seed^2")" = 0764db3e84098eba03c29b98c65db638e4b2f8d7
mkdir "$tmp/data"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHON_CPU_COUNT=1
for mode in seed resume protected fresh repeat; do
    case "$mode" in
        seed) rev=$seed ;;
        resume) rev=$resume ;;
        *) rev=$fixed ;;
    esac
    if ! test -d "$tmp/$rev"; then
        mkdir "$tmp/$rev"
        git archive "$rev" lasagna | tar -xf - -C "$tmp/$rev"
    fi
    (
        cd "$tmp/$rev"
        export PYTHONPATH="$PWD/lasagna:$PWD:${PYTHONPATH:-}"
        "${PYTHON:-python}" -Bu "$here/check_packed.py" "$tmp/data" "$mode"
    )
done
