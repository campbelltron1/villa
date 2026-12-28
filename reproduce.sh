#!/usr/bin/env bash
# Run inside a Villa clone containing the fork's encoding-resume branch.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
old=5cda6729010aae62612b038872a23524c76ff016
encoder=b7531c6e379a518501e7f0b15318969f3904eb31
base=cb6c54bba38b6897c86f18635bcce7c0f2074c51
fix=15d00797b20b1fcf145cbe932b8fa147de1a0c8f
test "$(git rev-parse "$fix^")" = "$base"
test "$(git rev-parse "$base^1")" = "$old"
test "$(git rev-parse "$base^2")" = "$encoder"
git show "$old:lasagna/preprocess_cos_omezarr.py" > "$tmp/old.py"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for mode in before after; do
    rev=$base
    if [ "$mode" = after ]; then rev=$fix; fi
    mkdir "$tmp/$mode" "$tmp/$mode-data"
    git archive "$rev" lasagna | tar -xf - -C "$tmp/$mode"
    (
        cd "$tmp/$mode"
        export PYTHONPATH="$PWD/lasagna:$PWD:${PYTHONPATH:-}"
        "${PYTHON:-python}" -Bu "$here/check_resume.py" "$tmp/$mode-data" "$mode" "$tmp/old.py"
    )
done
