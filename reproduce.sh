#!/usr/bin/env bash
# Run from a Villa clone containing all four revisions.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
base=b41b5bef5501d9c197cd3ed0e8e70e754e551a52
fix=7e857bbdf24874f307626b450cc4f5465dbf4dc3
encoder=b7531c6e379a518501e7f0b15318969f3904eb31
drain=0764db3e84098eba03c29b98c65db638e4b2f8d7
test "$(git rev-parse "$fix^")" = "$base"
mkdir "$tmp/volumes"
for rev in "$base" "$fix"; do
    # Identical encoder and writer shutdown on both sides. Only local objects.
    tree=$(git merge-tree --write-tree "$rev" "$encoder")
    merged=$(git commit-tree "$tree" -p "$rev" -p "$encoder" -m "Local encoder integration test")
    tree=$(git merge-tree --write-tree "$merged" "$drain")
    mkdir "$tmp/$rev"
    git archive "$tree" lasagna | tar -xf - -C "$tmp/$rev"
    (
        cd "$tmp/$rev"
        export PYTHONPATH="$PWD/lasagna:$PWD:${PYTHONPATH:-}"
        export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
        "${PYTHON:-python}" -Bu "$here/check_crop.py" "$tmp/volumes"
    )
done
