#!/usr/bin/env bash
# Run from the root of a Villa clone with the four commits below available.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
base=5cda6729010aae62612b038872a23524c76ff016
fix=b41b5bef5501d9c197cd3ed0e8e70e754e551a52
encoder=b7531c6e379a518501e7f0b15318969f3904eb31
drain=0764db3e84098eba03c29b98c65db638e4b2f8d7
test "$(git rev-parse "$fix^")" = "$base"
for rev in "$base" "$fix"; do
    # No branch or checkout changes. The temporary merge commit is local.
    tree=$(git merge-tree --write-tree "$rev" "$encoder")
    merged=$(git commit-tree "$tree" -p "$rev" -p "$encoder" -m "Local encoder integration test")
    tree=$(git merge-tree --write-tree "$merged" "$drain")
    mkdir "$tmp/$rev"
    git archive "$tree" lasagna/{preprocess_cos_omezarr,tiled_predict3d,omezarr_pyramid,pred_dt_encode}.py |
        tar -xf - -C "$tmp/$rev"
    (cd "$tmp/$rev" && "${PYTHON:-python}" -Bu "$here/check_edges.py")
done
