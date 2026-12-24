#!/bin/bash
# usage: build.sh VILLA_CLONE WORKDIR   (macOS, Homebrew: builds the merge base, then the PR head)
set -eu
V="$1" W="$2" HERE="$(cd "$(dirname "$0")" && pwd)"
export CC=/usr/bin/clang CXX=/usr/bin/clang++
for pair in main:f182f60bde29 pr:fa7d7cd65ae3; do
  n=${pair%%:*} rev=OFF; [ "$n" = pr ] && rev=ON
  mkdir -p "$W/src/$n"
  git -C "$V" archive "${pair##*:}" vc_reader vc_object_store volume-cartographer | tar -x -C "$W/src/$n"
  cmake -S "$HERE/harness" -B "$W/build/$n" -DSRC="$W/src/$n" -DHAS_REVISION=$rev \
    -DCMAKE_PREFIX_PATH=/opt/homebrew/opt/qtbase -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG" \
    -DCMAKE_C_FLAGS_RELEASE="-O3 -DNDEBUG" -DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF \
    -DOpenMP_ROOT=/opt/homebrew/opt/libomp -DSQLite3_ROOT=/opt/homebrew/opt/sqlite \
    -DOPENSSL_ROOT_DIR=/opt/homebrew/opt/openssl@3 -Dnlohmann_json_DIR=/opt/homebrew/share/cmake/nlohmann_json
  cmake --build "$W/build/$n" --target vc_render_tifxyz render_once -j"${JOBS:-2}"
done
