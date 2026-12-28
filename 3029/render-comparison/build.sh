#!/bin/bash
# Usage: build.sh VILLA_CLONE WORKDIR [catalog]  (macOS, Homebrew)
set -euo pipefail
V="$1" W="$2" HERE="$(cd "$(dirname "$0")" && pwd)"
export CC=/usr/bin/clang CXX=/usr/bin/clang++
base=f182f60bde294c50583515b7a1e97e44386af848
pr=fa7d7cd65ae3e5c0d4504d7c3c5703a2b3dde0f3
cat_pr=f6bba0b5e6f2d4bc600b096ba64a32d7dfbfe4e9
targets=(main pr)
case "${3:-}" in
  catalog) targets+=(cat comb) ;;
  "") ;;
  *) echo "Expected optional argument: catalog" >&2; exit 2 ;;
esac

for n in "${targets[@]}"; do
  case "$n" in
    main) commit=$base rev=OFF ;;
    cat) commit=$cat_pr rev=OFF ;;
    pr|comb) commit=$pr rev=ON ;;
  esac
  mkdir -p "$W/src/$n"
  git -C "$V" archive "$commit" vc_reader vc_object_store volume-cartographer | tar -x -C "$W/src/$n"
  if [ "$n" = comb ]; then
    # Same five-file overlay as session 2, including #2955's side of the conflict.
    git -C "$V" archive "$cat_pr" vc_reader/include/vc_reader/catalog.hpp \
      vc_reader/src/cpp/{catalog.cpp,catalog_io.cpp,zarr/store_metadata.cpp} \
      vc_reader/tests/cpp/test_native_catalog_cache.cpp | tar -x -C "$W/src/$n"
  fi
  cmake -S "$HERE/harness" -B "$W/build/$n" -DSRC="$W/src/$n" -DHAS_REVISION=$rev \
    -DCMAKE_PREFIX_PATH=/opt/homebrew/opt/qtbase -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG" \
    -DCMAKE_C_FLAGS_RELEASE="-O3 -DNDEBUG" -DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF \
    -DOpenMP_ROOT=/opt/homebrew/opt/libomp -DSQLite3_ROOT=/opt/homebrew/opt/sqlite \
    -DOPENSSL_ROOT_DIR=/opt/homebrew/opt/openssl@3 -Dnlohmann_json_DIR=/opt/homebrew/share/cmake/nlohmann_json
  cmake --build "$W/build/$n" --target vc_render_tifxyz render_once -j"${JOBS:-2}"
done
