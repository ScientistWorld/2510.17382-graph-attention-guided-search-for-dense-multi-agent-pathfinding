#!/bin/bash
# Build the C++ planners used by the registered solvers (idempotent, incremental).
#   method/lagat_repo/lagat/build_gym/main   LaGAT (LaCAM + MAGAT+ guidance + deadlock detection [+ LNS])
#   method/lagat_repo/lacam3/build_gym/main  lacam3 (search baseline; used to freeze baseline rows)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
JOBS="${BUILD_JOBS:-4}"

TORCH_DIR="$(python3 -c 'import os, torch; print(os.path.join(torch.utils.cmake_prefix_path, "Torch"))')"

build_one() {
  local src="$1"; shift
  local out="$src/build_gym"
  mkdir -p "$out"
  # The CPU PyTorch wheel's CMake config can exit non-zero after generating the
  # Makefiles (unresolved generator expressions); make decides success.
  if [ ! -f "$out/Makefile" ]; then
    if ! cmake -S "$src" -B "$out" -DCMAKE_BUILD_TYPE=Release "$@" > "$out/cmake.log" 2>&1; then
      if [ ! -f "$out/Makefile" ]; then cat "$out/cmake.log"; exit 1; fi
    fi
  fi
  make -C "$out" -j"$JOBS" main > "$out/make.log" 2>&1 || { tail -50 "$out/make.log"; exit 1; }
  test -x "$out/main"
}

build_one "$ROOT/method/lagat_repo/lagat" -DCAFFE2_USE_CUDNN=False -DTorch_DIR="$TORCH_DIR"
# runtime library directory of libtorch, read by lagat.sh (avoids a Python start per instance)
# (written atomically and only when it changes: solvers may be reading it concurrently)
LIBDIR_FILE="$ROOT/method/lagat_repo/lagat/build_gym/torch_lib_dir"
LIBDIR="$(python3 -c 'import os, torch; print(os.path.join(os.path.dirname(torch.__file__), "lib"))')"
if [ "$(cat "$LIBDIR_FILE" 2>/dev/null)" != "$LIBDIR" ]; then
  printf '%s\n' "$LIBDIR" > "$LIBDIR_FILE.tmp.$$" && mv -f "$LIBDIR_FILE.tmp.$$" "$LIBDIR_FILE"
fi
build_one "$ROOT/method/lagat_repo/lacam3"
echo "[build] planners ready"
