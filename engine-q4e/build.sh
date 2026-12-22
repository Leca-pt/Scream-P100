#!/usr/bin/env bash
# engine-q4e/build.sh: q4e, our own engine for Qwen4-35B-A3B on two Tesla P100s. One CUDA file (src/q4e.cu with its headers)
# and two plain C++ files; no CMake, no third-party code.
#
#   bash engine-q4e/build.sh                          # nvcc from PATH, host compiler g++-13 if present
#   CUDA=/usr/local/cuda-12.4 bash engine-q4e/build.sh
#   BENCH=1 bash engine-q4e/build.sh                  # also the chunked-read bench (build/pf_bench)
#   KV8=1 bash engine-q4e/build.sh                    # K/V cache as q8_0 (blocks of 32 with an f16 scale, as llama.cpp's
#                                                     # -ctk/-ctv q8_0): 272 bytes a row instead of 512, in build-kv8/q4e
#
# Output: engine-q4e/build/q4e. src/q4e.cu is one large translation unit (every window size has its own kernels and graphs):
# it compiles in 6-10 minutes on one core and takes ~3 GB of RAM. Never build beside a loaded engine on a machine that is short
# of RAM.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
say() { echo "q4e build: $*"; }
die() { echo "q4e build: $*" >&2; exit 1; }
. "$ROOT/scripts/toolchain.sh"
pick_toolchain
say "nvcc $CUDA_VER ($NVCC), host compiler $("$HOSTCXX" -dumpfullversion 2>/dev/null || echo '?') ($HOSTCXX)"

B=$HERE/build
# ARCH=sm_61: Titan Xp and other GP102 cards (Q4E_TITAN: docs/Q4E.md, "Titan Xp"); Q4E_NVFLAGS: more nvcc flags
TITAN=(); [ "${ARCH:-sm_60}" = sm_61 ] && TITAN=(-DQ4E_TITAN)
NV=("$NVCC" -O3 -std=c++17 -arch=${ARCH:-sm_60} -ccbin "$HOSTCXX" -diag-suppress 177 "${TITAN[@]}" ${Q4E_NVFLAGS:-})
if [ "${KV8:-0}" = 1 ]; then
  B=$HERE/build-kv8
  NV+=(-DQ4E_KV8)
  say "K/V cache as q8_0 (Q4E_KV8)"
fi
if [ "${SLOTS:-0}" = 1 ]; then
 B=$HERE/build-slots
 say "build in build-slots (Q4E_SLOT_TIER available at run time)"
fi
mkdir -p "$B"
# the host files beside the long CUDA compile
"${NV[@]}" -c -o "$B/gguf_min.o" "$HERE/src/gguf_min.cpp" &
P1=$!
"${NV[@]}" -c -o "$B/q4e_serve.o" "$HERE/src/q4e_serve.cpp" &
P2=$!
"${NV[@]}" -c -o "$B/q4e_d2.o" "$HERE/src/q4e_d2.cu" &
P3=$!
say "compiling src/q4e.cu (6-10 minutes)"
nice -n 5 "${NV[@]}" -c -o "$B/q4e.o" "$HERE/src/q4e.cu"
wait "$P1" || die "src/gguf_min.cpp did not compile"
wait "$P2" || die "src/q4e_serve.cpp did not compile"
wait "$P3" || die "src/q4e_d2.cu did not compile"
"${NV[@]}" -o "$B/q4e" "$B/q4e.o" "$B/gguf_min.o" "$B/q4e_serve.o" "$B/q4e_d2.o"
say "done: $B/q4e"

if [ "${BENCH:-0}" = 1 ]; then
  say "compiling bench/pf_bench.cu (the chunked read against the windows; MAXPOS 40960 for its 36k read)"
  nice -n 5 "${NV[@]}" -DQ4E_MAXPOS=40960 -o "$B/pf_bench" "$HERE/bench/pf_bench.cu" "$B/gguf_min.o" "$B/q4e_serve.o" "$B/q4e_d2.o"
  say "done: $B/pf_bench"
fi
