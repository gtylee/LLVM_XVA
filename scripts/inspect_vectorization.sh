#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${ROOT_DIR}/out/vectorization"
BUILD_DIR="${ROOT_DIR}/out/build-run-all"
mkdir -p "${OUT_DIR}"

echo "Generating LLVM IR and assembly into ${OUT_DIR}"

cmake -S "${ROOT_DIR}" -B "${BUILD_DIR}" > "${OUT_DIR}/simd_kernel.build.log" 2>&1
cmake --build "${BUILD_DIR}" --target stage7_dump_ir >> "${OUT_DIR}/simd_kernel.build.log" 2>&1
cmake --build "${BUILD_DIR}" --target stage7_dump_asm >> "${OUT_DIR}/batch_tape.build.log" 2>&1

{
  echo "Vectorization inspection summary"
  echo "timestamp: $(date)"
  echo
  echo "[simd_kernel.ll markers]"
  rg -n "vector.body|llvm.loop.vectorize|<2 x double>|<4 x float>" "${OUT_DIR}/simd_kernel.ll" || true
  echo
  echo "[batch_tape.ll markers]"
  rg -n "vector.body|llvm.loop.vectorize|<2 x double>|<4 x float>" "${OUT_DIR}/batch_tape.ll" || true
  echo
  echo "[simd_kernel.s NEON markers]"
  rg -n "\\b(ld1|st1|fadd|fsub|fmul|fdiv)\\b" "${OUT_DIR}/simd_kernel.s" || true
  echo
  echo "[batch_tape.s NEON markers]"
  rg -n "\\b(ld1|st1|fadd|fsub|fmul|fdiv)\\b" "${OUT_DIR}/batch_tape.s" || true
} > "${OUT_DIR}/summary.txt"

echo "Done. See ${OUT_DIR}/summary.txt"
