#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${ROOT_DIR}/out"
BUILD_DIR="${OUT_DIR}/build-run-all"

mkdir -p "${OUT_DIR}"

TARGETS=(
  bs_main
  test_bs_formula
  test_tape_basic
  test_tape_bs
  test_monte_carlo
  test_tape_batch
  test_llvm_codegen
  test_benchmark
  rates_demo
  xva_demo
  test_rates_curve
  test_rates_schedule
  test_swap_pricing
  test_swaption_pricing
  test_xva_credit
  test_xva_exposure
  test_xva_bilateral
)

{
  echo "== Build started $(date) =="
  cmake -S "${ROOT_DIR}" -B "${BUILD_DIR}"
  cmake --build "${BUILD_DIR}" --target "${TARGETS[@]}"

  echo "== Build finished $(date) =="
} > "${OUT_DIR}/build.log" 2>&1

"${BUILD_DIR}/bs_main" > "${OUT_DIR}/bs_main.log" 2>&1
"${BUILD_DIR}/test_bs_formula" > "${OUT_DIR}/test_bs_formula.log" 2>&1
"${BUILD_DIR}/test_tape_basic" > "${OUT_DIR}/test_tape_basic.log" 2>&1
"${BUILD_DIR}/test_tape_bs" > "${OUT_DIR}/test_tape_bs.log" 2>&1
"${BUILD_DIR}/test_monte_carlo" > "${OUT_DIR}/test_monte_carlo.log" 2>&1
"${BUILD_DIR}/test_tape_batch" > "${OUT_DIR}/test_tape_batch.log" 2>&1
"${BUILD_DIR}/test_llvm_codegen" > "${OUT_DIR}/test_llvm_codegen.log" 2>&1
"${BUILD_DIR}/test_benchmark" > "${OUT_DIR}/test_benchmark.log" 2>&1
"${BUILD_DIR}/rates_demo" > "${OUT_DIR}/rates_demo.log" 2>&1
"${BUILD_DIR}/xva_demo" > "${OUT_DIR}/xva_demo.log" 2>&1
"${BUILD_DIR}/test_rates_curve" > "${OUT_DIR}/test_rates_curve.log" 2>&1
"${BUILD_DIR}/test_rates_schedule" > "${OUT_DIR}/test_rates_schedule.log" 2>&1
"${BUILD_DIR}/test_swap_pricing" > "${OUT_DIR}/test_swap_pricing.log" 2>&1
"${BUILD_DIR}/test_swaption_pricing" > "${OUT_DIR}/test_swaption_pricing.log" 2>&1
"${BUILD_DIR}/test_xva_credit" > "${OUT_DIR}/test_xva_credit.log" 2>&1
"${BUILD_DIR}/test_xva_exposure" > "${OUT_DIR}/test_xva_exposure.log" 2>&1
"${BUILD_DIR}/test_xva_bilateral" > "${OUT_DIR}/test_xva_bilateral.log" 2>&1

"${ROOT_DIR}/scripts/inspect_vectorization.sh" > "${OUT_DIR}/test_stage7_vectorization.log" 2>&1

{
  echo "Run timestamp: $(date)"
  echo
  echo "[bs_main]"
  sed -n '1,$p' "${OUT_DIR}/bs_main.log"
  echo
  echo "[test_bs_formula]"
  sed -n '1,$p' "${OUT_DIR}/test_bs_formula.log"
  echo
  echo "[test_tape_basic]"
  sed -n '1,$p' "${OUT_DIR}/test_tape_basic.log"
  echo
  echo "[test_tape_bs]"
  sed -n '1,$p' "${OUT_DIR}/test_tape_bs.log"
  echo
  echo "[test_monte_carlo]"
  sed -n '1,$p' "${OUT_DIR}/test_monte_carlo.log"
  echo
  echo "[test_tape_batch]"
  sed -n '1,$p' "${OUT_DIR}/test_tape_batch.log"
  echo
  echo "[test_llvm_codegen]"
  sed -n '1,$p' "${OUT_DIR}/test_llvm_codegen.log"
  echo
  echo "[test_benchmark]"
  sed -n '1,$p' "${OUT_DIR}/test_benchmark.log"
  echo
  echo "[rates_demo]"
  sed -n '1,$p' "${OUT_DIR}/rates_demo.log"
  echo
  echo "[xva_demo]"
  sed -n '1,$p' "${OUT_DIR}/xva_demo.log"
  echo
  echo "[test_rates_curve]"
  sed -n '1,$p' "${OUT_DIR}/test_rates_curve.log"
  echo
  echo "[test_rates_schedule]"
  sed -n '1,$p' "${OUT_DIR}/test_rates_schedule.log"
  echo
  echo "[test_swap_pricing]"
  sed -n '1,$p' "${OUT_DIR}/test_swap_pricing.log"
  echo
  echo "[test_swaption_pricing]"
  sed -n '1,$p' "${OUT_DIR}/test_swaption_pricing.log"
  echo
  echo "[test_xva_credit]"
  sed -n '1,$p' "${OUT_DIR}/test_xva_credit.log"
  echo
  echo "[test_xva_exposure]"
  sed -n '1,$p' "${OUT_DIR}/test_xva_exposure.log"
  echo
  echo "[test_xva_bilateral]"
  sed -n '1,$p' "${OUT_DIR}/test_xva_bilateral.log"
  echo
  echo "[test_stage7_vectorization]"
  sed -n '1,$p' "${OUT_DIR}/test_stage7_vectorization.log"
  echo
  echo "[vectorization_summary]"
  sed -n '1,$p' "${OUT_DIR}/vectorization/summary.txt"
} > "${OUT_DIR}/all_results_full.log"

{
  echo "Run timestamp: $(date)"
  echo
  echo "[build]"
  rg -n "Build started|Build finished|error:|warning:" "${OUT_DIR}/build.log" || true
  echo
  echo "[tests_and_benchmarks]"
  rg -n "Running |All .* passed|validation=|median_seconds=|options_per_second=|paths_per_second=|mean_abs_error_vs_closed_form=|JIT median seconds|C\\+\\+ median seconds|JIT MC median seconds|C\\+\\+ MC median seconds|CVA|DVA|Netting benefit|Stage .* failed|\\[FAIL\\]" \
    "${OUT_DIR}/test_bs_formula.log" \
    "${OUT_DIR}/test_tape_basic.log" \
    "${OUT_DIR}/test_tape_bs.log" \
    "${OUT_DIR}/test_monte_carlo.log" \
    "${OUT_DIR}/test_tape_batch.log" \
    "${OUT_DIR}/test_llvm_codegen.log" \
    "${OUT_DIR}/test_benchmark.log" \
    "${OUT_DIR}/rates_demo.log" \
    "${OUT_DIR}/xva_demo.log" \
    "${OUT_DIR}/test_rates_curve.log" \
    "${OUT_DIR}/test_rates_schedule.log" \
    "${OUT_DIR}/test_swap_pricing.log" \
    "${OUT_DIR}/test_swaption_pricing.log" \
    "${OUT_DIR}/test_xva_credit.log" \
    "${OUT_DIR}/test_xva_exposure.log" \
    "${OUT_DIR}/test_xva_bilateral.log" || true
  echo
  echo "[vectorization_summary]"
  sed -n '1,$p' "${OUT_DIR}/vectorization/summary.txt"
  echo
  echo "Full detailed log: ${OUT_DIR}/all_results_full.log"
} > "${OUT_DIR}/all_results.log"

echo "All done. Logs and binaries are in: ${OUT_DIR}"
