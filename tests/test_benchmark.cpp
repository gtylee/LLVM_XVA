#include "bs_formula.hpp"
#include "batch_tape.hpp"
#include "monte_carlo.hpp"
#include "simd_kernel.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

// ============================================================
// Fair Benchmark Suite
//
// Design principles:
//   - One canonical n for all pricing/greeks methods.
//   - One canonical (n, paths) for all MC methods.
//   - Group A and Group B share the same input arrays so that
//     overhead ratios across groups are directly meaningful.
//   - Group C fast and heavy share the same inputs and seed.
//   - Every method reports ns/option as the primary cost unit.
//   - Greeks methods report a "pricing_calls_equiv" metric so
//     the reader can reason about what they are paying for.
//   - A single aligned summary table is printed at the end.
// ============================================================

namespace {

// ------------------------------------------------------------------
// Canonical parameters — change only here to affect all groups.
// ------------------------------------------------------------------
constexpr std::size_t kN       = 200'000; // all price/Greeks groups
constexpr std::size_t kMcN     =  10'000; // MC options count
constexpr std::size_t kMcPaths =   1'024; // same for fast AND heavy
constexpr int         kRuns    =       5; // timing runs per method

// ------------------------------------------------------------------
// Unified result type
// ------------------------------------------------------------------
struct BenchResult {
  std::string label;
  std::size_t n              = 0;
  double seconds_median      = 0.0;
  double ns_per_option       = 0.0; // 1e9 * seconds_median / n
  double options_per_second  = 0.0;
  int    outputs_per_option  = 1;   // 1=price only, 4=price+3 Greeks
  double pricing_calls_equiv = 1.0; // measured or known multiple of batch cost
  double mean_abs_error      = 0.0; // non-zero only for MC
  bool   passed              = false;
};

// ------------------------------------------------------------------
// Shared inputs — generated once, reused across all groups
// so cross-group overhead ratios are exact, not confounded by data.
// ------------------------------------------------------------------
struct SharedInputs {
  std::vector<double> s, k, r, sigma, t;
  std::vector<double> s_mc, k_mc, r_mc, sigma_mc, t_mc;
};

SharedInputs make_shared_inputs() {
  SharedInputs inp;
  inp.s.resize(kN);     inp.k.resize(kN);
  inp.r.resize(kN);     inp.sigma.resize(kN); inp.t.resize(kN);
  inp.s_mc.resize(kMcN);   inp.k_mc.resize(kMcN);
  inp.r_mc.resize(kMcN);   inp.sigma_mc.resize(kMcN); inp.t_mc.resize(kMcN);

  std::mt19937_64 rng(0xDEADBEEF42ULL);
  std::uniform_real_distribution<double> s_d(60.0, 140.0);
  std::uniform_real_distribution<double> k_d(60.0, 140.0);
  std::uniform_real_distribution<double> r_d(-0.01, 0.08);
  std::uniform_real_distribution<double> v_d(0.05, 0.80);
  std::uniform_real_distribution<double> t_d(0.05, 5.0);

  for (std::size_t i = 0; i < kN; ++i) {
    inp.s[i]     = s_d(rng);  inp.k[i]     = k_d(rng);
    inp.r[i]     = r_d(rng);  inp.sigma[i] = v_d(rng);
    inp.t[i]     = t_d(rng);
  }
  for (std::size_t i = 0; i < kMcN; ++i) {
    inp.s_mc[i]     = s_d(rng);  inp.k_mc[i]     = k_d(rng);
    inp.r_mc[i]     = r_d(rng);  inp.sigma_mc[i] = v_d(rng);
    inp.t_mc[i]     = t_d(rng);
  }
  return inp;
}

// ------------------------------------------------------------------
// Timing helpers
// ------------------------------------------------------------------
double median(std::vector<double> vals) {
  std::sort(vals.begin(), vals.end());
  const std::size_t n = vals.size();
  return (n % 2 == 1) ? vals[n / 2] : 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
}

BenchResult make_result(
    const std::string& label,
    std::size_t n,
    std::vector<double>& timings,
    int outputs_per_option,
    double pricing_calls_equiv,
    double mean_abs_error,
    bool passed) {
  const double med = median(timings);
  BenchResult r;
  r.label               = label;
  r.n                   = n;
  r.seconds_median      = med;
  r.ns_per_option       = 1e9 * med / static_cast<double>(n);
  r.options_per_second  = static_cast<double>(n) / med;
  r.outputs_per_option  = outputs_per_option;
  r.pricing_calls_equiv = pricing_calls_equiv;
  r.mean_abs_error      = mean_abs_error;
  r.passed              = passed;
  return r;
}

bool validate_prices(
    const std::vector<double>& out,
    const SharedInputs& inp,
    std::size_t n,
    double tol = 1e-10) {
  const std::size_t step = std::max<std::size_t>(1, n / 64);
  for (std::size_t i = 0; i < n; i += step) {
    if (std::fabs(out[i] - bs::call_price(inp.s[i], inp.k[i], inp.r[i], inp.sigma[i], inp.t[i])) > tol)
      return false;
  }
  return true;
}

double mc_mean_abs_error(
    const std::vector<double>& out,
    const SharedInputs& inp) {
  double sum = 0.0;
  std::size_t cnt = 0;
  const std::size_t step = std::max<std::size_t>(1, kMcN / 64);
  for (std::size_t i = 0; i < kMcN; i += step) {
    sum += std::fabs(out[i] - bs::call_price(
        inp.s_mc[i], inp.k_mc[i], inp.r_mc[i], inp.sigma_mc[i], inp.t_mc[i]));
    ++cnt;
  }
  return sum / static_cast<double>(cnt);
}

// ==================================================================
// GROUP A: Price only
// ==================================================================

BenchResult bench_a_scalar_loop(const SharedInputs& inp) {
  std::vector<double> out(kN);

  // warm-up
  for (std::size_t i = 0; i < kN; ++i)
    out[i] = bs::call_price(inp.s[i], inp.k[i], inp.r[i], inp.sigma[i], inp.t[i]);

  std::vector<double> timings;
  timings.reserve(kRuns);
  for (int run = 0; run < kRuns; ++run) {
    const auto t0 = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < kN; ++i)
      out[i] = bs::call_price(inp.s[i], inp.k[i], inp.r[i], inp.sigma[i], inp.t[i]);
    const auto t1 = std::chrono::steady_clock::now();
    timings.push_back(std::chrono::duration<double>(t1 - t0).count());
  }

  const bool passed = validate_prices(out, inp, kN, 1e-12);
  return make_result("scalar_loop", kN, timings, 1, 1.0, 0.0, passed);
}

BenchResult bench_a_batch_closed_form(const SharedInputs& inp) {
  std::vector<double> out(kN);

  // warm-up
  bs::bs_call_batch(inp.s.data(), inp.k.data(), inp.r.data(), inp.sigma.data(), inp.t.data(), out.data(), kN);

  std::vector<double> timings;
  timings.reserve(kRuns);
  for (int run = 0; run < kRuns; ++run) {
    const auto t0 = std::chrono::steady_clock::now();
    bs::bs_call_batch(inp.s.data(), inp.k.data(), inp.r.data(), inp.sigma.data(), inp.t.data(), out.data(), kN);
    const auto t1 = std::chrono::steady_clock::now();
    timings.push_back(std::chrono::duration<double>(t1 - t0).count());
  }

  const bool passed = validate_prices(out, inp, kN);
  return make_result("batch_closed_form", kN, timings, 1, 1.0, 0.0, passed);
}

// ==================================================================
// GROUP B: Price + 3 Greeks
//
// pricing_calls_equiv for bump methods is exact (4 or 7 batch calls).
// For AAD it is measured empirically as tape_seconds / batch_seconds.
// ==================================================================

BenchResult bench_b_aad_tape(const SharedInputs& inp, double batch_seconds_ref) {
  std::vector<double> p(kN), delta(kN), vega(kN), rho(kN);

  // Pre-record program outside timing loop — this is steady-state replay.
  const bs::BatchTapeProgram prog = bs::record_bs_call_program();
  bs::BatchTapeBSCall engine(prog);
  engine.set_batch_size(kN);
  engine.set_simd_mode(bs::BatchTapeSimdMode::Auto);

  // warm-up
  engine.price_and_greeks(
      inp.s.data(), inp.k.data(), inp.r.data(), inp.sigma.data(), inp.t.data(),
      p.data(), delta.data(), vega.data(), rho.data());

  std::vector<double> timings;
  timings.reserve(kRuns);
  for (int run = 0; run < kRuns; ++run) {
    const auto t0 = std::chrono::steady_clock::now();
    engine.price_and_greeks(
        inp.s.data(), inp.k.data(), inp.r.data(), inp.sigma.data(), inp.t.data(),
        p.data(), delta.data(), vega.data(), rho.data());
    const auto t1 = std::chrono::steady_clock::now();
    timings.push_back(std::chrono::duration<double>(t1 - t0).count());
  }

  // Price correctness check
  bool passed = validate_prices(p, inp, kN);

  const double med = median(timings);
  // Empirical: how many batch pricing calls' worth of time does AAD take?
  const double equiv = (batch_seconds_ref > 0.0) ? (med / batch_seconds_ref) : 0.0;
  return make_result("aad_tape_replay", kN, timings, 4, equiv, 0.0, passed);
}

BenchResult bench_b_bump_one_sided(const SharedInputs& inp) {
  // 4 batch calls: base + bump S + bump sigma + bump r.
  std::vector<double> price(kN), delta(kN), vega(kN), rho(kN);
  std::vector<double> tmp_plus(kN), out_tmp(kN);

  auto run_once = [&]() {
    bs::bs_call_batch(inp.s.data(), inp.k.data(), inp.r.data(), inp.sigma.data(), inp.t.data(), price.data(), kN);

    for (std::size_t i = 0; i < kN; ++i)
      tmp_plus[i] = inp.s[i] + 1e-3 * std::fmax(1.0, inp.s[i]);
    bs::bs_call_batch(tmp_plus.data(), inp.k.data(), inp.r.data(), inp.sigma.data(), inp.t.data(), out_tmp.data(), kN);
    for (std::size_t i = 0; i < kN; ++i)
      delta[i] = (out_tmp[i] - price[i]) / (1e-3 * std::fmax(1.0, inp.s[i]));

    for (std::size_t i = 0; i < kN; ++i)
      tmp_plus[i] = inp.sigma[i] + 1e-4 * std::fmax(1.0, inp.sigma[i]);
    bs::bs_call_batch(inp.s.data(), inp.k.data(), inp.r.data(), tmp_plus.data(), inp.t.data(), out_tmp.data(), kN);
    for (std::size_t i = 0; i < kN; ++i)
      vega[i] = (out_tmp[i] - price[i]) / (1e-4 * std::fmax(1.0, inp.sigma[i]));

    for (std::size_t i = 0; i < kN; ++i)
      tmp_plus[i] = inp.r[i] + 1e-4 * std::fmax(1.0, std::fabs(inp.r[i]));
    bs::bs_call_batch(inp.s.data(), inp.k.data(), tmp_plus.data(), inp.sigma.data(), inp.t.data(), out_tmp.data(), kN);
    for (std::size_t i = 0; i < kN; ++i)
      rho[i] = (out_tmp[i] - price[i]) / (1e-4 * std::fmax(1.0, std::fabs(inp.r[i])));
  };

  run_once(); // warm-up

  std::vector<double> timings;
  timings.reserve(kRuns);
  for (int run = 0; run < kRuns; ++run) {
    const auto t0 = std::chrono::steady_clock::now();
    run_once();
    const auto t1 = std::chrono::steady_clock::now();
    timings.push_back(std::chrono::duration<double>(t1 - t0).count());
  }

  const bool passed = validate_prices(price, inp, kN);
  // Exactly 4 batch calls per Greek set.
  return make_result("bump_one_sided", kN, timings, 4, 4.0, 0.0, passed);
}

BenchResult bench_b_bump_central(const SharedInputs& inp) {
  // 7 batch calls: base + 2 per Greek × 3 Greeks.
  std::vector<double> price(kN), delta(kN), vega(kN), rho(kN);
  std::vector<double> tp(kN), tm(kN), op(kN), om(kN);

  auto run_once = [&]() {
    bs::bs_call_batch(inp.s.data(), inp.k.data(), inp.r.data(), inp.sigma.data(), inp.t.data(), price.data(), kN);

    for (std::size_t i = 0; i < kN; ++i) {
      const double h = 1e-3 * std::fmax(1.0, inp.s[i]);
      tp[i] = inp.s[i] + h; tm[i] = inp.s[i] - h;
    }
    bs::bs_call_batch(tp.data(), inp.k.data(), inp.r.data(), inp.sigma.data(), inp.t.data(), op.data(), kN);
    bs::bs_call_batch(tm.data(), inp.k.data(), inp.r.data(), inp.sigma.data(), inp.t.data(), om.data(), kN);
    for (std::size_t i = 0; i < kN; ++i)
      delta[i] = (op[i] - om[i]) / (2.0 * 1e-3 * std::fmax(1.0, inp.s[i]));

    for (std::size_t i = 0; i < kN; ++i) {
      const double h = 1e-4 * std::fmax(1.0, inp.sigma[i]);
      tp[i] = inp.sigma[i] + h; tm[i] = inp.sigma[i] - h;
    }
    bs::bs_call_batch(inp.s.data(), inp.k.data(), inp.r.data(), tp.data(), inp.t.data(), op.data(), kN);
    bs::bs_call_batch(inp.s.data(), inp.k.data(), inp.r.data(), tm.data(), inp.t.data(), om.data(), kN);
    for (std::size_t i = 0; i < kN; ++i)
      vega[i] = (op[i] - om[i]) / (2.0 * 1e-4 * std::fmax(1.0, inp.sigma[i]));

    for (std::size_t i = 0; i < kN; ++i) {
      const double h = 1e-4 * std::fmax(1.0, std::fabs(inp.r[i]));
      tp[i] = inp.r[i] + h; tm[i] = inp.r[i] - h;
    }
    bs::bs_call_batch(inp.s.data(), inp.k.data(), tp.data(), inp.sigma.data(), inp.t.data(), op.data(), kN);
    bs::bs_call_batch(inp.s.data(), inp.k.data(), tm.data(), inp.sigma.data(), inp.t.data(), om.data(), kN);
    for (std::size_t i = 0; i < kN; ++i)
      rho[i] = (op[i] - om[i]) / (2.0 * 1e-4 * std::fmax(1.0, std::fabs(inp.r[i])));
  };

  run_once(); // warm-up

  std::vector<double> timings;
  timings.reserve(kRuns);
  for (int run = 0; run < kRuns; ++run) {
    const auto t0 = std::chrono::steady_clock::now();
    run_once();
    const auto t1 = std::chrono::steady_clock::now();
    timings.push_back(std::chrono::duration<double>(t1 - t0).count());
  }

  const bool passed = validate_prices(price, inp, kN);
  // Exactly 7 batch calls per Greek set.
  return make_result("bump_central", kN, timings, 4, 7.0, 0.0, passed);
}

// ==================================================================
// GROUP C: Monte Carlo — same inputs, same seed for both methods
// ==================================================================

BenchResult bench_c_mc_fast(const SharedInputs& inp) {
  constexpr std::uint64_t kSeed = 0xC0FFEE2026ULL;
  std::vector<double> out(kMcN);

  // warm-up
  bs::mc_call_batch(
      inp.s_mc.data(), inp.k_mc.data(), inp.r_mc.data(), inp.sigma_mc.data(), inp.t_mc.data(),
      out.data(), kMcN, kMcPaths, kSeed);

  std::vector<double> timings;
  timings.reserve(kRuns);
  for (int run = 0; run < kRuns; ++run) {
    const auto t0 = std::chrono::steady_clock::now();
    bs::mc_call_batch(
        inp.s_mc.data(), inp.k_mc.data(), inp.r_mc.data(), inp.sigma_mc.data(), inp.t_mc.data(),
        out.data(), kMcN, kMcPaths, kSeed);
    const auto t1 = std::chrono::steady_clock::now();
    timings.push_back(std::chrono::duration<double>(t1 - t0).count());
  }

  const double mae = mc_mean_abs_error(out, inp);
  const bool passed = mae < 2.0;
  return make_result("mc_fast", kMcN, timings, 1, 1.0, mae, passed);
}

BenchResult bench_c_mc_heavy(const SharedInputs& inp) {
  // Use the same seed as mc_fast so MC variance is not a confound.
  constexpr std::uint64_t kSeed = 0xC0FFEE2026ULL;
  std::vector<double> out(kMcN);

  // warm-up
  bs::mc_call_batch_abstraction_heavy(
      inp.s_mc.data(), inp.k_mc.data(), inp.r_mc.data(), inp.sigma_mc.data(), inp.t_mc.data(),
      out.data(), kMcN, kMcPaths, kSeed);

  std::vector<double> timings;
  timings.reserve(kRuns);
  for (int run = 0; run < kRuns; ++run) {
    const auto t0 = std::chrono::steady_clock::now();
    bs::mc_call_batch_abstraction_heavy(
        inp.s_mc.data(), inp.k_mc.data(), inp.r_mc.data(), inp.sigma_mc.data(), inp.t_mc.data(),
        out.data(), kMcN, kMcPaths, kSeed);
    const auto t1 = std::chrono::steady_clock::now();
    timings.push_back(std::chrono::duration<double>(t1 - t0).count());
  }

  const double mae = mc_mean_abs_error(out, inp);
  const bool passed = mae < 2.5;
  return make_result("mc_heavy", kMcN, timings, 1, 1.0, mae, passed);
}

// ==================================================================
// Summary table printer
// ==================================================================

std::string fmt_rate(double v) {
  // Format as e.g. "29.9M" or "1.61G"
  std::ostringstream os;
  if (v >= 1e9)       os << std::fixed << std::setprecision(2) << v / 1e9 << "G";
  else if (v >= 1e6)  os << std::fixed << std::setprecision(1) << v / 1e6 << "M";
  else                os << std::fixed << std::setprecision(0) << v;
  return os.str();
}

std::string fmt_ns(double v) {
  std::ostringstream os;
  os << std::fixed << std::setprecision(1) << v;
  return os.str();
}

std::string fmt_x(double v) {
  std::ostringstream os;
  os << std::fixed << std::setprecision(2) << v << "x";
  return os.str();
}

std::string pass_str(bool p) { return p ? "PASS" : "FAIL"; }

void print_summary(
    const BenchResult& a_scalar,
    const BenchResult& a_batch,
    const BenchResult& b_aad,
    const BenchResult& b_bump1,
    const BenchResult& b_bumpc,
    const BenchResult& c_fast,
    const BenchResult& c_heavy) {

  // Reference for overhead ratios: the batch closed-form ns/opt.
  const double ref_ns = a_batch.ns_per_option;

  const double total_paths = static_cast<double>(kMcN) * static_cast<double>(kMcPaths);

  std::cout << "\n";
  std::cout << "================================================================\n";
  std::cout << "  FAIR BENCHMARK SUMMARY\n";
  std::cout << "  Canonical n = " << kN << "  |  MC n = " << kMcN
            << "  paths = " << kMcPaths << "  |  runs = " << kRuns << "\n";
  std::cout << "================================================================\n";

  // --- Group A ---
  std::cout << "\n";
  std::cout << "Group A: Price only  (n=" << kN << ")\n";
  std::cout << "  What each option produces: 1 price\n";
  std::cout << "  Reference for overhead: batch_closed_form = 1.00x\n";
  std::cout << "\n";
  std::cout << std::left
            << "  " << std::setw(22) << "method"
            << std::setw(12) << "ns/opt"
            << std::setw(14) << "opts/sec"
            << std::setw(12) << "overhead"
            << std::setw(8)  << "ok"
            << "\n";
  std::cout << "  " << std::string(64, '-') << "\n";
  for (const auto* r : {&a_scalar, &a_batch}) {
    std::cout << "  " << std::setw(22) << r->label
              << std::setw(12) << fmt_ns(r->ns_per_option)
              << std::setw(14) << fmt_rate(r->options_per_second)
              << std::setw(12) << fmt_x(r->ns_per_option / ref_ns)
              << std::setw(8)  << pass_str(r->passed)
              << "\n";
  }

  // --- Group B ---
  std::cout << "\n";
  std::cout << "Group B: Price + 3 Greeks  (n=" << kN << ")\n";
  std::cout << "  What each option produces: price + delta + vega + rho\n";
  std::cout << "  Reference: batch_closed_form = 1.00x (from Group A)\n";
  std::cout << "  calls_equiv: measured cost expressed in units of one bs_call_batch call\n";
  std::cout << "    AAD: empirical ratio (tape_seconds / batch_seconds)\n";
  std::cout << "    Bump one-sided: exactly 4 batch calls\n";
  std::cout << "    Bump central:   exactly 7 batch calls\n";
  std::cout << "\n";
  std::cout << std::left
            << "  " << std::setw(22) << "method"
            << std::setw(12) << "ns/opt"
            << std::setw(14) << "opts/sec"
            << std::setw(14) << "overhead_vs_A"
            << std::setw(14) << "calls_equiv"
            << std::setw(8)  << "ok"
            << "\n";
  std::cout << "  " << std::string(80, '-') << "\n";
  for (const auto* r : {&b_aad, &b_bump1, &b_bumpc}) {
    std::cout << "  " << std::setw(22) << r->label
              << std::setw(12) << fmt_ns(r->ns_per_option)
              << std::setw(14) << fmt_rate(r->options_per_second)
              << std::setw(14) << fmt_x(r->ns_per_option / ref_ns)
              << std::setw(14) << fmt_x(r->pricing_calls_equiv)
              << std::setw(8)  << pass_str(r->passed)
              << "\n";
  }
  // AAD vs bump speedup summary
  const double aad_vs_bump1  = b_bump1.seconds_median / b_aad.seconds_median;
  const double aad_vs_bumpc  = b_bumpc.seconds_median / b_aad.seconds_median;
  std::cout << "\n";
  std::cout << "  AAD speedup vs bump_one_sided : " << fmt_x(aad_vs_bump1) << "\n";
  std::cout << "  AAD speedup vs bump_central   : " << fmt_x(aad_vs_bumpc) << "\n";

  // --- Group C ---
  std::cout << "\n";
  std::cout << "Group C: Monte Carlo price only  (n=" << kMcN
            << "  paths=" << kMcPaths << "  same seed)\n";
  std::cout << "  What each option produces: 1 MC price\n";
  std::cout << "  mc_fast: Xoshiro256** + batched vvexp\n";
  std::cout << "  mc_heavy: virtual dispatch + std::function + per-path alloc\n";
  std::cout << "\n";
  std::cout << std::left
            << "  " << std::setw(22) << "method"
            << std::setw(12) << "ns/opt"
            << std::setw(14) << "opts/sec"
            << std::setw(16) << "paths/sec"
            << std::setw(14) << "mean_abs_err"
            << std::setw(8)  << "ok"
            << "\n";
  std::cout << "  " << std::string(80, '-') << "\n";
  for (const auto* r : {&c_fast, &c_heavy}) {
    const double pps = (r->seconds_median > 0.0) ? total_paths / r->seconds_median : 0.0;
    std::cout << "  " << std::setw(22) << r->label
              << std::setw(12) << fmt_ns(r->ns_per_option)
              << std::setw(14) << fmt_rate(r->options_per_second)
              << std::setw(16) << fmt_rate(pps)
              << std::setw(14) << std::fixed << std::setprecision(4) << r->mean_abs_error
              << std::setw(8)  << pass_str(r->passed)
              << "\n";
  }
  const double fast_vs_heavy = c_heavy.seconds_median / c_fast.seconds_median;
  std::cout << "\n";
  std::cout << "  mc_fast speedup vs mc_heavy : " << fmt_x(fast_vs_heavy) << "\n";

  std::cout << "\n";
  std::cout << "================================================================\n";
  std::cout << "  Notes\n";
  std::cout << "  - overhead_vs_A = ns/opt relative to batch_closed_form\n";
  std::cout << "  - calls_equiv for AAD is measured, not assumed\n";
  std::cout << "  - Groups A and B use the same input arrays — ratios are exact\n";
  std::cout << "  - Group C uses the same inputs and same seed for fast vs heavy\n";
  std::cout << "================================================================\n";
  std::cout << "\n";
}

}  // namespace

int main() {
  std::cout << "Fair Benchmark Suite\n";
  std::cout << "Generating shared inputs (n=" << kN << ", mc_n=" << kMcN << ")...\n";
  const SharedInputs inp = make_shared_inputs();

  std::cout << "Running Group A: price only...\n";
  const BenchResult a_scalar = bench_a_scalar_loop(inp);
  const BenchResult a_batch  = bench_a_batch_closed_form(inp);

  // Group B needs the batch reference time to compute empirical calls_equiv for AAD.
  const double batch_ref_seconds = a_batch.seconds_median;

  std::cout << "Running Group B: price + 3 Greeks...\n";
  const BenchResult b_aad   = bench_b_aad_tape(inp, batch_ref_seconds);
  const BenchResult b_bump1 = bench_b_bump_one_sided(inp);
  const BenchResult b_bumpc = bench_b_bump_central(inp);

  std::cout << "Running Group C: Monte Carlo...\n";
  const BenchResult c_fast  = bench_c_mc_fast(inp);
  const BenchResult c_heavy = bench_c_mc_heavy(inp);

  print_summary(a_scalar, a_batch, b_aad, b_bump1, b_bumpc, c_fast, c_heavy);

  // Validation gate — any FAIL exits non-zero.
  bool all_passed =
      a_scalar.passed && a_batch.passed &&
      b_aad.passed && b_bump1.passed && b_bumpc.passed &&
      c_fast.passed && c_heavy.passed;

  if (!all_passed) {
    std::cout << "Benchmark validation FAILED — one or more methods produced wrong results.\n";
    return 1;
  }
  std::cout << "Benchmark validation PASSED.\n";
  return 0;
}
