#include "aadc/aadc.h"
#include "batch_tape.hpp"
#include "bs_formula.hpp"
#include "deterministic_runtime.hpp"

#include <cmath>
#include <cstddef>
#include <iostream>
#include <string>
#include <vector>

namespace {

struct TestContext {
  int failures = 0;
};

void expect_close(
    TestContext& ctx, const std::string& label, double actual, double expected, double tolerance) {
  const double diff = std::fabs(actual - expected);
  const bool pass = diff <= tolerance;
  std::cout << (pass ? "[PASS] " : "[FAIL] ") << label << " actual=" << actual
            << " expected=" << expected << " diff=" << diff << '\n';
  if (!pass) {
    ++ctx.failures;
  }
}

void expect_true(TestContext& ctx, const std::string& label, bool condition) {
  std::cout << (condition ? "[PASS] " : "[FAIL] ") << label << '\n';
  if (!condition) {
    ++ctx.failures;
  }
}

double analytic_d1(double s, double k, double r, double sigma, double t) {
  return (std::log(s / k) + (r + 0.5 * sigma * sigma) * t) / (sigma * std::sqrt(t));
}

double analytic_d2(double s, double k, double r, double sigma, double t) {
  return analytic_d1(s, k, r, sigma, t) - sigma * std::sqrt(t);
}

double analytic_delta(double s, double k, double r, double sigma, double t) {
  (void)k;
  (void)r;
  (void)sigma;
  (void)t;
  return bs::normal_cdf(analytic_d1(s, k, r, sigma, t));
}

double analytic_vega(double s, double k, double r, double sigma, double t) {
  (void)k;
  (void)r;
  return s * bs::normal_pdf(analytic_d1(s, k, r, sigma, t)) * std::sqrt(t);
}

double analytic_rho(double s, double k, double r, double sigma, double t) {
  (void)s;
  (void)sigma;
  return k * t * std::exp(-r * t) * bs::normal_cdf(analytic_d2(s, k, r, sigma, t));
}

void test_batch_tape_prices_and_greeks(TestContext& ctx) {
  const std::size_t n = 32;
  std::vector<double> s(n);
  std::vector<double> k(n);
  std::vector<double> r(n);
  std::vector<double> sigma(n);
  std::vector<double> t(n);

  for (std::size_t i = 0; i < n; ++i) {
    s[i] = 80.0 + static_cast<double>(i) * 1.3;
    k[i] = 75.0 + static_cast<double>(i % 7) * 5.0;
    r[i] = 0.01 + 0.001 * static_cast<double>(i % 9);
    sigma[i] = 0.12 + 0.01 * static_cast<double>(i % 8);
    t[i] = 0.25 + 0.05 * static_cast<double>(i % 10);
  }

  std::vector<double> price(n, 0.0);
  std::vector<double> delta(n, 0.0);
  std::vector<double> vega(n, 0.0);
  std::vector<double> rho(n, 0.0);

  bs::BatchTapeBSCall engine_auto;
  engine_auto.set_batch_size(n);
  engine_auto.set_simd_mode(bs::BatchTapeSimdMode::Auto);
  engine_auto.price_and_greeks(
      s.data(), k.data(), r.data(), sigma.data(), t.data(), price.data(), delta.data(), vega.data(), rho.data());

  for (std::size_t i = 0; i < n; ++i) {
    const double expected = bs::call_price(s[i], k[i], r[i], sigma[i], t[i]);
    expect_close(ctx, "batch taped price vs scalar", price[i], expected, 1e-10);
  }

  const std::vector<std::size_t> sample_indices = {0, n / 2, n - 1};
  for (std::size_t idx : sample_indices) {
    expect_close(
        ctx, "delta check", delta[idx], analytic_delta(s[idx], k[idx], r[idx], sigma[idx], t[idx]), 1e-10);
    expect_close(
        ctx, "vega check", vega[idx], analytic_vega(s[idx], k[idx], r[idx], sigma[idx], t[idx]), 1e-9);
    expect_close(
        ctx, "rho check", rho[idx], analytic_rho(s[idx], k[idx], r[idx], sigma[idx], t[idx]), 1e-9);
  }

  std::vector<double> price_scalar(n, 0.0);
  std::vector<double> delta_scalar(n, 0.0);
  std::vector<double> vega_scalar(n, 0.0);
  std::vector<double> rho_scalar(n, 0.0);
  bs::BatchTapeBSCall engine_scalar;
  engine_scalar.set_batch_size(n);
  engine_scalar.set_simd_mode(bs::BatchTapeSimdMode::ForceOff);
  engine_scalar.price_and_greeks(
      s.data(),
      k.data(),
      r.data(),
      sigma.data(),
      t.data(),
      price_scalar.data(),
      delta_scalar.data(),
      vega_scalar.data(),
      rho_scalar.data());

  for (std::size_t i = 0; i < n; ++i) {
    expect_close(ctx, "auto SIMD price vs scalar-mode price", price[i], price_scalar[i], 1e-12);
    expect_close(ctx, "auto SIMD delta vs scalar-mode delta", delta[i], delta_scalar[i], 1e-12);
    expect_close(ctx, "auto SIMD vega vs scalar-mode vega", vega[i], vega_scalar[i], 1e-12);
    expect_close(ctx, "auto SIMD rho vs scalar-mode rho", rho[i], rho_scalar[i], 1e-12);
  }
}

void test_batch_tape_growth_and_memory(TestContext& ctx) {
  bs::BatchTapeBSCall engine_a;
  engine_a.set_batch_size(16);
  const bs::BatchTapeStats stats_a = engine_a.stats();

  bs::BatchTapeBSCall engine_b;
  engine_b.set_batch_size(64);
  const bs::BatchTapeStats stats_b = engine_b.stats();

  std::cout << "Tape stats (n=16): nodes=" << stats_a.node_count
            << " values=" << stats_a.value_elements << " adjoints=" << stats_a.adjoint_elements
            << " approx_memory_bytes=" << stats_a.approx_memory_bytes
            << " simd_available=" << (stats_a.simd_available ? "true" : "false")
            << " simd_enabled=" << (stats_a.simd_enabled ? "true" : "false") << '\n';
  std::cout << "Tape stats (n=64): nodes=" << stats_b.node_count
            << " values=" << stats_b.value_elements << " adjoints=" << stats_b.adjoint_elements
            << " approx_memory_bytes=" << stats_b.approx_memory_bytes
            << " simd_available=" << (stats_b.simd_available ? "true" : "false")
            << " simd_enabled=" << (stats_b.simd_enabled ? "true" : "false") << '\n';

  expect_true(ctx, "node count independent of batch size", stats_a.node_count == stats_b.node_count);
  expect_true(ctx, "memory grows with batch size", stats_b.approx_memory_bytes > stats_a.approx_memory_bytes);
  expect_close(
      ctx,
      "memory scales linearly with batch size",
      static_cast<double>(stats_b.approx_memory_bytes) / static_cast<double>(stats_a.approx_memory_bytes),
      4.0,
      1e-12);

  bs::BatchTapeBSCall engine_scalar;
  engine_scalar.set_batch_size(16);
  engine_scalar.set_simd_mode(bs::BatchTapeSimdMode::ForceOff);
  const bs::BatchTapeStats scalar_stats = engine_scalar.stats();
  expect_true(ctx, "scalar mode disables SIMD", !scalar_stats.simd_enabled);
}

void test_two_step_record_then_run(TestContext& ctx) {
  const std::size_t n = 12;
  std::vector<double> s(n, 105.0);
  std::vector<double> k(n, 100.0);
  std::vector<double> r(n, 0.03);
  std::vector<double> sigma(n, 0.22);
  std::vector<double> t(n, 1.5);

  for (std::size_t i = 0; i < n; ++i) {
    s[i] += 0.4 * static_cast<double>(i);
    sigma[i] += 0.002 * static_cast<double>(i);
  }

  const bs::BatchTapeProgram program = bs::record_bs_call_program();

  bs::BatchTapeBSCall default_engine;
  default_engine.set_batch_size(n);
  default_engine.set_simd_mode(bs::BatchTapeSimdMode::ForceOff);

  bs::BatchTapeBSCall two_step_engine(program);
  two_step_engine.set_batch_size(n);
  two_step_engine.set_simd_mode(bs::BatchTapeSimdMode::ForceOff);

  std::vector<double> p_default(n), d_default(n), v_default(n), rho_default(n);
  std::vector<double> p_two(n), d_two(n), v_two(n), rho_two(n);

  default_engine.price_and_greeks(
      s.data(),
      k.data(),
      r.data(),
      sigma.data(),
      t.data(),
      p_default.data(),
      d_default.data(),
      v_default.data(),
      rho_default.data());
  two_step_engine.price_and_greeks(
      s.data(), k.data(), r.data(), sigma.data(), t.data(), p_two.data(), d_two.data(), v_two.data(), rho_two.data());

  for (std::size_t i = 0; i < n; ++i) {
    expect_close(ctx, "two-step price parity", p_two[i], p_default[i], 1e-12);
    expect_close(ctx, "two-step delta parity", d_two[i], d_default[i], 1e-12);
    expect_close(ctx, "two-step vega parity", v_two[i], v_default[i], 1e-12);
    expect_close(ctx, "two-step rho parity", rho_two[i], rho_default[i], 1e-12);
  }
}

void test_generic_workspace_forward_and_reverse(TestContext& ctx) {
  aad::Tape tape;
  const aad::Var x = aad::make_input(tape, 0.5);
  const aad::Var y = aad::make_input(tape, 1.1);
  const aad::Var z = aad::make_input(tape, 0.2);
  const aad::Var f = aad::exp(x / y + z);

  const bs::BatchTapeProgram program = bs::record_batch_program(
      {x.mark_as_input("x"), y.mark_as_input("y"), z.mark_as_input("z")},
      {f.mark_as_output("f")});

  bs::BatchTapeWorkspace workspace(program);
  workspace.set_batch_size(4);
  workspace.set_simd_mode(bs::BatchTapeSimdMode::ForceOff);

  const double x_values[4] = {1.0, 2.0, 3.0, 4.0};
  const double z_values[4] = {0.1, 0.2, 0.3, 0.4};
  workspace.set_input(0, x_values);
  workspace.set_input(1, 2.0);
  workspace.set_input(2, z_values);
  workspace.forward();

  const double* out = workspace.output_values(0);
  for (std::size_t i = 0; i < 4; ++i) {
    const double expected = std::exp(x_values[i] / 2.0 + z_values[i]);
    expect_close(ctx, "generic workspace forward value", out[i], expected, 1e-12);
    expect_close(ctx, "generic workspace input echo x", workspace.input_values(0)[i], x_values[i], 1e-12);
    expect_close(ctx, "generic workspace input echo y", workspace.input_values(1)[i], 2.0, 1e-12);
    expect_close(ctx, "generic workspace input echo z", workspace.input_values(2)[i], z_values[i], 1e-12);
  }

  workspace.clear_output_seeds();
  workspace.set_output_seed(0, 1.0);
  workspace.reverse();

  const double* dx = workspace.input_adjoints(0);
  const double* dy = workspace.input_adjoints(1);
  const double* dz = workspace.input_adjoints(2);
  for (std::size_t i = 0; i < 4; ++i) {
    const double expected = std::exp(x_values[i] / 2.0 + z_values[i]);
    expect_close(ctx, "generic workspace df/dx", dx[i], expected / 2.0, 1e-12);
    expect_close(ctx, "generic workspace df/dy", dy[i], expected * (-x_values[i] / 4.0), 1e-12);
    expect_close(ctx, "generic workspace df/dz", dz[i], expected, 1e-12);
  }
}

void test_multi_output_program(TestContext& ctx) {
  aad::Tape tape;
  const aad::Var x = aad::make_input(tape, 1.0);
  const aad::Var y = aad::make_input(tape, 2.0);
  const aad::Var sum = x + y;
  const aad::Var prod = x * y;

  const fastad::DeterministicProgram program = fastad::record_program(
      {x.mark_as_input("x"), y.mark_as_input("y")},
      {sum.mark_as_output("sum"), prod.mark_as_output("prod")});

  fastad::DeterministicWorkspace workspace(program);
  workspace.set_batch_size(3);
  const double x_values[3] = {1.0, 2.0, 3.0};
  const double y_values[3] = {4.0, 5.0, 6.0};
  workspace.set_input(0, x_values);
  workspace.set_input(1, y_values);
  workspace.forward();

  const double* out_sum = workspace.output_values(0);
  const double* out_prod = workspace.output_values(1);
  for (std::size_t i = 0; i < 3; ++i) {
    expect_close(ctx, "multi-output sum", out_sum[i], x_values[i] + y_values[i], 1e-12);
    expect_close(ctx, "multi-output product", out_prod[i], x_values[i] * y_values[i], 1e-12);
  }
}

void test_aadc_style_adapter(TestContext& ctx) {
  aadc::AADCFunctions<double> kernel;
  kernel.startRecording();
  aadc::AADCArgument x_arg;
  aadc::AADCArgument y_arg;
  const aad::Var x = kernel.input(0.5, "x", &x_arg);
  const aad::Var y = kernel.input(1.1, "y", &y_arg);
  const aad::Var f = aad::exp(x / y + aad::sin(y));
  const aadc::AADCResult f_res = kernel.registerOutput(f.mark_as_output("f"));
  kernel.stopRecording();

  const std::shared_ptr<aadc::AADCWorkSpace<double>> ws = kernel.createWorkSpace();
  ws->setVal(x_arg, 1.25);
  ws->setVal(y_arg, 2.0);
  kernel.forward(*ws);
  expect_close(
      ctx,
      "AADC-style adapter forward value",
      ws->valp(f_res)[0],
      std::exp(1.25 / 2.0 + std::sin(2.0)),
      1e-12);

  ws->setDiff(f_res, 1.0);
  kernel.reverse(*ws);
  const double expected = std::exp(1.25 / 2.0 + std::sin(2.0));
  expect_close(ctx, "AADC-style adapter df/dx", ws->diffp(x_arg)[0], expected / 2.0, 1e-12);
  expect_close(
      ctx,
      "AADC-style adapter df/dy",
      ws->diffp(y_arg)[0],
      expected * (-1.25 / 4.0 + std::cos(2.0)),
      1e-12);
}

void test_simple_exp_workspace_flow(TestContext& ctx) {
  aad::Tape tape;
  const aad::Var x = aad::make_input(tape, 0.0);
  const aad::Var y = aad::make_input(tape, 0.0);
  const aad::Var f = aad::exp(x + y);

  const fastad::DeterministicProgram program = fastad::record_program(
      {x.mark_as_input("x"), y.mark_as_input("y")},
      {f.mark_as_output("f")});

  fastad::DeterministicWorkspace workspace(program);
  workspace.set_batch_size(3);

  const double x_values[3] = {0.0, 1.0, 2.0};
  const double y_values[3] = {0.5, 0.25, -0.5};
  workspace.set_input(0, x_values);
  workspace.set_input(1, y_values);
  workspace.forward();

  const double* out = workspace.output_values(0);
  for (std::size_t i = 0; i < 3; ++i) {
    const double expected = std::exp(x_values[i] + y_values[i]);
    expect_close(ctx, "simple exp workspace forward", out[i], expected, 1e-12);
  }

  workspace.clear_output_seeds();
  workspace.set_output_seed(0, 1.0);
  workspace.reverse();

  const double* dx = workspace.input_adjoints(0);
  const double* dy = workspace.input_adjoints(1);
  for (std::size_t i = 0; i < 3; ++i) {
    const double expected = std::exp(x_values[i] + y_values[i]);
    expect_close(ctx, "simple exp workspace dfdx", dx[i], expected, 1e-12);
    expect_close(ctx, "simple exp workspace dfdy", dy[i], expected, 1e-12);
  }
}

void test_smallest_closed_form_example(TestContext& ctx) {
  // Smallest closed-form example:
  // 1. define f(x, y) = exp(x + y)
  // 2. record once
  // 3. create one workspace
  // 4. run forward/reverse
  aad::Tape tape;
  const aad::Var x = aad::make_input(tape, 0.0);
  const aad::Var y = aad::make_input(tape, 0.0);
  const aad::Var f = aad::exp(x + y);

  const fastad::DeterministicProgram program = fastad::record_program(
      {x.mark_as_input("x"), y.mark_as_input("y")},
      {f.mark_as_output("f")});

  fastad::DeterministicWorkspace workspace(program);
  workspace.set_batch_size(1);
  workspace.set_input(0, 1.25);
  workspace.set_input(1, 0.75);
  workspace.forward();

  const double expected = std::exp(2.0);
  expect_close(ctx, "smallest closed-form forward", workspace.output_values(0)[0], expected, 1e-12);

  workspace.clear_output_seeds();
  workspace.set_output_seed(0, 1.0);
  workspace.reverse();
  expect_close(ctx, "smallest closed-form dfdx", workspace.input_adjoints(0)[0], expected, 1e-12);
  expect_close(ctx, "smallest closed-form dfdy", workspace.input_adjoints(1)[0], expected, 1e-12);
}

}  // namespace

int main() {
  TestContext ctx;
  std::cout << "Running Stage 5 tests: batch-level tape recording\n";

  test_batch_tape_prices_and_greeks(ctx);
  test_batch_tape_growth_and_memory(ctx);
  test_two_step_record_then_run(ctx);
  test_generic_workspace_forward_and_reverse(ctx);
  test_multi_output_program(ctx);
  test_aadc_style_adapter(ctx);
  test_simple_exp_workspace_flow(ctx);
  test_smallest_closed_form_example(ctx);

  if (ctx.failures == 0) {
    std::cout << "All Stage 5 tests passed.\n";
    return 0;
  }

  std::cout << "Stage 5 tests failed: " << ctx.failures << " failure(s).\n";
  return 1;
}
