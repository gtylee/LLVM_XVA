#include "bs_formula.hpp"
#include "monte_carlo.hpp"
#include "stochastic_runtime.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string>

namespace {

struct TestContext {
  int failures = 0;
};

void expect_close(
    TestContext& ctx, const std::string& label, double actual, double expected, double tolerance) {
  const double diff = std::fabs(actual - expected);
  const bool pass = diff <= tolerance;
  std::cout << (pass ? "[PASS] " : "[FAIL] ") << label << " actual=" << actual
            << " expected=" << expected << " diff=" << diff << " tol=" << tolerance << '\n';
  if (!pass) {
    ++ctx.failures;
  }
}

void expect_true(TestContext& ctx, const std::string& label, bool cond) {
  std::cout << (cond ? "[PASS] " : "[FAIL] ") << label << '\n';
  if (!cond) {
    ++ctx.failures;
  }
}

void test_mc_converges_to_closed_form(TestContext& ctx) {
  constexpr double s = 100.0;
  constexpr double k = 100.0;
  constexpr double r = 0.05;
  constexpr double sigma = 0.20;
  constexpr double t = 1.0;
  constexpr std::size_t paths = 300000;

  const double analytic_call = bs::call_price(s, k, r, sigma, t);
  const double analytic_put = bs::put_price(s, k, r, sigma, t);
  const double mc_call = bs::mc_call_price(s, k, r, sigma, t, paths, 12345ULL);
  const double mc_put = bs::mc_put_price(s, k, r, sigma, t, paths, 12346ULL);

  // Conservative tolerance for stable CI/runtime variance.
  expect_close(ctx, "MC call close to analytic", mc_call, analytic_call, 0.12);
  expect_close(ctx, "MC put close to analytic", mc_put, analytic_put, 0.12);
}

void test_mc_put_call_parity_approx(TestContext& ctx) {
  constexpr double s = 110.0;
  constexpr double k = 105.0;
  constexpr double r = 0.02;
  constexpr double sigma = 0.30;
  constexpr double t = 1.5;
  constexpr std::size_t paths = 350000;

  const double mc_call = bs::mc_call_price(s, k, r, sigma, t, paths, 2024ULL);
  const double mc_put = bs::mc_put_price(s, k, r, sigma, t, paths, 2025ULL);
  const double lhs = mc_call - mc_put;
  const double rhs = s - k * std::exp(-r * t);

  expect_close(ctx, "MC put-call parity (approx)", lhs, rhs, 0.18);
}

void test_mc_edge_cases(TestContext& ctx) {
  const double zero_t_call = bs::mc_call_price(105.0, 100.0, 0.05, 0.2, 0.0, 1000, 7ULL);
  const double zero_t_put = bs::mc_put_price(95.0, 100.0, 0.05, 0.2, -0.1, 1000, 8ULL);
  expect_close(ctx, "MC zero maturity call intrinsic", zero_t_call, 5.0, 0.0);
  expect_close(ctx, "MC non-positive maturity put intrinsic", zero_t_put, 5.0, 0.0);

  const double det_call = bs::mc_call_price(103.0, 100.0, 0.01, 0.0, 2.0, 1000, 9ULL);
  const double det_put = bs::mc_put_price(103.0, 100.0, 0.01, -1e-12, 2.0, 1000, 10ULL);
  const double discounted_strike = 100.0 * std::exp(-0.01 * 2.0);
  expect_close(
      ctx, "MC zero sigma call deterministic", det_call, std::fmax(103.0 - discounted_strike, 0.0), 1e-12);
  expect_close(
      ctx, "MC non-positive sigma put deterministic", det_put, std::fmax(discounted_strike - 103.0, 0.0), 1e-12);

  expect_true(
      ctx,
      "MC invalid input yields NaN",
      std::isnan(bs::mc_call_price(-1.0, 100.0, 0.02, 0.2, 1.0, 1000, 11ULL)));
}

void test_generic_stochastic_european_kernel(TestContext& ctx) {
  fastad::StochasticWorkspace workspace(fastad::make_european_call_program());
  workspace.set_batch_size(1);
  const double s = 100.0;
  const double k = 100.0;
  const double r = 0.05;
  const double sigma = 0.20;
  const double t = 1.0;
  workspace.set_input(0, &s);
  workspace.set_input(1, &k);
  workspace.set_input(2, &r);
  workspace.set_input(3, &sigma);
  workspace.set_input(4, &t);
  workspace.run(fastad::StochasticRunConfig{300000, 12345ULL, 1, true});

  expect_close(
      ctx,
      "Generic stochastic European call close to analytic",
      workspace.output_values(0)[0],
      bs::call_price(s, k, r, sigma, t),
      0.12);
}

void test_generic_stochastic_path_products(TestContext& ctx) {
  const double s = 100.0;
  const double k = 100.0;
  const double r = 0.03;
  const double sigma = 0.25;
  const double t = 1.0;

  fastad::StochasticWorkspace asian_ws(fastad::make_arithmetic_asian_call_program(16));
  asian_ws.set_batch_size(1);
  asian_ws.set_input(0, &s);
  asian_ws.set_input(1, &k);
  asian_ws.set_input(2, &r);
  asian_ws.set_input(3, &sigma);
  asian_ws.set_input(4, &t);
  asian_ws.run(fastad::StochasticRunConfig{200000, 2026ULL, 16, true});

  fastad::StochasticWorkspace barrier_ws(fastad::make_up_and_out_call_program(16, 115.0));
  barrier_ws.set_batch_size(1);
  barrier_ws.set_input(0, &s);
  barrier_ws.set_input(1, &k);
  barrier_ws.set_input(2, &r);
  barrier_ws.set_input(3, &sigma);
  barrier_ws.set_input(4, &t);
  barrier_ws.run(fastad::StochasticRunConfig{200000, 2026ULL, 16, true});

  const double vanilla = bs::call_price(s, k, r, sigma, t);
  expect_true(
      ctx,
      "Asian call stays positive and below vanilla call",
      asian_ws.output_values(0)[0] > 0.0 && asian_ws.output_values(0)[0] < vanilla);
  expect_true(
      ctx,
      "Up-and-out call stays non-negative and below vanilla call",
      barrier_ws.output_values(0)[0] >= 0.0 && barrier_ws.output_values(0)[0] < vanilla);
}

void test_stochastic_reproducibility_modes(TestContext& ctx) {
  const double spot_values[2] = {100.0, 110.0};
  const double strike_values[2] = {100.0, 100.0};
  const double rate_values[2] = {0.03, 0.03};
  const double sigma_values[2] = {0.20, 0.25};
  const double t_values[2] = {1.0, 1.0};

  fastad::StochasticWorkspace ws_a(fastad::make_european_call_program());
  ws_a.set_batch_size(2);
  ws_a.set_input(0, spot_values);
  ws_a.set_input(1, strike_values);
  ws_a.set_input(2, rate_values);
  ws_a.set_input(3, sigma_values);
  ws_a.set_input(4, t_values);
  ws_a.run(fastad::StochasticRunConfig{50000, 77ULL, 1, false});

  const double spot_swapped[2] = {110.0, 100.0};
  const double sigma_swapped[2] = {0.25, 0.20};
  fastad::StochasticWorkspace ws_b(fastad::make_european_call_program());
  ws_b.set_batch_size(2);
  ws_b.set_input(0, spot_swapped);
  ws_b.set_input(1, strike_values);
  ws_b.set_input(2, rate_values);
  ws_b.set_input(3, sigma_swapped);
  ws_b.set_input(4, t_values);
  ws_b.run(fastad::StochasticRunConfig{50000, 77ULL, 1, false});

  expect_close(
      ctx,
      "Non-legacy stochastic mode is order-independent for first option",
      ws_a.output_values(0)[0],
      ws_b.output_values(0)[1],
      1e-12);
  expect_close(
      ctx,
      "Non-legacy stochastic mode is order-independent for second option",
      ws_a.output_values(0)[1],
      ws_b.output_values(0)[0],
      1e-12);
}

void test_smallest_mc_example(TestContext& ctx) {
  // Smallest MC example:
  // 1. call the public MC pricing API directly
  // 2. compare the estimate with the analytic BS price
  const double mc_price = bs::mc_call_price(100.0, 100.0, 0.05, 0.20, 1.0, 300000, 12345ULL);
  const double analytic = bs::call_price(100.0, 100.0, 0.05, 0.20, 1.0);
  expect_close(ctx, "smallest MC example scalar price", mc_price, analytic, 0.12);

  // Smallest batch form of the same public API.
  const double spot[1] = {100.0};
  const double strike[1] = {100.0};
  const double rate[1] = {0.05};
  const double sigma[1] = {0.20};
  const double maturity[1] = {1.0};
  double out[1] = {0.0};
  bs::mc_call_batch(spot, strike, rate, sigma, maturity, out, 1, 300000, 12345ULL);
  expect_close(ctx, "smallest MC example batch price", out[0], analytic, 0.12);
}

}  // namespace

int main() {
  TestContext ctx;
  std::cout << "Running Monte Carlo Black-Scholes tests\n";

  test_mc_converges_to_closed_form(ctx);
  test_mc_put_call_parity_approx(ctx);
  test_mc_edge_cases(ctx);
  test_generic_stochastic_european_kernel(ctx);
  test_generic_stochastic_path_products(ctx);
  test_stochastic_reproducibility_modes(ctx);
  test_smallest_mc_example(ctx);

  if (ctx.failures == 0) {
    std::cout << "All Monte Carlo tests passed.\n";
    return 0;
  }

  std::cout << "Monte Carlo tests failed: " << ctx.failures << " failure(s).\n";
  return 1;
}
