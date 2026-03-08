#include "bs_formula.hpp"

#include <cmath>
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

void test_reference_values(TestContext& ctx) {
  constexpr double s = 100.0;
  constexpr double k = 100.0;
  constexpr double r = 0.05;
  constexpr double sigma = 0.2;
  constexpr double t = 1.0;
  constexpr double expected_call = 10.450583572185565;
  constexpr double expected_put = 5.573526022256971;

  const double call = bs::call_price(s, k, r, sigma, t);
  const double put = bs::put_price(s, k, r, sigma, t);

  expect_close(ctx, "reference call", call, expected_call, 1e-10);
  expect_close(ctx, "reference put", put, expected_put, 1e-10);
}

void test_put_call_parity(TestContext& ctx) {
  constexpr double s = 125.0;
  constexpr double k = 120.0;
  constexpr double r = 0.03;
  constexpr double sigma = 0.4;
  constexpr double t = 2.0;

  const double call = bs::call_price(s, k, r, sigma, t);
  const double put = bs::put_price(s, k, r, sigma, t);
  const double lhs = call - put;
  const double rhs = s - k * std::exp(-r * t);
  expect_close(ctx, "put-call parity", lhs, rhs, 1e-10);
}

void test_monotonicity(TestContext& ctx) {
  constexpr double k = 100.0;
  constexpr double r = 0.02;
  constexpr double sigma = 0.25;
  constexpr double t = 1.5;

  const double call_low = bs::call_price(90.0, k, r, sigma, t);
  const double call_high = bs::call_price(110.0, k, r, sigma, t);
  expect_true(ctx, "call increases with spot", call_high > call_low);

  const double put_low = bs::put_price(90.0, k, r, sigma, t);
  const double put_high = bs::put_price(110.0, k, r, sigma, t);
  expect_true(ctx, "put decreases with spot", put_low > put_high);
}

void test_zero_maturity(TestContext& ctx) {
  constexpr double k = 100.0;
  const double call = bs::call_price(105.0, k, 0.1, 0.2, 0.0);
  const double put = bs::put_price(95.0, k, 0.1, 0.2, -1e-6);
  expect_close(ctx, "zero maturity call intrinsic", call, 5.0, 0.0);
  expect_close(ctx, "non-positive maturity put intrinsic", put, 5.0, 0.0);
}

void test_tiny_volatility(TestContext& ctx) {
  constexpr double s = 103.0;
  constexpr double k = 100.0;
  constexpr double r = 0.01;
  constexpr double t = 2.0;
  constexpr double sigma = 1e-12;

  const double call = bs::call_price(s, k, r, sigma, t);
  const double put = bs::put_price(s, k, r, sigma, t);
  const double discounted_strike = k * std::exp(-r * t);

  expect_close(ctx, "tiny vol call deterministic limit", call, std::fmax(s - discounted_strike, 0.0), 1e-12);
  expect_close(ctx, "tiny vol put deterministic limit", put, std::fmax(discounted_strike - s, 0.0), 1e-12);
}

void test_invalid_inputs(TestContext& ctx) {
  const double call = bs::call_price(-100.0, 100.0, 0.01, 0.2, 1.0);
  const double put = bs::put_price(100.0, 0.0, 0.01, 0.2, 1.0);
  expect_true(ctx, "invalid call input yields NaN", std::isnan(call));
  expect_true(ctx, "invalid put input yields NaN", std::isnan(put));
}

}  // namespace

int main() {
  TestContext ctx;
  std::cout << "Running Stage 1 tests: Black-Scholes scalar formula\n";

  test_reference_values(ctx);
  test_put_call_parity(ctx);
  test_monotonicity(ctx);
  test_zero_maturity(ctx);
  test_tiny_volatility(ctx);
  test_invalid_inputs(ctx);

  if (ctx.failures == 0) {
    std::cout << "All Stage 1 tests passed.\n";
    return 0;
  }

  std::cout << "Stage 1 tests failed: " << ctx.failures << " failure(s).\n";
  return 1;
}
