#include "rates/yield_term_structure.hpp"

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

void test_log_linear_curve(TestContext& ctx) {
  using namespace rates;
  const Date reference_date(2025, 1, 1);
  const std::vector<Date> dates = {Date(2026, 1, 1), Date(2027, 1, 1)};
  const std::vector<double> discounts = {std::exp(-0.02), std::exp(-0.06)};
  const LogLinearDiscountCurve curve(reference_date, dates, discounts, DayCountConvention::Actual365Fixed);
  const YieldTermStructure& yts = curve;

  expect_close(ctx, "curve node 1", curve.discount(1.0), discounts[0], 1e-12);
  expect_close(ctx, "curve node 2", curve.discount(2.0), discounts[1], 1e-12);
  expect_close(ctx, "curve interpolated discount", curve.discount(1.5), std::exp(-0.04), 1e-12);
  expect_close(ctx, "curve interpolated forward", curve.instantaneous_forward(1.5), 0.04, 1e-12);
  expect_true(ctx, "curve date discount positive", yts.discount(Date(2026, 7, 2)) > 0.0);
}

}  // namespace

int main() {
  TestContext ctx;
  std::cout << "Running rates curve tests\n";
  test_log_linear_curve(ctx);
  if (ctx.failures == 0) {
    std::cout << "All rates curve tests passed.\n";
    return 0;
  }
  std::cout << "Rates curve tests failed: " << ctx.failures << " failure(s).\n";
  return 1;
}
