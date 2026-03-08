#include "rates/xva_credit.hpp"

#include <cmath>
#include <iostream>
#include <memory>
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

void test_flat_hazard_curve(TestContext& ctx) {
  using namespace rates;
  const FlatHazardRateCurve curve(Date(2025, 1, 2), DayCountConvention::Actual365Fixed, 0.02);
  expect_close(ctx, "flat hazard survival 1y", curve.survival_probability(1.0), std::exp(-0.02), 1e-12);
  expect_close(ctx, "flat hazard default prob", curve.default_probability(0.0, 2.0), 1.0 - std::exp(-0.04), 1e-12);
  expect_close(ctx, "flat hazard rate", curve.hazard_rate(1.5), 0.02, 1e-12);
}

void test_log_linear_survival_curve(TestContext& ctx) {
  using namespace rates;
  const Date reference_date(2025, 1, 2);
  const std::vector<Date> dates = {Date(2026, 1, 2), Date(2027, 1, 2)};
  const std::vector<double> survivals = {std::exp(-0.02), std::exp(-0.06)};
  const LogLinearSurvivalCurve curve(reference_date, dates, survivals, DayCountConvention::Actual365Fixed);

  expect_close(ctx, "survival node 1", curve.survival_probability(1.0), survivals[0], 1e-12);
  expect_close(ctx, "survival node 2", curve.survival_probability(2.0), survivals[1], 1e-12);
  expect_close(ctx, "survival interpolated", curve.survival_probability(1.5), std::exp(-0.04), 1e-12);
  expect_close(ctx, "interpolated hazard", curve.hazard_rate(1.5), 0.04, 1e-12);
}

void test_counterparty_inputs(TestContext& ctx) {
  using namespace rates;
  const auto curve = std::make_shared<FlatHazardRateCurve>(Date(2025, 1, 2), DayCountConvention::Actual365Fixed, 0.01);
  const Counterparty counterparty("CounterpartyA", 0.4, curve);
  expect_true(ctx, "counterparty name stored", counterparty.name() == "CounterpartyA");
  expect_close(ctx, "counterparty recovery stored", counterparty.recovery_rate(), 0.4, 1e-12);
}

}  // namespace

int main() {
  TestContext ctx;
  std::cout << "Running XVA credit tests\n";
  test_flat_hazard_curve(ctx);
  test_log_linear_survival_curve(ctx);
  test_counterparty_inputs(ctx);
  if (ctx.failures == 0) {
    std::cout << "All XVA credit tests passed.\n";
    return 0;
  }
  std::cout << "XVA credit tests failed: " << ctx.failures << " failure(s).\n";
  return 1;
}
