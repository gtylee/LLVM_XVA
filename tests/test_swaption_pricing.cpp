#include "rates/pricing_engines.hpp"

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

std::shared_ptr<const rates::LogLinearDiscountCurve> make_curve() {
  using namespace rates;
  const Date reference_date(2025, 1, 2);
  std::vector<Date> dates;
  std::vector<double> discounts;
  for (int year = 1; year <= 10; ++year) {
    dates.push_back(Date(2025 + year, 1, 2));
    discounts.push_back(std::exp(-0.03 * static_cast<double>(year)));
  }
  return std::make_shared<LogLinearDiscountCurve>(
      reference_date, std::move(dates), std::move(discounts), DayCountConvention::Actual365Fixed);
}

rates::Swaption make_atm_swaption(const std::shared_ptr<const rates::LogLinearDiscountCurve>& curve) {
  using namespace rates;
  const auto calendar = std::make_shared<WeekendOnlyCalendar>();
  const auto index = std::make_shared<IborIndex>(
      "USD-LIBOR-1Y",
      Period{1, TimeUnit::Years},
      DayCountConvention::Actual365Fixed,
      calendar,
      BusinessDayConvention::ModifiedFollowing,
      curve);

  const Schedule schedule(
      Date(2026, 1, 2),
      Date(2031, 1, 2),
      Period{1, TimeUnit::Years},
      *calendar,
      BusinessDayConvention::ModifiedFollowing,
      BusinessDayConvention::ModifiedFollowing);

  VanillaSwap seed_swap(
      SwapType::Payer, 1.0, schedule, schedule, 0.03, DayCountConvention::Actual365Fixed, index);
  seed_swap.set_pricing_engine(std::make_shared<DiscountingSwapEngine>(curve));

  VanillaSwap underlying(
      SwapType::Payer,
      1.0,
      schedule,
      schedule,
      seed_swap.fair_rate(),
      DayCountConvention::Actual365Fixed,
      index);
  return Swaption(std::move(underlying), EuropeanExercise{Date(2026, 1, 2)});
}

void test_analytic_vs_monte_carlo(TestContext& ctx) {
  using namespace rates;
  const auto curve = make_curve();
  const auto model = std::make_shared<HullWhite>(curve, 0.05, 0.01);
  Swaption swaption = make_atm_swaption(curve);

  swaption.set_pricing_engine(std::make_shared<JamshidianSwaptionEngine>(model));
  const double analytic = swaption.NPV();
  expect_true(ctx, "analytic swaption positive", analytic > 0.0);

  swaption.set_pricing_engine(std::make_shared<HullWhiteMonteCarloEngine>(model, 12000, 48, 12345ULL, true));
  const SwaptionResults mc = swaption.results();
  expect_close(ctx, "analytic vs mc swaption", mc.npv, analytic, 8e-3);
  expect_true(ctx, "mc standard error reasonable", mc.standard_error < 6e-3);
}

void test_zero_vol_swaption(TestContext& ctx) {
  using namespace rates;
  const auto curve = make_curve();
  const auto model = std::make_shared<HullWhite>(curve, 0.05, 0.0);
  Swaption swaption = make_atm_swaption(curve);
  swaption.set_pricing_engine(std::make_shared<JamshidianSwaptionEngine>(model));
  expect_close(ctx, "zero vol atm swaption", swaption.NPV(), 0.0, 1e-12);
}

}  // namespace

int main() {
  TestContext ctx;
  std::cout << "Running swaption pricing tests\n";
  test_analytic_vs_monte_carlo(ctx);
  test_zero_vol_swaption(ctx);
  if (ctx.failures == 0) {
    std::cout << "All swaption pricing tests passed.\n";
    return 0;
  }
  std::cout << "Swaption pricing tests failed: " << ctx.failures << " failure(s).\n";
  return 1;
}
