#include "rates/pricing_engines.hpp"
#include "rates/xva_calculator.hpp"
#include "rates/xva_exposure.hpp"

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

void expect_cube_close(
    TestContext& ctx,
    const std::string& label,
    const rates::ExposureCube& lhs,
    const rates::ExposureCube& rhs,
    double tolerance) {
  expect_true(ctx, label + " time count", lhs.time_count() == rhs.time_count());
  expect_true(ctx, label + " trade count", lhs.trade_count() == rhs.trade_count());
  expect_true(ctx, label + " path count", lhs.paths == rhs.paths);
  for (std::size_t i = 0; i < lhs.times.size() && i < rhs.times.size(); ++i) {
    expect_close(ctx, label + " time grid", lhs.times[i], rhs.times[i], 1e-12);
  }
  for (std::size_t i = 0; i < lhs.trade_ids.size() && i < rhs.trade_ids.size(); ++i) {
    expect_true(ctx, label + " trade id", lhs.trade_ids[i] == rhs.trade_ids[i]);
  }
  for (std::size_t i = 0; i < lhs.trade_npvs.size() && i < rhs.trade_npvs.size(); ++i) {
    expect_close(ctx, label + " trade npv", lhs.trade_npvs[i], rhs.trade_npvs[i], tolerance);
  }
  for (std::size_t i = 0; i < lhs.netting_npvs.size() && i < rhs.netting_npvs.size(); ++i) {
    expect_close(ctx, label + " netting npv", lhs.netting_npvs[i], rhs.netting_npvs[i], tolerance);
    expect_close(
        ctx, label + " collateral balance", lhs.collateral_balances[i], rhs.collateral_balances[i], tolerance);
    expect_close(
        ctx, label + " collateralized npv", lhs.collateralized_npvs[i], rhs.collateralized_npvs[i], tolerance);
  }
}

std::shared_ptr<const rates::LogLinearDiscountCurve> make_curve() {
  using namespace rates;
  const Date reference_date(2025, 1, 2);
  std::vector<Date> dates;
  std::vector<double> discounts;
  for (int year = 1; year <= 8; ++year) {
    dates.push_back(Date(2025 + year, 1, 2));
    discounts.push_back(std::exp(-0.03 * static_cast<double>(year)));
  }
  return std::make_shared<LogLinearDiscountCurve>(
      reference_date, std::move(dates), std::move(discounts), DayCountConvention::Actual365Fixed);
}

std::shared_ptr<rates::IborIndex> make_index(const std::shared_ptr<const rates::LogLinearDiscountCurve>& curve) {
  using namespace rates;
  const auto calendar = std::make_shared<WeekendOnlyCalendar>();
  return std::make_shared<IborIndex>(
      "USD-LIBOR-1Y",
      Period{1, TimeUnit::Years},
      DayCountConvention::Actual365Fixed,
      calendar,
      BusinessDayConvention::ModifiedFollowing,
      curve);
}

rates::VanillaSwap make_swap(
    rates::SwapType type,
    double fixed_rate,
    const std::shared_ptr<rates::IborIndex>& index) {
  using namespace rates;
  const auto calendar = std::make_shared<WeekendOnlyCalendar>();
  const Schedule schedule(
      Date(2026, 1, 2),
      Date(2031, 1, 2),
      Period{1, TimeUnit::Years},
      *calendar,
      BusinessDayConvention::ModifiedFollowing,
      BusinessDayConvention::ModifiedFollowing);
  return VanillaSwap(type, 1'000'000.0, schedule, schedule, fixed_rate, DayCountConvention::Actual365Fixed, index);
}

void test_exposure_symmetry_and_maturity(TestContext& ctx) {
  using namespace rates;
  const auto curve = make_curve();
  const auto index = make_index(curve);
  const auto model = std::make_shared<HullWhite>(curve, 0.05, 0.0);
  const HullWhiteExposureSimulator simulator(model);
  const auto default_curve =
      std::make_shared<FlatHazardRateCurve>(Date(2025, 1, 2), DayCountConvention::Actual365Fixed, 0.01);

  const NettingSet payer_set(
      "payer",
      {NettingTrade{"payer_trade", make_swap(SwapType::Payer, 0.04, index)}},
      Counterparty("cp", 0.4, default_curve),
      Counterparty("own", 0.4, default_curve));

  const NettingSet receiver_set(
      "receiver",
      {NettingTrade{"receiver_trade", make_swap(SwapType::Receiver, 0.04, index)}},
      Counterparty("cp", 0.4, default_curve),
      Counterparty("own", 0.4, default_curve));

  const ExposureSimulationConfig config{4, 12345ULL, false, {}};
  const ExposureCube payer_cube = simulator.simulate(payer_set, config);
  const ExposureCube receiver_cube = simulator.simulate(receiver_set, config);

  expect_true(ctx, "default time grid non-trivial", payer_cube.time_count() > 2);
  for (std::size_t time_index = 0; time_index < payer_cube.time_count(); ++time_index) {
    expect_close(
        ctx,
        "payer receiver pathwise symmetry",
        payer_cube.netting_npv(0, time_index),
        -receiver_cube.netting_npv(0, time_index),
        1e-8);
  }
  expect_close(ctx, "maturity exposure goes to zero", payer_cube.netting_npv(0, payer_cube.time_count() - 1), 0.0, 1e-10);
}

void test_aadc_exposure_cube_parity(TestContext& ctx) {
  using namespace rates;
  const auto curve = make_curve();
  const auto index = make_index(curve);
  const auto model = std::make_shared<HullWhite>(curve, 0.05, 0.01);
  const auto default_curve =
      std::make_shared<FlatHazardRateCurve>(Date(2025, 1, 2), DayCountConvention::Actual365Fixed, 0.01);

  const NettingSet set(
      "aadc_parity",
      {NettingTrade{"payer_trade", make_swap(SwapType::Payer, 0.04, index)}},
      Counterparty("cp", 0.4, default_curve),
      Counterparty("own", 0.4, default_curve),
      CsaTerms{true, 0.0, 0.0, 0.0, 0.0, 1, 1});

  const ExposureSimulationConfig config{8, 12345ULL, true, {}};
  const HullWhiteExposureSimulator raw_simulator(model);
  const HullWhiteAadcExposureSimulator aadc_simulator(model);
  const ExposureCube raw_cube = raw_simulator.simulate(set, config);
  const ExposureCube aadc_cube = aadc_simulator.simulate(set, config);

  expect_cube_close(ctx, "aadc exposure cube parity", raw_cube, aadc_cube, 1e-9);
}

void test_amc_exposure_cube_behaviour(TestContext& ctx) {
  using namespace rates;
  const auto curve = make_curve();
  const auto index = make_index(curve);
  const auto model = std::make_shared<HullWhite>(curve, 0.05, 0.01);
  const auto default_curve =
      std::make_shared<FlatHazardRateCurve>(Date(2025, 1, 2), DayCountConvention::Actual365Fixed, 0.01);

  const NettingSet set(
      "amc_exposure",
      {NettingTrade{"payer_trade", make_swap(SwapType::Payer, 0.04, index)}},
      Counterparty("cp", 0.4, default_curve),
      Counterparty("own", 0.4, default_curve),
      CsaTerms{true, 0.0, 0.0, 0.0, 0.0, 1, 1});

  const ExposureSimulationConfig config{64, 12345ULL, true, {}};
  const AmcSimulationConfig amc_config{64, 12345ULL, true, 4, {}};
  const HullWhiteExposureSimulator raw_simulator(model);
  const HullWhiteAmcExposureSimulator raw_amc_simulator(model, amc_config);
  const HullWhiteAadcAmcExposureSimulator aadc_amc_simulator(model, amc_config);

  const ExposureCube raw_cube = raw_simulator.simulate(set, config);
  const ExposureCube raw_amc_cube = raw_amc_simulator.simulate(set, config);
  const ExposureCube aadc_amc_cube = aadc_amc_simulator.simulate(set, config);
  const BilateralXvaCalculator calculator(curve);
  const XvaReport raw_report = calculator.calculate(set, raw_cube);
  const XvaReport raw_amc_report = calculator.calculate(set, raw_amc_cube);

  expect_close(
      ctx,
      "amc maturity exposure goes to zero",
      raw_amc_cube.netting_npv(0, raw_amc_cube.time_count() - 1),
      0.0,
      1e-10);
  expect_cube_close(ctx, "aadc amc exposure cube parity", raw_amc_cube, aadc_amc_cube, 1e-9);
  expect_close(ctx, "raw amc cva close to exact xva", raw_amc_report.cva, raw_report.cva, 1500.0);
  expect_close(ctx, "raw amc dva close to exact xva", raw_amc_report.dva, raw_report.dva, 1500.0);
}

}  // namespace

int main() {
  TestContext ctx;
  std::cout << "Running XVA exposure tests\n";
  test_exposure_symmetry_and_maturity(ctx);
  test_aadc_exposure_cube_parity(ctx);
  test_amc_exposure_cube_behaviour(ctx);
  if (ctx.failures == 0) {
    std::cout << "All XVA exposure tests passed.\n";
    return 0;
  }
  std::cout << "XVA exposure tests failed: " << ctx.failures << " failure(s).\n";
  return 1;
}
