#include "rates/curve_bootstrap.hpp"
#include "rates/pricing_engines.hpp"
#include "rates/portfolio_examples.hpp"
#include "rates/risk.hpp"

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

std::shared_ptr<const rates::LogLinearDiscountCurve> make_flat_curve(double rate) {
  using namespace rates;
  const Date reference_date(2025, 1, 2);
  const std::vector<Date> dates = standard_rate_bucket_dates(reference_date, 8);
  std::vector<double> discounts;
  discounts.reserve(dates.size());
  for (const Date& date : dates) {
    const double time = year_fraction(reference_date, date, DayCountConvention::Actual365Fixed);
    discounts.push_back(std::exp(-rate * time));
  }
  return std::make_shared<LogLinearDiscountCurve>(
      reference_date, std::move(dates), std::move(discounts), DayCountConvention::Actual365Fixed);
}

std::vector<rates::RateInstrumentQuote> make_market_instruments() {
  using namespace rates;
  return {
      {"dep_12m", RateInstrumentType::Deposit, Date(2026, 1, 2), 0.0300},
      {"swap_13m", RateInstrumentType::Swap, Date(2026, 2, 2), 0.0302},
      {"swap_14m", RateInstrumentType::Swap, Date(2026, 3, 2), 0.0304},
      {"swap_15m", RateInstrumentType::Swap, Date(2026, 4, 2), 0.0306},
      {"swap_16m", RateInstrumentType::Swap, Date(2026, 5, 2), 0.0308},
      {"swap_17m", RateInstrumentType::Swap, Date(2026, 6, 2), 0.0310},
      {"swap_18m", RateInstrumentType::Swap, Date(2026, 7, 2), 0.0312},
      {"swap_19m", RateInstrumentType::Swap, Date(2026, 8, 2), 0.0314},
      {"swap_20m", RateInstrumentType::Swap, Date(2026, 9, 2), 0.0316},
      {"swap_21m", RateInstrumentType::Swap, Date(2026, 10, 2), 0.0318},
      {"swap_22m", RateInstrumentType::Swap, Date(2026, 11, 2), 0.0320},
      {"swap_23m", RateInstrumentType::Swap, Date(2026, 12, 2), 0.0322},
      {"swap_24m", RateInstrumentType::Swap, Date(2027, 1, 2), 0.0324},
      {"swap_3y", RateInstrumentType::Swap, Date(2028, 1, 2), 0.0330},
      {"swap_4y", RateInstrumentType::Swap, Date(2029, 1, 2), 0.0335},
      {"swap_5y", RateInstrumentType::Swap, Date(2030, 1, 2), 0.0340},
      {"swap_6y", RateInstrumentType::Swap, Date(2031, 1, 2), 0.0342},
      {"swap_7y", RateInstrumentType::Swap, Date(2032, 1, 2), 0.0340},
      {"swap_8y", RateInstrumentType::Swap, Date(2033, 1, 2), 0.0336},
      {"swap_9y", RateInstrumentType::Swap, Date(2034, 1, 2), 0.0332},
      {"swap_10y", RateInstrumentType::Swap, Date(2035, 1, 2), 0.0328},
  };
}

void test_swap_par_rate(TestContext& ctx) {
  using namespace rates;
  const auto curve = make_flat_curve(0.03);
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

  VanillaSwap off_market_swap(
      SwapType::Payer, 1'000'000.0, schedule, schedule, 0.04, DayCountConvention::Actual365Fixed, index);
  off_market_swap.set_pricing_engine(std::make_shared<DiscountingSwapEngine>(curve));
  const double fair_rate = off_market_swap.fair_rate();

  VanillaSwap par_swap(
      SwapType::Payer, 1'000'000.0, schedule, schedule, fair_rate, DayCountConvention::Actual365Fixed, index);
  par_swap.set_pricing_engine(std::make_shared<DiscountingSwapEngine>(curve));

  VanillaSwap receiver_swap(
      SwapType::Receiver, 1'000'000.0, schedule, schedule, 0.04, DayCountConvention::Actual365Fixed, index);
  receiver_swap.set_pricing_engine(std::make_shared<DiscountingSwapEngine>(curve));

  expect_close(ctx, "par swap npv", par_swap.NPV(), 0.0, 1e-6);
  expect_close(ctx, "payer receiver symmetry", off_market_swap.NPV(), -receiver_swap.NPV(), 1e-6);
  expect_close(ctx, "flat curve fair rate", fair_rate, std::exp(0.03) - 1.0, 5e-4);
}

void test_bucketed_portfolio_delta(TestContext& ctx) {
  using namespace rates;
  const Date reference_date(2025, 1, 2);
  const WeekendOnlyCalendar calendar;
  const std::vector<RateInstrumentQuote> market_instruments = make_market_instruments();
  const auto curve = bootstrap_log_linear_discount_curve(
      reference_date,
      market_instruments,
      DayCountConvention::Actual365Fixed,
      calendar,
      BusinessDayConvention::ModifiedFollowing);
  const auto calendar_handle = std::make_shared<WeekendOnlyCalendar>();
  const auto index = std::make_shared<IborIndex>(
      "USD-LIBOR-1Y",
      Period{1, TimeUnit::Years},
      DayCountConvention::Actual365Fixed,
      calendar_handle,
      BusinessDayConvention::ModifiedFollowing,
      curve);

  VanillaSwap seed(
      SwapType::Payer,
      1'000'000.0,
      Schedule(
          Date(2026, 1, 2),
          Date(2031, 1, 2),
          Period{1, TimeUnit::Years},
          *calendar_handle,
          BusinessDayConvention::ModifiedFollowing,
          BusinessDayConvention::ModifiedFollowing),
      Schedule(
          Date(2026, 1, 2),
          Date(2031, 1, 2),
          Period{1, TimeUnit::Years},
          *calendar_handle,
          BusinessDayConvention::ModifiedFollowing,
          BusinessDayConvention::ModifiedFollowing),
      0.03,
      DayCountConvention::Actual365Fixed,
      index);
  seed.set_pricing_engine(std::make_shared<DiscountingSwapEngine>(curve));
  const double par_rate = seed.fair_rate();
  const std::vector<NettingTrade> portfolio = make_mixed_swap_portfolio(index, par_rate);

  const std::vector<BucketedRateInstrumentDelta> bucketed = bucketed_portfolio_instrument_delta_1bp(
      portfolio,
      reference_date,
      market_instruments,
      DayCountConvention::Actual365Fixed,
      calendar,
      BusinessDayConvention::ModifiedFollowing);
  double bucket_sum = 0.0;
  for (const BucketedRateInstrumentDelta& bucket : bucketed) {
    bucket_sum += bucket.pv_change_1bp;
  }

  std::vector<RateInstrumentQuote> bumped_instruments = market_instruments;
  for (RateInstrumentQuote& instrument : bumped_instruments) {
    instrument.quote += 1e-4;
  }
  const auto parallel_curve = bootstrap_log_linear_discount_curve(
      reference_date,
      bumped_instruments,
      DayCountConvention::Actual365Fixed,
      calendar,
      BusinessDayConvention::ModifiedFollowing);

  const double base_npv = portfolio_npv(portfolio, curve);
  const double parallel_bump = portfolio_npv(portfolio, parallel_curve) - base_npv;

  expect_close(ctx, "bucketed delta bucket count", static_cast<double>(bucketed.size()), 21.0, 1e-12);
  expect_close(ctx, "bucketed delta approximates parallel bump", bucket_sum, parallel_bump, 25.0);
}

void test_amc_swap_pricing(TestContext& ctx) {
  using namespace rates;
  const auto curve = make_flat_curve(0.03);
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

  VanillaSwap discount_swap(
      SwapType::Payer, 1'000'000.0, schedule, schedule, 0.04, DayCountConvention::Actual365Fixed, index);
  discount_swap.set_pricing_engine(std::make_shared<DiscountingSwapEngine>(curve));
  const double discount_npv = discount_swap.NPV();

  const auto model = std::make_shared<HullWhite>(curve, 0.05, 0.01);
  const AmcSimulationConfig config{12000, 12345ULL, true, 4, {}};

  VanillaSwap raw_amc_swap(
      SwapType::Payer, 1'000'000.0, schedule, schedule, 0.04, DayCountConvention::Actual365Fixed, index);
  raw_amc_swap.set_pricing_engine(std::make_shared<HullWhiteAmcSwapEngine>(model, config));
  const double raw_amc_npv = raw_amc_swap.NPV();

  VanillaSwap aadc_amc_swap(
      SwapType::Payer, 1'000'000.0, schedule, schedule, 0.04, DayCountConvention::Actual365Fixed, index);
  aadc_amc_swap.set_pricing_engine(std::make_shared<HullWhiteAadcAmcSwapEngine>(model, config));
  const double aadc_amc_npv = aadc_amc_swap.NPV();

  expect_close(ctx, "raw amc swap close to discounting", raw_amc_npv, discount_npv, 2500.0);
  expect_close(ctx, "aadc amc swap close to discounting", aadc_amc_npv, discount_npv, 2500.0);
  expect_close(ctx, "aadc amc swap parity", aadc_amc_npv, raw_amc_npv, 1e-6);
}

void test_aadc_bucketed_portfolio_delta(TestContext& ctx) {
  using namespace rates;
  const Date reference_date(2025, 1, 2);
  const WeekendOnlyCalendar calendar;
  const std::vector<RateInstrumentQuote> market_instruments = make_market_instruments();
  const auto curve = bootstrap_log_linear_discount_curve(
      reference_date,
      market_instruments,
      DayCountConvention::Actual365Fixed,
      calendar,
      BusinessDayConvention::ModifiedFollowing);
  const auto calendar_handle = std::make_shared<WeekendOnlyCalendar>();
  const auto index = std::make_shared<IborIndex>(
      "USD-LIBOR-1Y",
      Period{1, TimeUnit::Years},
      DayCountConvention::Actual365Fixed,
      calendar_handle,
      BusinessDayConvention::ModifiedFollowing,
      curve);

  VanillaSwap seed(
      SwapType::Payer,
      1'000'000.0,
      Schedule(
          Date(2026, 1, 2),
          Date(2031, 1, 2),
          Period{1, TimeUnit::Years},
          *calendar_handle,
          BusinessDayConvention::ModifiedFollowing,
          BusinessDayConvention::ModifiedFollowing),
      Schedule(
          Date(2026, 1, 2),
          Date(2031, 1, 2),
          Period{1, TimeUnit::Years},
          *calendar_handle,
          BusinessDayConvention::ModifiedFollowing,
          BusinessDayConvention::ModifiedFollowing),
      0.03,
      DayCountConvention::Actual365Fixed,
      index);
  seed.set_pricing_engine(std::make_shared<DiscountingSwapEngine>(curve));
  const double par_rate = seed.fair_rate();
  const std::vector<NettingTrade> portfolio = make_mixed_swap_portfolio(index, par_rate);

  const std::vector<BucketedRateInstrumentDelta> bumped = bucketed_portfolio_instrument_delta_1bp(
      portfolio,
      reference_date,
      market_instruments,
      DayCountConvention::Actual365Fixed,
      calendar,
      BusinessDayConvention::ModifiedFollowing);
  const BucketedRateInstrumentSensitivityResult aadc =
      bucketed_portfolio_instrument_sensitivity_aadc_1bp(
          portfolio,
          reference_date,
          market_instruments,
          DayCountConvention::Actual365Fixed,
          calendar,
          BusinessDayConvention::ModifiedFollowing);

  expect_close(ctx, "aadc bucketed delta bucket count", static_cast<double>(aadc.deltas.size()), 21.0, 1e-12);
  expect_close(ctx, "aadc base npv parity", aadc.base_npv, portfolio_npv(portfolio, curve), 1e-8);

  double max_bucket_diff = 0.0;
  for (std::size_t i = 0; i < bumped.size(); ++i) {
    max_bucket_diff = std::max(max_bucket_diff, std::fabs(bumped[i].pv_change_1bp - aadc.deltas[i].pv_change_1bp));
  }
  expect_close(ctx, "aadc max bucket diff", max_bucket_diff, 0.0, 2.0);
}

}  // namespace

int main() {
  TestContext ctx;
  std::cout << "Running swap pricing tests\n";
  test_swap_par_rate(ctx);
  test_amc_swap_pricing(ctx);
  test_bucketed_portfolio_delta(ctx);
  test_aadc_bucketed_portfolio_delta(ctx);
  if (ctx.failures == 0) {
    std::cout << "All swap pricing tests passed.\n";
    return 0;
  }
  std::cout << "Swap pricing tests failed: " << ctx.failures << " failure(s).\n";
  return 1;
}
