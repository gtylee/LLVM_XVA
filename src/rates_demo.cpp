#include "rates/pricing_engines.hpp"

#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <vector>

int main() {
  using namespace rates;

  const Date reference_date(2025, 1, 2);
  std::vector<Date> dates;
  std::vector<double> discounts;
  for (int year = 1; year <= 10; ++year) {
    dates.push_back(Date(2025 + year, 1, 2));
    discounts.push_back(std::exp(-0.03 * static_cast<double>(year)));
  }
  const auto curve = std::make_shared<LogLinearDiscountCurve>(
      reference_date, std::move(dates), std::move(discounts), DayCountConvention::Actual365Fixed);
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
      SwapType::Payer, 1'000'000.0, schedule, schedule, 0.03, DayCountConvention::Actual365Fixed, index);
  seed_swap.set_pricing_engine(std::make_shared<DiscountingSwapEngine>(curve));

  const double fair_rate = seed_swap.fair_rate();
  VanillaSwap off_market_swap(
      SwapType::Payer,
      1'000'000.0,
      schedule,
      schedule,
      fair_rate + 0.01,
      DayCountConvention::Actual365Fixed,
      index);
  off_market_swap.set_pricing_engine(std::make_shared<DiscountingSwapEngine>(curve));
  const double discounting_swap_npv = off_market_swap.NPV();
  VanillaSwap underlying(
      SwapType::Payer,
      1'000'000.0,
      schedule,
      schedule,
      fair_rate,
      DayCountConvention::Actual365Fixed,
      index);

  Swaption swaption(std::move(underlying), EuropeanExercise{Date(2026, 1, 2)});
  const auto model = std::make_shared<HullWhite>(curve, 0.05, 0.01);
  const AmcSimulationConfig amc_config{8192, 12345ULL, true, 4, {}};

  swaption.set_pricing_engine(std::make_shared<JamshidianSwaptionEngine>(model));
  const double analytic = swaption.NPV();

  swaption.set_pricing_engine(std::make_shared<HullWhiteMonteCarloEngine>(model, 12000, 48, 12345ULL, true));
  const SwaptionResults mc = swaption.results();

  const auto amc_raw_start = std::chrono::steady_clock::now();
  off_market_swap.set_pricing_engine(std::make_shared<HullWhiteAmcSwapEngine>(model, amc_config));
  const double raw_amc_npv = off_market_swap.NPV();
  const auto amc_raw_end = std::chrono::steady_clock::now();

  HullWhiteAadcAmcSwapEngine aadc_amc_engine(model, amc_config);
  const auto amc_setup_start = std::chrono::steady_clock::now();
  HullWhiteAadcAmcSwapEngine::PreparedKernels prepared = aadc_amc_engine.prepare(off_market_swap);
  const auto amc_setup_end = std::chrono::steady_clock::now();
  const auto amc_replay_start = std::chrono::steady_clock::now();
  const double aadc_amc_npv = aadc_amc_engine.calculate_prepared(off_market_swap, prepared).npv;
  const auto amc_replay_end = std::chrono::steady_clock::now();

  std::cout << std::fixed << std::setprecision(6);
  std::cout << "Fair swap rate          : " << fair_rate << '\n';
  std::cout << "Discounting swap PV     : " << discounting_swap_npv << '\n';
  std::cout << "AMC raw swap PV         : " << raw_amc_npv << '\n';
  std::cout << "AMC AADC swap PV        : " << aadc_amc_npv << '\n';
  std::cout << "Raw vs discounting diff : " << std::fabs(raw_amc_npv - discounting_swap_npv) << '\n';
  std::cout << "AADC vs discounting diff: " << std::fabs(aadc_amc_npv - discounting_swap_npv) << '\n';
  std::cout << "AMC PV abs diff         : " << std::fabs(raw_amc_npv - aadc_amc_npv) << '\n';
  std::cout << "AMC raw runtime (s)     : " << std::chrono::duration<double>(amc_raw_end - amc_raw_start).count() << '\n';
  std::cout << "AMC AADC setup (s)      : "
            << std::chrono::duration<double>(amc_setup_end - amc_setup_start).count() << '\n';
  std::cout << "AMC AADC replay (s)     : "
            << std::chrono::duration<double>(amc_replay_end - amc_replay_start).count() << '\n';
  std::cout << "Hull-White analytic PV  : " << analytic << '\n';
  std::cout << "Hull-White Monte Carlo  : " << mc.npv << '\n';
  std::cout << "Monte Carlo std. error  : " << mc.standard_error << '\n';
  return 0;
}
