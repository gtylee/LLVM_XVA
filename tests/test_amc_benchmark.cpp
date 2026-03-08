#include "rates/portfolio_examples.hpp"
#include "rates/pricing_engines.hpp"
#include "rates/xva_calculator.hpp"
#include "rates/xva_exposure.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {

constexpr int kRuns = 3;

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

std::shared_ptr<const rates::LogLinearSurvivalCurve> make_credit_curve(
    const std::vector<double>& annual_hazards) {
  using namespace rates;
  const Date reference_date(2025, 1, 2);
  std::vector<Date> dates;
  std::vector<double> survivals;
  double cumulative_hazard = 0.0;
  for (std::size_t i = 0; i < annual_hazards.size(); ++i) {
    cumulative_hazard += annual_hazards[i];
    dates.push_back(reference_date.add_months(12 * static_cast<int>(i + 1)));
    survivals.push_back(std::exp(-cumulative_hazard));
  }
  return std::make_shared<rates::LogLinearSurvivalCurve>(
      reference_date, std::move(dates), std::move(survivals), rates::DayCountConvention::Actual365Fixed);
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

double fair_swap_rate(
    const std::shared_ptr<const rates::LogLinearDiscountCurve>& curve,
    const std::shared_ptr<rates::IborIndex>& index) {
  using namespace rates;
  VanillaSwap swap = make_swap(SwapType::Payer, 0.03, index);
  swap.set_pricing_engine(std::make_shared<DiscountingSwapEngine>(curve));
  return swap.fair_rate();
}

std::vector<rates::NettingTrade> scale_portfolio(
    const std::vector<rates::NettingTrade>& seed_portfolio,
    std::size_t copies) {
  std::vector<rates::NettingTrade> trades;
  trades.reserve(seed_portfolio.size() * copies);
  for (std::size_t copy = 0; copy < copies; ++copy) {
    for (const rates::NettingTrade& trade : seed_portfolio) {
      trades.push_back(rates::NettingTrade{
          trade.id + "_copy_" + std::to_string(copy + 1),
          trade.swap,
      });
    }
  }
  return trades;
}

double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  const std::size_t n = values.size();
  return n % 2 == 1 ? values[n / 2] : 0.5 * (values[n / 2 - 1] + values[n / 2]);
}

double max_abs_diff(const std::vector<double>& lhs, const std::vector<double>& rhs) {
  double max_diff = 0.0;
  for (std::size_t i = 0; i < lhs.size() && i < rhs.size(); ++i) {
    max_diff = std::max(max_diff, std::fabs(lhs[i] - rhs[i]));
  }
  return max_diff;
}

struct BenchCase {
  std::string label;
  std::vector<rates::NettingTrade> trades;
  rates::ExposureSimulationConfig xva_config;
  rates::AmcSimulationConfig amc_config;
};

struct BenchResult {
  std::string label;
  double raw_exact_seconds = 0.0;
  double raw_amc_seconds = 0.0;
  double aadc_amc_setup_seconds = 0.0;
  double aadc_amc_replay_seconds = 0.0;
  double aadc_amc_total_seconds = 0.0;
  double replay_speedup_vs_raw_amc = 0.0;
  double total_speedup_vs_raw_amc = 0.0;
  double raw_amc_cva_abs_diff = 0.0;
  double raw_amc_dva_abs_diff = 0.0;
  double aadc_amc_cva_abs_diff = 0.0;
  double aadc_amc_dva_abs_diff = 0.0;
  double raw_vs_aadc_amc_cva_abs_diff = 0.0;
  double raw_vs_aadc_amc_dva_abs_diff = 0.0;
  double raw_vs_aadc_amc_cube_abs_diff = 0.0;
};

BenchResult run_case(
    const BenchCase& bench_case,
    const std::shared_ptr<const rates::HullWhite>& model,
    const rates::Counterparty& counterparty,
    const rates::Counterparty& own_party) {
  using namespace rates;
  const NettingSet set(bench_case.label, bench_case.trades, counterparty, own_party);
  const BilateralXvaCalculator calculator(model->term_structure());
  const HullWhiteExposureSimulator raw_exact_simulator(model);
  const HullWhiteAmcExposureSimulator raw_amc_simulator(model, bench_case.amc_config);
  HullWhiteAadcAmcExposureSimulator aadc_amc_simulator(model, bench_case.amc_config);

  std::vector<double> raw_exact_timings;
  std::vector<double> raw_amc_timings;
  std::vector<double> aadc_amc_setup_timings;
  std::vector<double> aadc_amc_replay_timings;
  raw_exact_timings.reserve(kRuns);
  raw_amc_timings.reserve(kRuns);
  aadc_amc_setup_timings.reserve(kRuns);
  aadc_amc_replay_timings.reserve(kRuns);

  XvaReport raw_exact_report;
  XvaReport raw_amc_report;
  XvaReport aadc_amc_report;
  ExposureCube raw_amc_cube;
  ExposureCube aadc_amc_cube;

  for (int run = 0; run < kRuns; ++run) {
    const auto raw_exact_start = std::chrono::steady_clock::now();
    const ExposureCube raw_exact_cube = raw_exact_simulator.simulate(set, bench_case.xva_config);
    raw_exact_report = calculator.calculate(set, raw_exact_cube);
    const auto raw_exact_end = std::chrono::steady_clock::now();
    raw_exact_timings.push_back(std::chrono::duration<double>(raw_exact_end - raw_exact_start).count());

    const auto raw_amc_start = std::chrono::steady_clock::now();
    raw_amc_cube = raw_amc_simulator.simulate(set, bench_case.xva_config);
    raw_amc_report = calculator.calculate(set, raw_amc_cube);
    const auto raw_amc_end = std::chrono::steady_clock::now();
    raw_amc_timings.push_back(std::chrono::duration<double>(raw_amc_end - raw_amc_start).count());

    const auto aadc_amc_setup_start = std::chrono::steady_clock::now();
    HullWhiteAadcAmcExposureSimulator::PreparedKernels prepared =
        aadc_amc_simulator.prepare(set, bench_case.xva_config);
    const auto aadc_amc_setup_end = std::chrono::steady_clock::now();
    aadc_amc_setup_timings.push_back(
        std::chrono::duration<double>(aadc_amc_setup_end - aadc_amc_setup_start).count());

    const auto aadc_amc_replay_start = std::chrono::steady_clock::now();
    aadc_amc_cube = aadc_amc_simulator.simulate_prepared(set, bench_case.xva_config, prepared);
    aadc_amc_report = calculator.calculate(set, aadc_amc_cube);
    const auto aadc_amc_replay_end = std::chrono::steady_clock::now();
    aadc_amc_replay_timings.push_back(
        std::chrono::duration<double>(aadc_amc_replay_end - aadc_amc_replay_start).count());
  }

  BenchResult result;
  result.label = bench_case.label;
  result.raw_exact_seconds = median(raw_exact_timings);
  result.raw_amc_seconds = median(raw_amc_timings);
  result.aadc_amc_setup_seconds = median(aadc_amc_setup_timings);
  result.aadc_amc_replay_seconds = median(aadc_amc_replay_timings);
  result.aadc_amc_total_seconds = result.aadc_amc_setup_seconds + result.aadc_amc_replay_seconds;
  result.replay_speedup_vs_raw_amc =
      result.aadc_amc_replay_seconds > 0.0 ? result.raw_amc_seconds / result.aadc_amc_replay_seconds : 0.0;
  result.total_speedup_vs_raw_amc =
      result.aadc_amc_total_seconds > 0.0 ? result.raw_amc_seconds / result.aadc_amc_total_seconds : 0.0;
  result.raw_amc_cva_abs_diff = std::fabs(raw_amc_report.cva - raw_exact_report.cva);
  result.raw_amc_dva_abs_diff = std::fabs(raw_amc_report.dva - raw_exact_report.dva);
  result.aadc_amc_cva_abs_diff = std::fabs(aadc_amc_report.cva - raw_exact_report.cva);
  result.aadc_amc_dva_abs_diff = std::fabs(aadc_amc_report.dva - raw_exact_report.dva);
  result.raw_vs_aadc_amc_cva_abs_diff = std::fabs(aadc_amc_report.cva - raw_amc_report.cva);
  result.raw_vs_aadc_amc_dva_abs_diff = std::fabs(aadc_amc_report.dva - raw_amc_report.dva);
  result.raw_vs_aadc_amc_cube_abs_diff = std::max(
      std::max(max_abs_diff(raw_amc_cube.trade_npvs, aadc_amc_cube.trade_npvs),
               max_abs_diff(raw_amc_cube.netting_npvs, aadc_amc_cube.netting_npvs)),
      std::max(max_abs_diff(raw_amc_cube.collateral_balances, aadc_amc_cube.collateral_balances),
               max_abs_diff(raw_amc_cube.collateralized_npvs, aadc_amc_cube.collateralized_npvs)));
  return result;
}

}  // namespace

int main() {
  using namespace rates;
  const auto curve = make_curve();
  const auto index = make_index(curve);
  const double fair_rate = fair_swap_rate(curve, index);
  const auto model = std::make_shared<HullWhite>(curve, 0.05, 0.01);
  const auto counterparty_curve =
      make_credit_curve({0.0300, 0.0275, 0.0240, 0.0220, 0.0210, 0.0200, 0.0190, 0.0180, 0.0175, 0.0170});
  const auto own_curve =
      make_credit_curve({0.0100, 0.0110, 0.0120, 0.0135, 0.0150, 0.0165, 0.0180, 0.0190, 0.0200, 0.0210});
  const Counterparty counterparty("counterparty", 0.4, counterparty_curve);
  const Counterparty own_party("own", 0.4, own_curve);

  const std::vector<NettingTrade> seed_portfolio = make_mixed_swap_portfolio(index, fair_rate);
  const std::vector<BenchCase> cases = {
      {
          "single_swap",
          {NettingTrade{"payer_trade", make_swap(SwapType::Payer, fair_rate + 0.01, index)}},
          ExposureSimulationConfig{4096, 12345ULL, true, {}},
          AmcSimulationConfig{4096, 12345ULL, true, 4, {}},
      },
      {
          "mixed_50_swap",
          scale_portfolio(seed_portfolio, 5),
          ExposureSimulationConfig{8192, 12345ULL, true, {}},
          AmcSimulationConfig{8192, 12345ULL, true, 4, {}},
      },
      {
          "mixed_100_swap",
          scale_portfolio(seed_portfolio, 10),
          ExposureSimulationConfig{8192, 12345ULL, true, {}},
          AmcSimulationConfig{8192, 12345ULL, true, 4, {}},
      },
  };

  std::cout << "Running AMC XVA benchmark\n";
  std::cout << "Comparing exact raw XVA vs raw AMC XVA vs AADC-style AMC XVA\n";
  std::cout << std::fixed << std::setprecision(6);
  for (const BenchCase& bench_case : cases) {
    const BenchResult result = run_case(bench_case, model, counterparty, own_party);
    std::cout << "\nCase: " << result.label << '\n';
    std::cout << "  raw_exact_seconds              : " << result.raw_exact_seconds << '\n';
    std::cout << "  raw_amc_seconds                : " << result.raw_amc_seconds << '\n';
    std::cout << "  aadc_amc_setup_seconds         : " << result.aadc_amc_setup_seconds << '\n';
    std::cout << "  aadc_amc_replay_seconds        : " << result.aadc_amc_replay_seconds << '\n';
    std::cout << "  aadc_amc_total_seconds         : " << result.aadc_amc_total_seconds << '\n';
    std::cout << "  replay_speedup_vs_raw_amc      : " << result.replay_speedup_vs_raw_amc << '\n';
    std::cout << "  total_speedup_vs_raw_amc       : " << result.total_speedup_vs_raw_amc << '\n';
    std::cout << "  raw_amc_cva_abs_diff           : " << result.raw_amc_cva_abs_diff << '\n';
    std::cout << "  raw_amc_dva_abs_diff           : " << result.raw_amc_dva_abs_diff << '\n';
    std::cout << "  aadc_amc_cva_abs_diff          : " << result.aadc_amc_cva_abs_diff << '\n';
    std::cout << "  aadc_amc_dva_abs_diff          : " << result.aadc_amc_dva_abs_diff << '\n';
    std::cout << "  raw_vs_aadc_amc_cva_abs_diff   : " << result.raw_vs_aadc_amc_cva_abs_diff << '\n';
    std::cout << "  raw_vs_aadc_amc_dva_abs_diff   : " << result.raw_vs_aadc_amc_dva_abs_diff << '\n';
    std::cout << "  raw_vs_aadc_amc_cube_abs_diff  : " << result.raw_vs_aadc_amc_cube_abs_diff << '\n';
  }

  return 0;
}
