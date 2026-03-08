#include "rates/curve_bootstrap.hpp"
#include "rates/portfolio_examples.hpp"
#include "rates/pricing_engines.hpp"
#include "rates/risk.hpp"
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

std::shared_ptr<const rates::LogLinearDiscountCurve> make_market_curve(
    const std::vector<rates::RateInstrumentQuote>& instruments) {
  using namespace rates;
  const Date reference_date(2025, 1, 2);
  const WeekendOnlyCalendar calendar;
  return bootstrap_log_linear_discount_curve(
      reference_date,
      instruments,
      DayCountConvention::Actual365Fixed,
      calendar,
      BusinessDayConvention::ModifiedFollowing);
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
    const std::shared_ptr<rates::IborIndex>&,
    std::size_t copies) {
  using namespace rates;
  std::vector<NettingTrade> trades;
  trades.reserve(seed_portfolio.size() * copies);
  for (std::size_t copy = 0; copy < copies; ++copy) {
    for (const NettingTrade& trade : seed_portfolio) {
      trades.push_back(NettingTrade{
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

double max_rel_diff(double lhs, double rhs) {
  const double scale = std::max({1.0, std::fabs(lhs), std::fabs(rhs)});
  return std::fabs(lhs - rhs) / scale;
}

struct BenchCase {
  std::string label;
  std::vector<rates::NettingTrade> trades;
  rates::ExposureSimulationConfig config;
  std::optional<rates::CsaTerms> csa_terms;
};

struct BenchResult {
  std::string label;
  double raw_seconds = 0.0;
  double aadc_setup_seconds = 0.0;
  double aadc_replay_seconds = 0.0;
  double aadc_total_seconds = 0.0;
  double replay_speedup = 0.0;
  double total_speedup = 0.0;
  double max_cube_abs_diff = 0.0;
  double cva_abs_diff = 0.0;
  double dva_abs_diff = 0.0;
  double cva_rel_diff = 0.0;
  double dva_rel_diff = 0.0;
};

struct RateRiskBenchResult {
  double raw_seconds = 0.0;
  double aadc_setup_seconds = 0.0;
  double aadc_replay_seconds = 0.0;
  double aadc_total_seconds = 0.0;
  double replay_speedup = 0.0;
  double total_speedup = 0.0;
  double base_npv_abs_diff = 0.0;
  double max_bucket_abs_diff = 0.0;
};

BenchResult run_case(
    const BenchCase& bench_case,
    const std::shared_ptr<const rates::HullWhite>& model,
    const rates::Counterparty& counterparty,
    const rates::Counterparty& own_party) {
  using namespace rates;
  const NettingSet set(bench_case.label, bench_case.trades, counterparty, own_party, bench_case.csa_terms);
  const BilateralXvaCalculator calculator(model->term_structure());
  const HullWhiteExposureSimulator raw_simulator(model);
  HullWhiteAadcExposureSimulator aadc_simulator(model);

  std::vector<double> raw_timings;
  std::vector<double> aadc_setup_timings;
  std::vector<double> aadc_replay_timings;
  raw_timings.reserve(kRuns);
  aadc_setup_timings.reserve(kRuns);
  aadc_replay_timings.reserve(kRuns);

  XvaReport raw_report;
  XvaReport aadc_report;
  ExposureCube raw_cube;
  ExposureCube aadc_cube;

  for (int run = 0; run < kRuns; ++run) {
    const auto raw_start = std::chrono::steady_clock::now();
    raw_cube = raw_simulator.simulate(set, bench_case.config);
    raw_report = calculator.calculate(set, raw_cube);
    const auto raw_end = std::chrono::steady_clock::now();
    raw_timings.push_back(std::chrono::duration<double>(raw_end - raw_start).count());

    const auto setup_start = std::chrono::steady_clock::now();
    HullWhiteAadcExposureSimulator::PreparedKernels prepared = aadc_simulator.prepare(set, bench_case.config);
    const auto setup_end = std::chrono::steady_clock::now();
    aadc_setup_timings.push_back(std::chrono::duration<double>(setup_end - setup_start).count());

    const auto replay_start = std::chrono::steady_clock::now();
    aadc_cube = aadc_simulator.simulate_prepared(set, bench_case.config, prepared);
    aadc_report = calculator.calculate(set, aadc_cube);
    const auto replay_end = std::chrono::steady_clock::now();
    aadc_replay_timings.push_back(std::chrono::duration<double>(replay_end - replay_start).count());
  }

  BenchResult result;
  result.label = bench_case.label;
  result.raw_seconds = median(raw_timings);
  result.aadc_setup_seconds = median(aadc_setup_timings);
  result.aadc_replay_seconds = median(aadc_replay_timings);
  result.aadc_total_seconds = result.aadc_setup_seconds + result.aadc_replay_seconds;
  result.replay_speedup =
      result.aadc_replay_seconds > 0.0 ? result.raw_seconds / result.aadc_replay_seconds : 0.0;
  result.total_speedup =
      result.aadc_total_seconds > 0.0 ? result.raw_seconds / result.aadc_total_seconds : 0.0;
  result.max_cube_abs_diff = std::max(
      std::max(max_abs_diff(raw_cube.trade_npvs, aadc_cube.trade_npvs), max_abs_diff(raw_cube.netting_npvs, aadc_cube.netting_npvs)),
      std::max(
          max_abs_diff(raw_cube.collateral_balances, aadc_cube.collateral_balances),
          max_abs_diff(raw_cube.collateralized_npvs, aadc_cube.collateralized_npvs)));
  result.cva_abs_diff = std::fabs(raw_report.cva - aadc_report.cva);
  result.dva_abs_diff = std::fabs(raw_report.dva - aadc_report.dva);
  result.cva_rel_diff = max_rel_diff(raw_report.cva, aadc_report.cva);
  result.dva_rel_diff = max_rel_diff(raw_report.dva, aadc_report.dva);
  return result;
}

RateRiskBenchResult run_rate_risk_case(
    const std::vector<rates::NettingTrade>& portfolio,
    const std::vector<rates::RateInstrumentQuote>& market_instruments) {
  using namespace rates;
  const Date reference_date(2025, 1, 2);
  const WeekendOnlyCalendar calendar;

  std::vector<double> raw_timings;
  std::vector<double> aadc_setup_timings;
  std::vector<double> aadc_replay_timings;
  raw_timings.reserve(kRuns);
  aadc_setup_timings.reserve(kRuns);
  aadc_replay_timings.reserve(kRuns);

  std::vector<BucketedRateInstrumentDelta> raw_bucketed;
  BucketedRateInstrumentSensitivityResult aadc_bucketed;

  for (int run = 0; run < kRuns; ++run) {
    const auto raw_start = std::chrono::steady_clock::now();
    raw_bucketed = bucketed_portfolio_instrument_delta_1bp(
        portfolio,
        reference_date,
        market_instruments,
        DayCountConvention::Actual365Fixed,
        calendar,
        BusinessDayConvention::ModifiedFollowing);
    const auto raw_end = std::chrono::steady_clock::now();
    raw_timings.push_back(std::chrono::duration<double>(raw_end - raw_start).count());

    const auto setup_start = std::chrono::steady_clock::now();
    const PreparedBucketedRateInstrumentSensitivityProgram prepared =
        prepare_bucketed_portfolio_instrument_sensitivity_aadc(
            portfolio,
            reference_date,
            market_instruments,
            DayCountConvention::Actual365Fixed,
            calendar,
            BusinessDayConvention::ModifiedFollowing);
    const auto setup_end = std::chrono::steady_clock::now();
    aadc_setup_timings.push_back(std::chrono::duration<double>(setup_end - setup_start).count());

    const auto replay_start = std::chrono::steady_clock::now();
    aadc_bucketed = bucketed_portfolio_instrument_sensitivity_aadc_1bp(prepared, market_instruments);
    const auto replay_end = std::chrono::steady_clock::now();
    aadc_replay_timings.push_back(std::chrono::duration<double>(replay_end - replay_start).count());
  }

  const auto curve = make_market_curve(market_instruments);
  const double raw_base_npv = portfolio_npv(portfolio, curve);
  double max_bucket_abs_diff = 0.0;
  for (std::size_t i = 0; i < raw_bucketed.size() && i < aadc_bucketed.deltas.size(); ++i) {
    max_bucket_abs_diff = std::max(
        max_bucket_abs_diff,
        std::fabs(raw_bucketed[i].pv_change_1bp - aadc_bucketed.deltas[i].pv_change_1bp));
  }

  RateRiskBenchResult result;
  result.raw_seconds = median(raw_timings);
  result.aadc_setup_seconds = median(aadc_setup_timings);
  result.aadc_replay_seconds = median(aadc_replay_timings);
  result.aadc_total_seconds = result.aadc_setup_seconds + result.aadc_replay_seconds;
  result.replay_speedup =
      result.aadc_replay_seconds > 0.0 ? result.raw_seconds / result.aadc_replay_seconds : 0.0;
  result.total_speedup =
      result.aadc_total_seconds > 0.0 ? result.raw_seconds / result.aadc_total_seconds : 0.0;
  result.base_npv_abs_diff = std::fabs(raw_base_npv - aadc_bucketed.base_npv);
  result.max_bucket_abs_diff = max_bucket_abs_diff;
  return result;
}

}  // namespace

int main() {
  using namespace rates;
  const auto curve = make_curve();
  const auto index = make_index(curve);
  const double fair_rate = fair_swap_rate(curve, index);
  const auto model = std::make_shared<HullWhite>(curve, 0.05, 0.01);
  const auto cpty_curve =
      std::make_shared<FlatHazardRateCurve>(Date(2025, 1, 2), DayCountConvention::Actual365Fixed, 0.02);
  const auto own_curve =
      std::make_shared<FlatHazardRateCurve>(Date(2025, 1, 2), DayCountConvention::Actual365Fixed, 0.015);
  const Counterparty counterparty("cp", 0.4, cpty_curve);
  const Counterparty own_party("own", 0.4, own_curve);
  const std::vector<RateInstrumentQuote> market_instruments = make_market_instruments();
  const auto market_curve = make_market_curve(market_instruments);
  const auto market_index = make_index(market_curve);
  const double market_fair_rate = fair_swap_rate(market_curve, market_index);
  const std::vector<NettingTrade> market_seed_portfolio =
      make_mixed_swap_portfolio(market_index, market_fair_rate);
  const std::vector<NettingTrade> market_portfolio = scale_portfolio(market_seed_portfolio, market_index, 5);
  const std::vector<NettingTrade> mixed_10_portfolio = make_mixed_swap_portfolio(index, fair_rate);
  const std::vector<NettingTrade> mixed_50_portfolio = scale_portfolio(mixed_10_portfolio, index, 5);
  const std::vector<NettingTrade> mixed_100_portfolio = scale_portfolio(mixed_10_portfolio, index, 10);

  const std::vector<BenchCase> cases = {
      {
          "small_single_swap",
          {NettingTrade{"payer_trade", make_swap(SwapType::Payer, fair_rate, index)}},
          ExposureSimulationConfig{512, 12345ULL, true, {}},
          std::nullopt,
      },
      {
          "mixed_50_swap",
          mixed_50_portfolio,
          ExposureSimulationConfig{8192, 12345ULL, true, {}},
          CsaTerms{true, 0.0, 0.0, 0.0, 0.0, 1, 1},
      },
      {
          "mixed_100_swap_heavy",
          mixed_100_portfolio,
          ExposureSimulationConfig{8192, 12345ULL, true, {}},
          CsaTerms{true, 0.0, 0.0, 0.0, 0.0, 1, 1},
      },
  };

  std::cout << "Running XVA raw vs AADC-style benchmark\n";
  std::cout << std::fixed << std::setprecision(6);
  for (const BenchCase& bench_case : cases) {
    const BenchResult result = run_case(bench_case, model, counterparty, own_party);
    std::cout << "\nCase: " << result.label << '\n';
    std::cout << "  raw_seconds        : " << result.raw_seconds << '\n';
    std::cout << "  aadc_setup_seconds : " << result.aadc_setup_seconds << '\n';
    std::cout << "  aadc_replay_seconds: " << result.aadc_replay_seconds << '\n';
    std::cout << "  aadc_total_seconds : " << result.aadc_total_seconds << '\n';
    std::cout << "  replay_speedup     : " << result.replay_speedup << '\n';
    std::cout << "  total_speedup      : " << result.total_speedup << '\n';
    std::cout << "  max_cube_abs_diff  : " << result.max_cube_abs_diff << '\n';
    std::cout << "  cva_abs_diff       : " << result.cva_abs_diff << '\n';
    std::cout << "  dva_abs_diff       : " << result.dva_abs_diff << '\n';
    std::cout << "  cva_rel_diff       : " << result.cva_rel_diff << '\n';
    std::cout << "  dva_rel_diff       : " << result.dva_rel_diff << '\n';
  }

  const RateRiskBenchResult rate_risk = run_rate_risk_case(market_portfolio, market_instruments);
  std::cout << "\nBucketed rates sensitivity raw vs AADC-style benchmark\n";
  std::cout << "  raw_seconds        : " << rate_risk.raw_seconds << '\n';
  std::cout << "  aadc_setup_seconds : " << rate_risk.aadc_setup_seconds << '\n';
  std::cout << "  aadc_replay_seconds: " << rate_risk.aadc_replay_seconds << '\n';
  std::cout << "  aadc_total_seconds : " << rate_risk.aadc_total_seconds << '\n';
  std::cout << "  replay_speedup     : " << rate_risk.replay_speedup << '\n';
  std::cout << "  total_speedup      : " << rate_risk.total_speedup << '\n';
  std::cout << "  base_npv_abs_diff  : " << rate_risk.base_npv_abs_diff << '\n';
  std::cout << "  max_bucket_abs_diff: " << rate_risk.max_bucket_abs_diff << '\n';

  return 0;
}
