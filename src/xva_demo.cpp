#include "rates/curve_bootstrap.hpp"
#include "rates/pricing_engines.hpp"
#include "rates/portfolio_examples.hpp"
#include "rates/risk.hpp"
#include "rates/xva_calculator.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <stdexcept>
#include <vector>

namespace {

std::vector<rates::RateInstrumentQuote> make_rate_instruments() {
  using namespace rates;
  std::vector<RateInstrumentQuote> instruments;
  instruments.push_back({"dep_12m", RateInstrumentType::Deposit, Date(2026, 1, 2), 0.0240});
  instruments.push_back({"swap_13m", RateInstrumentType::Swap, Date(2026, 2, 2), 0.0245});
  instruments.push_back({"swap_14m", RateInstrumentType::Swap, Date(2026, 3, 2), 0.0250});
  instruments.push_back({"swap_15m", RateInstrumentType::Swap, Date(2026, 4, 2), 0.0256});
  instruments.push_back({"swap_16m", RateInstrumentType::Swap, Date(2026, 5, 2), 0.0261});
  instruments.push_back({"swap_17m", RateInstrumentType::Swap, Date(2026, 6, 2), 0.0266});
  instruments.push_back({"swap_18m", RateInstrumentType::Swap, Date(2026, 7, 2), 0.0271});
  instruments.push_back({"swap_19m", RateInstrumentType::Swap, Date(2026, 8, 2), 0.0275});
  instruments.push_back({"swap_20m", RateInstrumentType::Swap, Date(2026, 9, 2), 0.0279});
  instruments.push_back({"swap_21m", RateInstrumentType::Swap, Date(2026, 10, 2), 0.0284});
  instruments.push_back({"swap_22m", RateInstrumentType::Swap, Date(2026, 11, 2), 0.0288});
  instruments.push_back({"swap_23m", RateInstrumentType::Swap, Date(2026, 12, 2), 0.0292});
  instruments.push_back({"swap_24m", RateInstrumentType::Swap, Date(2027, 1, 2), 0.0296});
  instruments.push_back({"swap_3y", RateInstrumentType::Swap, Date(2028, 1, 2), 0.0315});
  instruments.push_back({"swap_4y", RateInstrumentType::Swap, Date(2029, 1, 2), 0.0328});
  instruments.push_back({"swap_5y", RateInstrumentType::Swap, Date(2030, 1, 2), 0.0340});
  instruments.push_back({"swap_6y", RateInstrumentType::Swap, Date(2031, 1, 2), 0.0342});
  instruments.push_back({"swap_7y", RateInstrumentType::Swap, Date(2032, 1, 2), 0.0338});
  instruments.push_back({"swap_8y", RateInstrumentType::Swap, Date(2033, 1, 2), 0.0330});
  instruments.push_back({"swap_9y", RateInstrumentType::Swap, Date(2034, 1, 2), 0.0322});
  instruments.push_back({"swap_10y", RateInstrumentType::Swap, Date(2035, 1, 2), 0.0315});
  return instruments;
}

std::shared_ptr<const rates::LogLinearDiscountCurve> make_curve(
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

std::shared_ptr<const rates::LogLinearSurvivalCurve> make_credit_curve(
    const std::vector<double>& annual_hazards) {
  using namespace rates;
  const Date reference_date(2025, 1, 2);
  std::vector<Date> dates;
  std::vector<double> survivals;
  dates.reserve(annual_hazards.size());
  survivals.reserve(annual_hazards.size());

  double cumulative_hazard = 0.0;
  for (std::size_t i = 0; i < annual_hazards.size(); ++i) {
    cumulative_hazard += annual_hazards[i];
    dates.push_back(reference_date.add_months(12 * static_cast<int>(i + 1)));
    survivals.push_back(std::exp(-cumulative_hazard));
  }

  return std::make_shared<LogLinearSurvivalCurve>(
      reference_date, std::move(dates), std::move(survivals), DayCountConvention::Actual365Fixed);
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
    double nominal,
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
  return VanillaSwap(type, nominal, schedule, schedule, fixed_rate, DayCountConvention::Actual365Fixed, index);
}

double fair_rate(
    const std::shared_ptr<const rates::LogLinearDiscountCurve>& curve,
    const std::shared_ptr<rates::IborIndex>& index) {
  using namespace rates;
  VanillaSwap seed = make_swap(SwapType::Payer, 1'000'000.0, 0.03, index);
  // keep the deterministic engine path to solve the par fixed rate
  seed.set_pricing_engine(std::make_shared<DiscountingSwapEngine>(curve));
  return seed.fair_rate();
}

struct TimedRun {
  rates::XvaReport report;
  rates::ExposureCube cube;
  double seconds = 0.0;
};

struct TimedAadcRun {
  rates::XvaReport report;
  rates::ExposureCube cube;
  double prepare_seconds = 0.0;
  double replay_seconds = 0.0;
};

struct TimedRateSensitivityRun {
  rates::BucketedRateInstrumentSensitivityResult result;
  double prepare_seconds = 0.0;
  double replay_seconds = 0.0;
};

TimedRun run_report(
    const rates::NettingSet& netting_set,
    const rates::ExposureSimulator& simulator,
    const std::shared_ptr<const rates::HullWhite>& model,
    const rates::ExposureSimulationConfig& config) {
  using namespace rates;
  const auto start = std::chrono::steady_clock::now();
  const ExposureCube cube = simulator.simulate(netting_set, config);
  const BilateralXvaCalculator calculator(model->term_structure());
  const XvaReport report = calculator.calculate(netting_set, cube);
  const auto end = std::chrono::steady_clock::now();
  return TimedRun{
      report,
      cube,
      std::chrono::duration<double>(end - start).count(),
  };
}

TimedAadcRun run_aadc_report(
    const rates::NettingSet& netting_set,
    rates::HullWhiteAadcExposureSimulator& simulator,
    const std::shared_ptr<const rates::HullWhite>& model,
    const rates::ExposureSimulationConfig& config) {
  using namespace rates;
  const auto setup_start = std::chrono::steady_clock::now();
  HullWhiteAadcExposureSimulator::PreparedKernels prepared = simulator.prepare(netting_set, config);
  const auto setup_end = std::chrono::steady_clock::now();

  const auto replay_start = std::chrono::steady_clock::now();
  const ExposureCube cube = simulator.simulate_prepared(netting_set, config, prepared);
  const BilateralXvaCalculator calculator(model->term_structure());
  const XvaReport report = calculator.calculate(netting_set, cube);
  const auto replay_end = std::chrono::steady_clock::now();

  return TimedAadcRun{
      report,
      cube,
      std::chrono::duration<double>(setup_end - setup_start).count(),
      std::chrono::duration<double>(replay_end - replay_start).count(),
  };
}

TimedAadcRun run_aadc_report(
    const rates::NettingSet& netting_set,
    rates::HullWhiteAadcAmcExposureSimulator& simulator,
    const std::shared_ptr<const rates::HullWhite>& model,
    const rates::ExposureSimulationConfig& config) {
  using namespace rates;
  const auto setup_start = std::chrono::steady_clock::now();
  HullWhiteAadcAmcExposureSimulator::PreparedKernels prepared = simulator.prepare(netting_set, config);
  const auto setup_end = std::chrono::steady_clock::now();

  const auto replay_start = std::chrono::steady_clock::now();
  const ExposureCube cube = simulator.simulate_prepared(netting_set, config, prepared);
  const BilateralXvaCalculator calculator(model->term_structure());
  const XvaReport report = calculator.calculate(netting_set, cube);
  const auto replay_end = std::chrono::steady_clock::now();

  return TimedAadcRun{
      report,
      cube,
      std::chrono::duration<double>(setup_end - setup_start).count(),
      std::chrono::duration<double>(replay_end - replay_start).count(),
  };
}

TimedRateSensitivityRun run_aadc_rate_sensitivity(
    const std::vector<rates::NettingTrade>& portfolio,
    const std::vector<rates::RateInstrumentQuote>& instruments) {
  using namespace rates;
  const WeekendOnlyCalendar calendar;
  const auto setup_start = std::chrono::steady_clock::now();
  const PreparedBucketedRateInstrumentSensitivityProgram prepared =
      prepare_bucketed_portfolio_instrument_sensitivity_aadc(
          portfolio,
          Date(2025, 1, 2),
          instruments,
          DayCountConvention::Actual365Fixed,
          calendar,
          BusinessDayConvention::ModifiedFollowing);
  const auto setup_end = std::chrono::steady_clock::now();

  const auto replay_start = std::chrono::steady_clock::now();
  const BucketedRateInstrumentSensitivityResult result =
      bucketed_portfolio_instrument_sensitivity_aadc_1bp(prepared, instruments);
  const auto replay_end = std::chrono::steady_clock::now();

  return TimedRateSensitivityRun{
      result,
      std::chrono::duration<double>(setup_end - setup_start).count(),
      std::chrono::duration<double>(replay_end - replay_start).count(),
  };
}

double max_abs_diff(const std::vector<double>& lhs, const std::vector<double>& rhs) {
  double max_diff = 0.0;
  for (std::size_t i = 0; i < lhs.size() && i < rhs.size(); ++i) {
    max_diff = std::max(max_diff, std::fabs(lhs[i] - rhs[i]));
  }
  return max_diff;
}

double max_cube_abs_diff(const rates::ExposureCube& lhs, const rates::ExposureCube& rhs) {
  return std::max(
      std::max(max_abs_diff(lhs.trade_npvs, rhs.trade_npvs), max_abs_diff(lhs.netting_npvs, rhs.netting_npvs)),
      std::max(
          max_abs_diff(lhs.collateral_balances, rhs.collateral_balances),
          max_abs_diff(lhs.collateralized_npvs, rhs.collateralized_npvs)));
}

double sum_standalone_xva(
    const std::vector<rates::NettingTrade>& trades,
    const rates::Counterparty& counterparty,
    const rates::Counterparty& own_party,
    const std::shared_ptr<const rates::HullWhite>& model,
    const rates::ExposureSimulationConfig& config,
    bool use_csa,
    bool sum_cva) {
  using namespace rates;
  const HullWhiteExposureSimulator simulator(model);
  const CsaTerms csa_terms{true, 0.0, 0.0, 0.0, 0.0, 1, 1};
  double total = 0.0;
  for (const NettingTrade& trade : trades) {
    const NettingSet set(
        trade.id,
        {trade},
        counterparty,
        own_party,
        use_csa ? std::optional<CsaTerms>(csa_terms) : std::nullopt);
    const TimedRun run = run_report(set, simulator, model, config);
    total += sum_cva ? run.report.cva : run.report.dva;
  }
  return total;
}

}  // namespace

int main() {
  using namespace rates;

  const std::vector<RateInstrumentQuote> rate_instruments = make_rate_instruments();
  const auto curve = make_curve(rate_instruments);
  const auto index = make_index(curve);
  const double par_rate = fair_rate(curve, index);
  const auto model = std::make_shared<HullWhite>(curve, 0.05, 0.01);
  const auto counterparty_curve = make_credit_curve({0.0300, 0.0275, 0.0240, 0.0220, 0.0210,
                                                     0.0200, 0.0190, 0.0180, 0.0175, 0.0170});
  const auto own_curve = make_credit_curve({0.0100, 0.0110, 0.0120, 0.0135, 0.0150,
                                            0.0165, 0.0180, 0.0190, 0.0200, 0.0210});
  const Counterparty counterparty("counterparty", 0.4, counterparty_curve);
  const Counterparty own_party("own", 0.4, own_curve);

  const std::vector<NettingTrade> portfolio = make_mixed_swap_portfolio(index, par_rate);
  const double portfolio_base_npv = portfolio_npv(portfolio, curve);
  const WeekendOnlyCalendar calendar;
  const auto bucket_start = std::chrono::steady_clock::now();
  const std::vector<BucketedRateInstrumentDelta> bucketed_delta =
      bucketed_portfolio_instrument_delta_1bp(
          portfolio,
          Date(2025, 1, 2),
          rate_instruments,
          DayCountConvention::Actual365Fixed,
          calendar,
          BusinessDayConvention::ModifiedFollowing);
  const auto bucket_end = std::chrono::steady_clock::now();
  const TimedRateSensitivityRun aadc_bucketed_delta =
      run_aadc_rate_sensitivity(portfolio, rate_instruments);

  const NettingSet uncollateralized_set(
      "uncollat",
      portfolio,
      counterparty,
      own_party);

  const CsaTerms csa_terms{true, 0.0, 0.0, 0.0, 0.0, 1, 1};
  const NettingSet collateralized_set(
      "collat",
      portfolio,
      counterparty,
      own_party,
      csa_terms);

  const ExposureSimulationConfig config{4000, 12345ULL, true, {}};
  const AmcSimulationConfig amc_config{4000, 12345ULL, true, 4, {}};

  const HullWhiteExposureSimulator raw_simulator(model);
  HullWhiteAadcExposureSimulator aadc_simulator(model);
  const HullWhiteAmcExposureSimulator raw_amc_simulator(model, amc_config);
  HullWhiteAadcAmcExposureSimulator aadc_amc_simulator(model, amc_config);
  const TimedRun raw_uncollateralized = run_report(uncollateralized_set, raw_simulator, model, config);
  const TimedRun raw_collateralized = run_report(collateralized_set, raw_simulator, model, config);
  const TimedAadcRun aadc_uncollateralized = run_aadc_report(uncollateralized_set, aadc_simulator, model, config);
  const TimedRun raw_amc_uncollateralized = run_report(uncollateralized_set, raw_amc_simulator, model, config);
  const TimedAadcRun aadc_amc_uncollateralized =
      run_aadc_report(uncollateralized_set, aadc_amc_simulator, model, config);
  const std::vector<BucketedCreditDelta> credit_delta =
      bucketed_credit_delta_1bp(uncollateralized_set, raw_uncollateralized.cube, curve);
  const double standalone_cva =
      sum_standalone_xva(portfolio, counterparty, own_party, model, config, false, true);
  const double standalone_dva =
      sum_standalone_xva(portfolio, counterparty, own_party, model, config, false, false);

  std::cout << std::fixed << std::setprecision(6);
  std::cout << "Portfolio trades             : " << portfolio.size() << '\n';
  std::cout << "Portfolio total notional     : " << total_notional(portfolio) << '\n';
  std::cout << "Portfolio base NPV           : " << portfolio_base_npv << '\n';
  std::cout << "ATM swap fair rate           : " << par_rate << '\n';
  std::cout << "Counterparty 5Y hazard       : " << counterparty_curve->hazard_rate(5.0) << '\n';
  std::cout << "Own 5Y hazard                : " << own_curve->hazard_rate(5.0) << '\n';
  std::cout << "Raw uncollateralized CVA     : " << raw_uncollateralized.report.cva << '\n';
  std::cout << "Raw uncollateralized DVA     : " << raw_uncollateralized.report.dva << '\n';
  std::cout << "Raw collateralized CVA       : " << raw_collateralized.report.cva << '\n';
  std::cout << "Raw collateralized DVA       : " << raw_collateralized.report.dva << '\n';
  std::cout << "AADC uncollateralized CVA    : " << aadc_uncollateralized.report.cva << '\n';
  std::cout << "AADC uncollateralized DVA    : " << aadc_uncollateralized.report.dva << '\n';
  std::cout << "AMC raw uncollat CVA         : " << raw_amc_uncollateralized.report.cva << '\n';
  std::cout << "AMC raw uncollat DVA         : " << raw_amc_uncollateralized.report.dva << '\n';
  std::cout << "AMC AADC uncollat CVA        : " << aadc_amc_uncollateralized.report.cva << '\n';
  std::cout << "AMC AADC uncollat DVA        : " << aadc_amc_uncollateralized.report.dva << '\n';
  std::cout << "AADC abs diff CVA            : "
            << std::fabs(aadc_uncollateralized.report.cva - raw_uncollateralized.report.cva) << '\n';
  std::cout << "AADC abs diff DVA            : "
            << std::fabs(aadc_uncollateralized.report.dva - raw_uncollateralized.report.dva) << '\n';
  std::cout << "AMC raw abs diff CVA         : "
            << std::fabs(raw_amc_uncollateralized.report.cva - raw_uncollateralized.report.cva) << '\n';
  std::cout << "AMC raw abs diff DVA         : "
            << std::fabs(raw_amc_uncollateralized.report.dva - raw_uncollateralized.report.dva) << '\n';
  std::cout << "AMC AADC abs diff CVA        : "
            << std::fabs(aadc_amc_uncollateralized.report.cva - raw_uncollateralized.report.cva) << '\n';
  std::cout << "AMC AADC abs diff DVA        : "
            << std::fabs(aadc_amc_uncollateralized.report.dva - raw_uncollateralized.report.dva) << '\n';
  std::cout << "AMC raw vs AADC abs diff CVA : "
            << std::fabs(aadc_amc_uncollateralized.report.cva - raw_amc_uncollateralized.report.cva) << '\n';
  std::cout << "AMC raw vs AADC abs diff DVA : "
            << std::fabs(aadc_amc_uncollateralized.report.dva - raw_amc_uncollateralized.report.dva) << '\n';
  std::cout << "AADC max cube abs diff       : "
            << max_cube_abs_diff(raw_uncollateralized.cube, aadc_uncollateralized.cube) << '\n';
  std::cout << "Raw runtime (s)              : " << raw_uncollateralized.seconds << '\n';
  std::cout << "AADC setup runtime (s)       : " << aadc_uncollateralized.prepare_seconds << '\n';
  std::cout << "AADC replay runtime (s)      : " << aadc_uncollateralized.replay_seconds << '\n';
  std::cout << "AADC total runtime (s)       : "
            << (aadc_uncollateralized.prepare_seconds + aadc_uncollateralized.replay_seconds) << '\n';
  std::cout << "Replay speedup vs raw        : "
            << (aadc_uncollateralized.replay_seconds > 0.0
                    ? raw_uncollateralized.seconds / aadc_uncollateralized.replay_seconds
                    : 0.0)
            << '\n';
  std::cout << "AMC raw runtime (s)          : " << raw_amc_uncollateralized.seconds << '\n';
  std::cout << "AMC AADC setup runtime (s)   : " << aadc_amc_uncollateralized.prepare_seconds << '\n';
  std::cout << "AMC AADC replay runtime (s)  : " << aadc_amc_uncollateralized.replay_seconds << '\n';
  std::cout << "AMC AADC total runtime (s)   : "
            << (aadc_amc_uncollateralized.prepare_seconds + aadc_amc_uncollateralized.replay_seconds) << '\n';
  std::cout << "AMC replay speedup vs raw    : "
            << (aadc_amc_uncollateralized.replay_seconds > 0.0
                    ? raw_amc_uncollateralized.seconds / aadc_amc_uncollateralized.replay_seconds
                    : 0.0)
            << '\n';
  std::cout << "Raw rate risk runtime (s)    : "
            << std::chrono::duration<double>(bucket_end - bucket_start).count() << '\n';
  std::cout << "AADC rate setup runtime (s)  : " << aadc_bucketed_delta.prepare_seconds << '\n';
  std::cout << "AADC rate replay runtime (s) : " << aadc_bucketed_delta.replay_seconds << '\n';
  std::cout << "AADC rate total runtime (s)  : "
            << (aadc_bucketed_delta.prepare_seconds + aadc_bucketed_delta.replay_seconds) << '\n';
  std::cout << "Rate replay speedup vs raw   : "
            << (aadc_bucketed_delta.replay_seconds > 0.0
                    ? std::chrono::duration<double>(bucket_end - bucket_start).count() /
                          aadc_bucketed_delta.replay_seconds
                    : 0.0)
            << '\n';
  std::cout << "Standalone sum CVA           : " << standalone_cva << '\n';
  std::cout << "Standalone sum DVA           : " << standalone_dva << '\n';
  std::cout << "Netting benefit (CVA)        : " << (standalone_cva - raw_uncollateralized.report.cva) << '\n';
  std::cout << "Netting benefit (DVA)        : " << (standalone_dva - raw_uncollateralized.report.dva) << '\n';
  std::cout << "Portfolio composition:\n";
  for (const NettingTrade& trade : portfolio) {
    std::cout << "  " << trade.id
              << " type=" << (trade.swap.type() == SwapType::Payer ? "payer" : "receiver")
              << " fixed=" << trade.swap.fixed_rate()
              << " maturity=" << trade.swap.fixed_schedule().dates().back().iso_string()
              << " nominal=" << trade.swap.nominal() << '\n';
  }

  std::cout << "Curve instruments and zero-rate nodes:\n";
  for (std::size_t i = 0; i < rate_instruments.size(); ++i) {
    std::cout << "  " << rate_instruments[i].id
              << " quote=" << rate_instruments[i].quote
              << " maturity=" << rate_instruments[i].maturity.iso_string()
              << " zero=" << curve->zero_rate(rate_instruments[i].maturity) << '\n';
  }

  std::cout << "Credit survival nodes:\n";
  const DefaultProbabilityTermStructure& counterparty_yts = *counterparty_curve;
  const DefaultProbabilityTermStructure& own_yts = *own_curve;
  for (int year = 1; year <= 10; ++year) {
    const Date date = Date(2025, 1, 2).add_months(12 * year);
    std::cout << "  " << date.iso_string()
              << " cp_surv=" << counterparty_yts.survival_probability(date)
              << " own_surv=" << own_yts.survival_probability(date) << '\n';
  }

  std::cout << "Bucketed rates delta (1bp quote bumps):\n";
  for (std::size_t i = 0; i < bucketed_delta.size(); ++i) {
    const BucketedRateInstrumentDelta& bucket = bucketed_delta[i];
    const double aadc_value = aadc_bucketed_delta.result.deltas[i].pv_change_1bp;
    std::cout << "  " << bucket.instrument_id
              << " maturity=" << bucket.bucket_date.iso_string()
              << " raw_dPV=" << bucket.pv_change_1bp
              << " aadc_dPV=" << aadc_value
              << " abs_diff=" << std::fabs(bucket.pv_change_1bp - aadc_value) << '\n';
  }

  std::cout << "Bucketed credit delta (1bp hazard bumps):\n";
  for (const BucketedCreditDelta& bucket : credit_delta) {
    std::cout << "  " << bucket.bucket_date.iso_string()
              << " dCVA=" << bucket.cva_change_1bp
              << " dDVA=" << bucket.dva_change_1bp << '\n';
  }

  const std::size_t preview_count = std::min<std::size_t>(raw_uncollateralized.report.profile.times.size(), 5);
  std::cout << "Exposure profile preview:\n";
  for (std::size_t i = 0; i < preview_count; ++i) {
    std::cout << "  t=" << raw_uncollateralized.report.profile.times[i]
              << " EE=" << raw_uncollateralized.report.profile.collateralized_ee[i]
              << " ENE=" << raw_uncollateralized.report.profile.collateralized_ene[i] << '\n';
  }
  return 0;
}
