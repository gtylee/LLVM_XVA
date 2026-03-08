#include "rates/pricing_engines.hpp"
#include "rates/portfolio_examples.hpp"
#include "rates/risk.hpp"
#include "rates/xva_calculator.hpp"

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

rates::XvaReport simulate_report(
    const rates::NettingSet& netting_set,
    const rates::ExposureSimulator& simulator,
    const std::shared_ptr<const rates::HullWhite>& model,
    const rates::ExposureSimulationConfig& config,
    rates::ExposureCube* out_cube = nullptr) {
  using namespace rates;
  const ExposureCube cube = simulator.simulate(netting_set, config);
  if (out_cube != nullptr) {
    *out_cube = cube;
  }
  const BilateralXvaCalculator calculator(model->term_structure());
  return calculator.calculate(netting_set, cube);
}

rates::XvaReport simulate_report(
    const rates::NettingSet& netting_set,
    const std::shared_ptr<const rates::HullWhite>& model,
    const rates::ExposureSimulationConfig& config) {
  const rates::HullWhiteExposureSimulator simulator(model);
  return simulate_report(netting_set, simulator, model, config);
}

double portfolio_xva_sum(
    const std::vector<rates::NettingTrade>& trades,
    const rates::Counterparty& counterparty,
    const rates::Counterparty& own_party,
    const std::shared_ptr<const rates::HullWhite>& model,
    const rates::ExposureSimulationConfig& config,
    std::optional<rates::CsaTerms> csa_terms,
    bool use_cva) {
  using namespace rates;
  double total = 0.0;
  for (const NettingTrade& trade : trades) {
    const NettingSet standalone_set(trade.id, {trade}, counterparty, own_party, csa_terms);
    const XvaReport report = simulate_report(standalone_set, model, config);
    total += use_cva ? report.cva : report.dva;
  }
  return total;
}

double unilateral_swaption_strip_cva(
    const std::shared_ptr<const rates::HullWhite>& model,
    const rates::VanillaSwap& swap,
    const rates::Counterparty& counterparty) {
  using namespace rates;
  const auto analytic_engine = std::make_shared<JamshidianSwaptionEngine>(model);
  const std::vector<Date>& exercise_dates = swap.fixed_schedule().dates();
  const Date& maturity = exercise_dates.back();

  double cva = 0.0;
  double previous_time = 0.0;
  for (std::size_t i = 1; i + 1 < exercise_dates.size(); ++i) {
    const Date& exercise_date = exercise_dates[i];
    const double exercise_time = model->term_structure()->time_from_reference(exercise_date);
    VanillaSwap residual_swap = make_swap_from_dates(
        swap.type(), swap.nominal(), swap.fixed_rate(), exercise_date, maturity, swap.ibor_index());
    Swaption residual_swaption(std::move(residual_swap), EuropeanExercise{exercise_date});
    residual_swaption.set_pricing_engine(analytic_engine);

    const double marginal_default =
        counterparty.default_curve()->default_probability(previous_time, exercise_time);
    cva += (1.0 - counterparty.recovery_rate()) * residual_swaption.NPV() * marginal_default;
    previous_time = exercise_time;
  }
  return cva;
}

void test_bilateral_xva_behaviour(TestContext& ctx) {
  using namespace rates;
  const auto curve = make_curve();
  const auto index = make_index(curve);
  const double fair_rate = fair_swap_rate(curve, index);
  const auto model = std::make_shared<HullWhite>(curve, 0.05, 0.01);
  const ExposureSimulationConfig config{3000, 12345ULL, true, {}};

  const auto zero_curve =
      std::make_shared<FlatHazardRateCurve>(Date(2025, 1, 2), DayCountConvention::Actual365Fixed, 0.0);
  const auto base_cpty_curve =
      std::make_shared<FlatHazardRateCurve>(Date(2025, 1, 2), DayCountConvention::Actual365Fixed, 0.02);
  const auto high_cpty_curve =
      std::make_shared<FlatHazardRateCurve>(Date(2025, 1, 2), DayCountConvention::Actual365Fixed, 0.04);
  const auto base_own_curve =
      std::make_shared<FlatHazardRateCurve>(Date(2025, 1, 2), DayCountConvention::Actual365Fixed, 0.015);
  const auto high_own_curve =
      std::make_shared<FlatHazardRateCurve>(Date(2025, 1, 2), DayCountConvention::Actual365Fixed, 0.04);

  const NettingTrade atm_payer{"atm_payer", make_swap(SwapType::Payer, fair_rate, index)};

  const NettingSet zero_hazard_set(
      "zero",
      {atm_payer},
      Counterparty("cp", 0.4, zero_curve),
      Counterparty("own", 0.4, zero_curve));
  const XvaReport zero_report = simulate_report(zero_hazard_set, model, config);
  expect_close(ctx, "zero hazard cva", zero_report.cva, 0.0, 1e-12);
  expect_close(ctx, "zero hazard dva", zero_report.dva, 0.0, 1e-12);

  const NettingSet base_set(
      "base",
      {atm_payer},
      Counterparty("cp", 0.4, base_cpty_curve),
      Counterparty("own", 0.4, base_own_curve));
  const XvaReport base_report = simulate_report(base_set, model, config);
  expect_true(ctx, "base bilateral xva positive", base_report.cva > 0.0 && base_report.dva > 0.0);

  const NettingSet high_cpty_set(
      "high_cpty",
      {atm_payer},
      Counterparty("cp", 0.4, high_cpty_curve),
      Counterparty("own", 0.4, base_own_curve));
  const NettingSet high_own_set(
      "high_own",
      {atm_payer},
      Counterparty("cp", 0.4, base_cpty_curve),
      Counterparty("own", 0.4, high_own_curve));

  const XvaReport high_cpty_report = simulate_report(high_cpty_set, model, config);
  const XvaReport high_own_report = simulate_report(high_own_set, model, config);
  expect_true(ctx, "higher counterparty hazard raises cva", high_cpty_report.cva > base_report.cva);
  expect_true(ctx, "higher own hazard raises dva", high_own_report.dva > base_report.dva);

  const CsaTerms full_csa{true, 0.0, 0.0, 0.0, 0.0, 1, 0};
  const NettingSet collateralized_set(
      "collateralized",
      {atm_payer},
      Counterparty("cp", 0.4, base_cpty_curve),
      Counterparty("own", 0.4, base_own_curve),
      full_csa);
  const XvaReport collateralized_report = simulate_report(collateralized_set, model, config);
  expect_true(ctx, "csa reduces cva", collateralized_report.cva < base_report.cva);
  expect_true(ctx, "csa reduces dva", collateralized_report.dva < base_report.dva);

  const CsaTerms lagged_csa{true, 0.0, 0.0, 0.0, 0.0, 1, 1};
  const NettingSet lagged_collateralized_set(
      "lagged_collateralized",
      {atm_payer},
      Counterparty("cp", 0.4, base_cpty_curve),
      Counterparty("own", 0.4, base_own_curve),
      lagged_csa);
  const XvaReport lagged_collateralized_report = simulate_report(lagged_collateralized_set, model, config);
  expect_true(ctx, "lagged csa leaves positive cva", lagged_collateralized_report.cva > 0.0);
  expect_true(ctx, "lagged csa still reduces cva", lagged_collateralized_report.cva < base_report.cva);
  expect_true(ctx, "lagged csa leaves positive dva", lagged_collateralized_report.dva > 0.0);
  expect_true(ctx, "lagged csa still reduces dva", lagged_collateralized_report.dva < base_report.dva);

  const NettingTrade atm_receiver{"atm_receiver", make_swap(SwapType::Receiver, fair_rate, index)};
  const NettingSet standalone_receiver_set(
      "standalone_receiver",
      {atm_receiver},
      Counterparty("cp", 0.4, base_cpty_curve),
      Counterparty("own", 0.4, base_own_curve));
  const NettingSet netted_set(
      "netted",
      {atm_payer, atm_receiver},
      Counterparty("cp", 0.4, base_cpty_curve),
      Counterparty("own", 0.4, base_own_curve));

  const XvaReport standalone_payer_report = simulate_report(base_set, model, config);
  const XvaReport standalone_receiver_report = simulate_report(standalone_receiver_set, model, config);
  const XvaReport netted_report = simulate_report(netted_set, model, config);

  expect_true(
      ctx,
      "netting reduces cva",
      netted_report.cva <= standalone_payer_report.cva + standalone_receiver_report.cva + 1e-12);
  expect_true(
      ctx,
      "netting reduces dva",
      netted_report.dva <= standalone_payer_report.dva + standalone_receiver_report.dva + 1e-12);
}

void test_uncollateralized_cva_swaption_strip_vs_mc(TestContext& ctx) {
  using namespace rates;
  const auto curve = make_curve();
  const auto index = make_index(curve);
  const double fair_rate = fair_swap_rate(curve, index);
  const auto model = std::make_shared<HullWhite>(curve, 0.05, 0.01);
  const ExposureSimulationConfig config{12000, 12345ULL, true, {}};

  const auto zero_curve =
      std::make_shared<FlatHazardRateCurve>(Date(2025, 1, 2), DayCountConvention::Actual365Fixed, 0.0);
  const auto cpty_curve =
      std::make_shared<FlatHazardRateCurve>(Date(2025, 1, 2), DayCountConvention::Actual365Fixed, 0.02);

  const VanillaSwap payer_swap = make_swap(SwapType::Payer, fair_rate, index);
  const Counterparty counterparty("cp", 0.4, cpty_curve);
  const NettingSet unilateral_set(
      "unilateral",
      {NettingTrade{"payer_trade", payer_swap}},
      counterparty,
      Counterparty("own", 0.4, zero_curve));

  const XvaReport mc_report = simulate_report(unilateral_set, model, config);
  const double strip_cva = unilateral_swaption_strip_cva(model, payer_swap, counterparty);

  expect_true(ctx, "single swap unilateral cva positive", mc_report.cva > 0.0);
  expect_close(ctx, "single swap swaption-strip cva close to mc", strip_cva, mc_report.cva, 120.0);
}

void test_mixed_portfolio_example(TestContext& ctx) {
  using namespace rates;
  const auto curve = make_curve();
  const auto index = make_index(curve);
  const double fair_rate = fair_swap_rate(curve, index);
  const auto model = std::make_shared<HullWhite>(curve, 0.05, 0.01);
  const ExposureSimulationConfig config{4000, 12345ULL, true, {}};

  const auto cpty_curve =
      std::make_shared<FlatHazardRateCurve>(Date(2025, 1, 2), DayCountConvention::Actual365Fixed, 0.02);
  const auto own_curve =
      std::make_shared<FlatHazardRateCurve>(Date(2025, 1, 2), DayCountConvention::Actual365Fixed, 0.015);
  const Counterparty counterparty("cp", 0.4, cpty_curve);
  const Counterparty own_party("own", 0.4, own_curve);
  const std::vector<NettingTrade> portfolio = make_mixed_swap_portfolio(index, fair_rate);

  const NettingSet uncollateralized_set("portfolio_uncollat", portfolio, counterparty, own_party);
  const CsaTerms lagged_csa{true, 0.0, 0.0, 0.0, 0.0, 1, 1};
  const NettingSet collateralized_set("portfolio_collat", portfolio, counterparty, own_party, lagged_csa);

  const XvaReport uncollateralized_report = simulate_report(uncollateralized_set, model, config);
  const XvaReport collateralized_report = simulate_report(collateralized_set, model, config);
  const double standalone_cva =
      portfolio_xva_sum(portfolio, counterparty, own_party, model, config, std::nullopt, true);
  const double standalone_dva =
      portfolio_xva_sum(portfolio, counterparty, own_party, model, config, std::nullopt, false);

  expect_true(ctx, "mixed portfolio has ten swaps", portfolio.size() == 10);
  expect_true(ctx, "mixed portfolio uncollateralized cva positive", uncollateralized_report.cva > 0.0);
  expect_true(ctx, "mixed portfolio uncollateralized dva positive", uncollateralized_report.dva > 0.0);
  expect_true(ctx, "mixed portfolio netting reduces cva", uncollateralized_report.cva < standalone_cva);
  expect_true(ctx, "mixed portfolio netting reduces dva", uncollateralized_report.dva < standalone_dva);
  expect_true(ctx, "mixed portfolio lagged csa reduces cva", collateralized_report.cva < uncollateralized_report.cva);
  expect_true(ctx, "mixed portfolio lagged csa leaves residual cva", collateralized_report.cva > 0.0);
}

void test_credit_bucket_deltas(TestContext& ctx) {
  using namespace rates;
  const auto curve = make_curve();
  const auto index = make_index(curve);
  const double fair_rate = fair_swap_rate(curve, index);
  const auto model = std::make_shared<HullWhite>(curve, 0.05, 0.01);
  const ExposureSimulationConfig config{3000, 12345ULL, true, {}};

  const auto cpty_curve =
      std::make_shared<FlatHazardRateCurve>(Date(2025, 1, 2), DayCountConvention::Actual365Fixed, 0.02);
  const auto own_curve =
      std::make_shared<FlatHazardRateCurve>(Date(2025, 1, 2), DayCountConvention::Actual365Fixed, 0.015);
  const NettingSet base_set(
      "credit_buckets",
      {NettingTrade{"atm_payer", make_swap(SwapType::Payer, fair_rate, index)}},
      Counterparty("cp", 0.4, cpty_curve),
      Counterparty("own", 0.4, own_curve));

  const HullWhiteExposureSimulator simulator(model);
  const ExposureCube cube = simulator.simulate(base_set, config);
  const BilateralXvaCalculator calculator(curve);
  const XvaReport base_report = calculator.calculate(base_set, cube);
  const std::vector<BucketedCreditDelta> bucketed = bucketed_credit_delta_1bp(base_set, cube, curve);

  double bucketed_cva = 0.0;
  double bucketed_dva = 0.0;
  for (const BucketedCreditDelta& bucket : bucketed) {
    bucketed_cva += bucket.cva_change_1bp;
    bucketed_dva += bucket.dva_change_1bp;
  }

  const NettingSet bumped_cpty_set(
      "bumped_cpty",
      base_set.trades(),
      Counterparty(
          "cp",
          0.4,
          std::make_shared<FlatHazardRateCurve>(Date(2025, 1, 2), DayCountConvention::Actual365Fixed, 0.0201)),
      base_set.own_party());
  const NettingSet bumped_own_set(
      "bumped_own",
      base_set.trades(),
      base_set.counterparty(),
      Counterparty(
          "own",
          0.4,
          std::make_shared<FlatHazardRateCurve>(Date(2025, 1, 2), DayCountConvention::Actual365Fixed, 0.0151)));

  const XvaReport bumped_cpty_report = calculator.calculate(bumped_cpty_set, cube);
  const XvaReport bumped_own_report = calculator.calculate(bumped_own_set, cube);

  expect_close(ctx, "credit bucket count", static_cast<double>(bucketed.size()), 6.0, 1e-12);
  expect_true(ctx, "credit bucket cva positive", bucketed_cva > 0.0);
  expect_true(ctx, "credit bucket dva positive", bucketed_dva > 0.0);
  expect_close(
      ctx,
      "credit bucket cva approximates parallel hazard bump",
      bucketed_cva,
      bumped_cpty_report.cva - base_report.cva,
      5.0);
  expect_close(
      ctx,
      "credit bucket dva approximates parallel hazard bump",
      bucketed_dva,
      bumped_own_report.dva - base_report.dva,
      5.0);
}

void test_aadc_report_parity(TestContext& ctx) {
  using namespace rates;
  const auto curve = make_curve();
  const auto index = make_index(curve);
  const double fair_rate = fair_swap_rate(curve, index);
  const auto model = std::make_shared<HullWhite>(curve, 0.05, 0.01);
  const ExposureSimulationConfig config{256, 12345ULL, true, {}};

  const auto cpty_curve =
      std::make_shared<FlatHazardRateCurve>(Date(2025, 1, 2), DayCountConvention::Actual365Fixed, 0.02);
  const auto own_curve =
      std::make_shared<FlatHazardRateCurve>(Date(2025, 1, 2), DayCountConvention::Actual365Fixed, 0.015);
  const Counterparty counterparty("cp", 0.4, cpty_curve);
  const Counterparty own_party("own", 0.4, own_curve);
  const std::vector<NettingTrade> portfolio = make_mixed_swap_portfolio(index, fair_rate);
  const NettingSet set(
      "aadc_parity",
      portfolio,
      counterparty,
      own_party,
      CsaTerms{true, 0.0, 0.0, 0.0, 0.0, 1, 1});

  const HullWhiteExposureSimulator raw_simulator(model);
  const HullWhiteAadcExposureSimulator aadc_simulator(model);
  ExposureCube raw_cube;
  ExposureCube aadc_cube;
  const XvaReport raw_report = simulate_report(set, raw_simulator, model, config, &raw_cube);
  const XvaReport aadc_report = simulate_report(set, aadc_simulator, model, config, &aadc_cube);
  const std::vector<BucketedCreditDelta> raw_credit = bucketed_credit_delta_1bp(set, raw_cube, curve);
  const std::vector<BucketedCreditDelta> aadc_credit = bucketed_credit_delta_1bp(set, aadc_cube, curve);

  expect_close(ctx, "aadc cva parity", aadc_report.cva, raw_report.cva, 1e-8);
  expect_close(ctx, "aadc dva parity", aadc_report.dva, raw_report.dva, 1e-8);
  for (std::size_t i = 0; i < raw_report.profile.collateralized_ee.size(); ++i) {
    expect_close(
        ctx,
        "aadc collateralized ee parity",
        aadc_report.profile.collateralized_ee[i],
        raw_report.profile.collateralized_ee[i],
        1e-8);
    expect_close(
        ctx,
        "aadc collateralized ene parity",
        aadc_report.profile.collateralized_ene[i],
        raw_report.profile.collateralized_ene[i],
        1e-8);
  }
  expect_true(ctx, "aadc credit bucket count parity", raw_credit.size() == aadc_credit.size());
  for (std::size_t i = 0; i < raw_credit.size() && i < aadc_credit.size(); ++i) {
    expect_close(ctx, "aadc credit bucket cva parity", aadc_credit[i].cva_change_1bp, raw_credit[i].cva_change_1bp, 1e-8);
    expect_close(ctx, "aadc credit bucket dva parity", aadc_credit[i].dva_change_1bp, raw_credit[i].dva_change_1bp, 1e-8);
  }
}

}  // namespace

int main() {
  TestContext ctx;
  std::cout << "Running XVA bilateral tests\n";
  test_bilateral_xva_behaviour(ctx);
  test_uncollateralized_cva_swaption_strip_vs_mc(ctx);
  test_mixed_portfolio_example(ctx);
  test_credit_bucket_deltas(ctx);
  test_aadc_report_parity(ctx);
  if (ctx.failures == 0) {
    std::cout << "All XVA bilateral tests passed.\n";
    return 0;
  }
  std::cout << "XVA bilateral tests failed: " << ctx.failures << " failure(s).\n";
  return 1;
}
