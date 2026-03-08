#include "rates/risk.hpp"

#include "aadc/aadc.h"
#include "rates/pricing_engines.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace rates {
namespace {

std::shared_ptr<IborIndex> reindex_swap(
    const VanillaSwap& swap, const std::shared_ptr<const YieldTermStructure>& curve) {
  return std::make_shared<IborIndex>(
      swap.ibor_index()->name(),
      swap.ibor_index()->tenor(),
      swap.ibor_index()->day_count(),
      swap.ibor_index()->calendar_handle(),
      swap.ibor_index()->convention(),
      curve);
}

VanillaSwap clone_swap_on_curve(
    const VanillaSwap& swap, const std::shared_ptr<const YieldTermStructure>& curve) {
  return VanillaSwap(
      swap.type(),
      swap.nominal(),
      swap.fixed_schedule(),
      swap.floating_schedule(),
      swap.fixed_rate(),
      swap.fixed_day_count(),
      reindex_swap(swap, curve),
      swap.spread());
}

Date portfolio_final_date(const std::vector<NettingTrade>& trades) {
  if (trades.empty()) {
    throw std::runtime_error("portfolio_final_date requires at least one trade");
  }
  Date final_date = trades.front().swap.fixed_schedule().dates().back();
  for (const NettingTrade& trade : trades) {
    final_date = std::max(final_date, trade.swap.fixed_schedule().dates().back());
    final_date = std::max(final_date, trade.swap.floating_schedule().dates().back());
  }
  return final_date;
}

struct SortedInstrument {
  RateInstrumentQuote instrument;
  std::size_t original_index = 0;
};

std::vector<SortedInstrument> sorted_adjusted_instruments(
    const std::vector<RateInstrumentQuote>& instruments,
    const Calendar& calendar,
    BusinessDayConvention convention) {
  if (instruments.empty()) {
    throw std::runtime_error("Instrument sensitivity requires at least one quote");
  }

  std::vector<SortedInstrument> sorted;
  sorted.reserve(instruments.size());
  for (std::size_t i = 0; i < instruments.size(); ++i) {
    RateInstrumentQuote adjusted = instruments[i];
    adjusted.maturity = calendar.adjust(adjusted.maturity, convention);
    sorted.push_back(SortedInstrument{std::move(adjusted), i});
  }
  std::sort(
      sorted.begin(),
      sorted.end(),
      [](const SortedInstrument& lhs, const SortedInstrument& rhs) {
        return lhs.instrument.maturity < rhs.instrument.maturity;
      });
  for (std::size_t i = 1; i < sorted.size(); ++i) {
    if (sorted[i].instrument.maturity <= sorted[i - 1].instrument.maturity) {
      throw std::runtime_error("Curve instruments must have strictly increasing maturities");
    }
  }
  return sorted;
}

aad::Var constant_from(const aad::Var& anchor, double value) {
  return aad::constant(*anchor.tape, value);
}

aad::Var log_linear_discount_var(
    const aad::Var& anchor,
    double target_time,
    double left_time,
    const aad::Var& left_discount,
    double right_time,
    const aad::Var& right_discount) {
  if (std::fabs(target_time - left_time) <= 1e-12) {
    return left_discount;
  }
  if (std::fabs(target_time - right_time) <= 1e-12) {
    return right_discount;
  }
  const double weight = (target_time - left_time) / (right_time - left_time);
  return aad::exp(
      constant_from(anchor, 1.0 - weight) * aad::log(left_discount) +
      constant_from(anchor, weight) * aad::log(right_discount));
}

aad::Var discount_var_for_date(
    const aad::Var& anchor,
    const Date& date,
    const std::vector<Date>& dates,
    const std::vector<aad::Var>& discounts,
    Date reference_date,
    DayCountConvention day_count) {
  if (date <= reference_date) {
    return constant_from(anchor, 1.0);
  }
  if (dates.empty()) {
    throw std::runtime_error("Discount lookup requires bootstrapped curve nodes");
  }

  for (std::size_t i = 0; i < dates.size(); ++i) {
    if (dates[i] == date) {
      return discounts[i];
    }
  }

  const double time = year_fraction(reference_date, date, day_count);
  if (date < dates.front()) {
    const double right_time = year_fraction(reference_date, dates.front(), day_count);
    return log_linear_discount_var(
        anchor,
        time,
        0.0,
        constant_from(anchor, 1.0),
        right_time,
        discounts.front());
  }

  const auto upper = std::lower_bound(dates.begin(), dates.end(), date);
  if (upper == dates.end()) {
    const std::size_t last = dates.size() - 1;
    const std::size_t prev = last == 0 ? 0 : last - 1;
    const double left_time = prev == last ? 0.0 : year_fraction(reference_date, dates[prev], day_count);
    const aad::Var left_discount =
        prev == last ? constant_from(anchor, 1.0) : discounts[prev];
    const double right_time = year_fraction(reference_date, dates[last], day_count);
    return log_linear_discount_var(
        anchor,
        time,
        left_time,
        left_discount,
        right_time,
        discounts[last]);
  }

  const std::size_t upper_index = static_cast<std::size_t>(upper - dates.begin());
  const std::size_t lower_index = upper_index - 1;
  const double left_time = year_fraction(reference_date, dates[lower_index], day_count);
  const double right_time = year_fraction(reference_date, dates[upper_index], day_count);
  return log_linear_discount_var(
      anchor,
      time,
      left_time,
      discounts[lower_index],
      right_time,
      discounts[upper_index]);
}

aad::Var bootstrap_deposit_discount_var(
    const aad::Var& quote, Date reference_date, const Date& maturity, DayCountConvention day_count) {
  const double accrual = year_fraction(reference_date, maturity, day_count);
  if (accrual <= 0.0) {
    throw std::runtime_error("Deposit instrument requires positive accrual");
  }
  return constant_from(quote, 1.0) / (constant_from(quote, 1.0) + quote * constant_from(quote, accrual));
}

aad::Var bootstrap_swap_discount_var(
    const aad::Var& quote,
    Date reference_date,
    const Date& maturity,
    DayCountConvention day_count,
    const Calendar& calendar,
    BusinessDayConvention convention,
    const std::vector<Date>& dates,
    const std::vector<aad::Var>& discounts) {
  const Schedule schedule(
      reference_date,
      maturity,
      Period{1, TimeUnit::Years},
      calendar,
      convention,
      convention);
  if (schedule.size() < 2) {
    throw std::runtime_error("Swap instrument requires at least one payment date");
  }

  aad::Var fixed_leg_pv_known = constant_from(quote, 0.0);
  for (std::size_t i = 1; i + 1 < schedule.size(); ++i) {
    const double accrual = year_fraction(schedule[i - 1], schedule[i], day_count);
    fixed_leg_pv_known =
        fixed_leg_pv_known +
        quote * constant_from(quote, accrual) *
            discount_var_for_date(quote, schedule[i], dates, discounts, reference_date, day_count);
  }

  const double last_accrual =
      year_fraction(schedule[schedule.size() - 2], schedule[schedule.size() - 1], day_count);
  return (constant_from(quote, 1.0) - fixed_leg_pv_known) /
         (constant_from(quote, 1.0) + quote * constant_from(quote, last_accrual));
}

aad::Var portfolio_npv_var(
    const aad::Var& anchor,
    const std::vector<NettingTrade>& trades,
    const std::vector<Date>& curve_dates,
    const std::vector<aad::Var>& curve_discounts,
    Date reference_date,
    DayCountConvention day_count) {
  aad::Var portfolio = constant_from(anchor, 0.0);
  for (const NettingTrade& trade : trades) {
    aad::Var fixed_leg = constant_from(anchor, 0.0);
    for (const FixedCoupon& coupon : trade.swap.fixed_leg()) {
      fixed_leg = fixed_leg +
                  constant_from(anchor, coupon.amount()) *
                      discount_var_for_date(
                          anchor,
                          coupon.payment_date,
                          curve_dates,
                          curve_discounts,
                          reference_date,
                          day_count);
    }

    aad::Var floating_leg = constant_from(anchor, 0.0);
    for (const FloatingCoupon& coupon : trade.swap.floating_leg()) {
      const aad::Var start_discount = discount_var_for_date(
          anchor, coupon.accrual_start, curve_dates, curve_discounts, reference_date, day_count);
      const aad::Var end_discount = discount_var_for_date(
          anchor, coupon.accrual_end, curve_dates, curve_discounts, reference_date, day_count);
      floating_leg =
          floating_leg +
          constant_from(anchor, coupon.nominal) *
              (start_discount - end_discount +
               constant_from(anchor, coupon.spread * coupon.accrual_factor) * end_discount);
    }

    portfolio =
        portfolio +
        (trade.swap.type() == SwapType::Payer ? floating_leg - fixed_leg : fixed_leg - floating_leg);
  }
  return portfolio;
}

std::vector<Date> annual_credit_bucket_dates(const NettingSet& netting_set) {
  const Date reference_date = netting_set.counterparty().default_curve()->reference_date();
  const Date final_date = portfolio_final_date(netting_set.trades());
  std::vector<Date> dates;
  for (int year = 1;; ++year) {
    const Date bucket_date = reference_date.add_months(12 * year);
    if (bucket_date > final_date) {
      break;
    }
    dates.push_back(bucket_date);
  }
  return dates;
}

std::vector<double> sampled_survivals(
    const DefaultProbabilityTermStructure& curve, const std::vector<Date>& bucket_dates) {
  std::vector<double> survivals;
  survivals.reserve(bucket_dates.size());
  for (const Date& bucket_date : bucket_dates) {
    survivals.push_back(curve.survival_probability(bucket_date));
  }
  return survivals;
}

std::shared_ptr<const LogLinearSurvivalCurve> bumped_bucket_curve(
    const DefaultProbabilityTermStructure& base_curve,
    const std::vector<Date>& bucket_dates,
    std::size_t bucket_index,
    double bump_size) {
  std::vector<double> survivals = sampled_survivals(base_curve, bucket_dates);
  const double bucket_end = base_curve.time_from_reference(bucket_dates[bucket_index]);
  const double bucket_start =
      bucket_index == 0 ? 0.0 : base_curve.time_from_reference(bucket_dates[bucket_index - 1]);
  const double interval = bucket_end - bucket_start;
  const double survival_scale = std::exp(-bump_size * interval);
  for (std::size_t i = bucket_index; i < survivals.size(); ++i) {
    survivals[i] *= survival_scale;
  }
  return std::make_shared<LogLinearSurvivalCurve>(
      base_curve.reference_date(), bucket_dates, std::move(survivals), base_curve.day_count());
}

}  // namespace

std::vector<Date> standard_rate_bucket_dates(const Date& reference_date, int horizon_years) {
  std::vector<Date> dates;
  if (horizon_years <= 0) {
    return dates;
  }

  dates.reserve(12 + static_cast<std::size_t>(horizon_years > 1 ? horizon_years - 1 : 0));
  for (int month = 1; month <= 12; ++month) {
    dates.push_back(reference_date.add_months(month));
  }
  for (int year = 2; year <= horizon_years; ++year) {
    dates.push_back(reference_date.add_months(12 * year));
  }
  return dates;
}

std::vector<Date> portfolio_rate_bucket_dates(const Date& portfolio_start_date, const Date& final_date) {
  if (final_date < portfolio_start_date) {
    return {};
  }

  std::vector<Date> dates;
  dates.push_back(portfolio_start_date);
  for (int month = 1; month <= 12; ++month) {
    const Date bucket_date = portfolio_start_date.add_months(month);
    if (bucket_date > final_date) {
      return dates;
    }
    dates.push_back(bucket_date);
  }

  for (int year = 2;; ++year) {
    const Date bucket_date = portfolio_start_date.add_months(12 * year);
    if (bucket_date > final_date) {
      break;
    }
    dates.push_back(bucket_date);
  }
  return dates;
}

double portfolio_npv(
    const std::vector<NettingTrade>& trades,
    const std::shared_ptr<const YieldTermStructure>& curve) {
  double npv = 0.0;
  const auto engine = std::make_shared<DiscountingSwapEngine>(curve);
  for (const NettingTrade& trade : trades) {
    VanillaSwap swap = clone_swap_on_curve(trade.swap, curve);
    swap.set_pricing_engine(engine);
    npv += swap.NPV();
  }
  return npv;
}

std::vector<BucketedRateDelta> bucketed_portfolio_delta_1bp(
    const std::vector<NettingTrade>& trades,
    const std::shared_ptr<const LogLinearDiscountCurve>& curve,
    double bump_size) {
  const double base_npv = portfolio_npv(trades, curve);
  std::vector<BucketedRateDelta> deltas;
  deltas.reserve(curve->dates().size());

  for (std::size_t i = 0; i < curve->dates().size(); ++i) {
    std::vector<double> bumped_discounts = curve->discounts();
    bumped_discounts[i] *= std::exp(-bump_size * curve->times()[i]);

    const auto bumped_curve = std::make_shared<LogLinearDiscountCurve>(
        curve->reference_date(),
        curve->dates(),
        std::move(bumped_discounts),
        curve->day_count());

    const double bumped_npv = portfolio_npv(trades, bumped_curve);
    deltas.push_back(BucketedRateDelta{
        curve->dates()[i],
        bumped_npv - base_npv,
    });
  }

  return deltas;
}

std::vector<BucketedRateInstrumentDelta> bucketed_portfolio_instrument_delta_1bp(
    const std::vector<NettingTrade>& trades,
    Date reference_date,
    const std::vector<RateInstrumentQuote>& instruments,
    DayCountConvention day_count,
    const Calendar& calendar,
    BusinessDayConvention convention,
    double bump_size) {
  const auto base_curve = bootstrap_log_linear_discount_curve(
      reference_date, instruments, day_count, calendar, convention);
  const double base_npv = portfolio_npv(trades, base_curve);

  std::vector<BucketedRateInstrumentDelta> deltas;
  deltas.reserve(instruments.size());
  for (std::size_t i = 0; i < instruments.size(); ++i) {
    std::vector<RateInstrumentQuote> bumped_instruments = instruments;
    bumped_instruments[i].quote += bump_size;
    const auto bumped_curve = bootstrap_log_linear_discount_curve(
        reference_date, bumped_instruments, day_count, calendar, convention);
    const double bumped_npv = portfolio_npv(trades, bumped_curve);
    deltas.push_back(BucketedRateInstrumentDelta{
        instruments[i].id,
        instruments[i].maturity,
        instruments[i].type,
        bumped_npv - base_npv,
    });
  }
  return deltas;
}

PreparedBucketedRateInstrumentSensitivityProgram prepare_bucketed_portfolio_instrument_sensitivity_aadc(
    const std::vector<NettingTrade>& trades,
    Date reference_date,
    const std::vector<RateInstrumentQuote>& instruments,
    DayCountConvention day_count,
    const Calendar& calendar,
    BusinessDayConvention convention) {
  const std::vector<SortedInstrument> sorted =
      sorted_adjusted_instruments(instruments, calendar, convention);

  aadc::AADCFunctions<double> kernel;
  kernel.startRecording();

  std::vector<aadc::AADCArgument> quote_args(sorted.size());
  std::vector<aad::Var> quote_vars;
  quote_vars.reserve(sorted.size());
  for (std::size_t i = 0; i < sorted.size(); ++i) {
    quote_vars.push_back(
        kernel.input(sorted[i].instrument.quote, sorted[i].instrument.id, &quote_args[i]));
  }

  std::vector<Date> curve_dates;
  std::vector<aad::Var> curve_discounts;
  curve_dates.reserve(sorted.size());
  curve_discounts.reserve(sorted.size());
  for (std::size_t i = 0; i < sorted.size(); ++i) {
    const SortedInstrument& item = sorted[i];
    aad::Var discount = item.instrument.type == RateInstrumentType::Deposit
                            ? bootstrap_deposit_discount_var(
                                  quote_vars[i],
                                  reference_date,
                                  item.instrument.maturity,
                                  day_count)
                            : bootstrap_swap_discount_var(
                                  quote_vars[i],
                                  reference_date,
                                  item.instrument.maturity,
                                  day_count,
                                  calendar,
                                  convention,
                                  curve_dates,
                                  curve_discounts);
    curve_dates.push_back(item.instrument.maturity);
    curve_discounts.push_back(discount);
  }

  const aad::Var npv = portfolio_npv_var(
      quote_vars.front(), trades, curve_dates, curve_discounts, reference_date, day_count);
  kernel.registerOutput(npv.mark_as_output("portfolio_npv"));
  kernel.stopRecording();

  PreparedBucketedRateInstrumentSensitivityProgram prepared;
  prepared.program = fastad::DeterministicProgram(kernel.program());
  prepared.sorted_instruments.reserve(sorted.size());
  prepared.sorted_to_original.reserve(sorted.size());
  for (const SortedInstrument& item : sorted) {
    prepared.sorted_instruments.push_back(item.instrument);
    prepared.sorted_to_original.push_back(item.original_index);
  }
  return prepared;
}

BucketedRateInstrumentSensitivityResult bucketed_portfolio_instrument_sensitivity_aadc_1bp(
    const PreparedBucketedRateInstrumentSensitivityProgram& prepared,
    const std::vector<RateInstrumentQuote>& instruments,
    double bump_size) {
  if (prepared.sorted_instruments.size() != instruments.size()) {
    throw std::runtime_error("Prepared sensitivity program size does not match input instruments");
  }

  fastad::DeterministicWorkspace workspace(prepared.program);
  workspace.set_batch_size(1);

  for (std::size_t sorted_index = 0; sorted_index < prepared.sorted_instruments.size(); ++sorted_index) {
    const std::size_t original_index = prepared.sorted_to_original.at(sorted_index);
    workspace.set_input(sorted_index, instruments.at(original_index).quote);
  }

  workspace.forward();
  workspace.clear_output_seeds();
  workspace.set_output_seed(0, 1.0);
  workspace.reverse();

  BucketedRateInstrumentSensitivityResult result;
  result.base_npv = workspace.output_values(0)[0];
  result.deltas.resize(instruments.size());
  for (std::size_t sorted_index = 0; sorted_index < prepared.sorted_instruments.size(); ++sorted_index) {
    const std::size_t original_index = prepared.sorted_to_original.at(sorted_index);
    result.deltas[original_index] = BucketedRateInstrumentDelta{
        instruments[original_index].id,
        instruments[original_index].maturity,
        instruments[original_index].type,
        workspace.input_adjoints(sorted_index)[0] * bump_size,
    };
  }
  return result;
}

BucketedRateInstrumentSensitivityResult bucketed_portfolio_instrument_sensitivity_aadc_1bp(
    const std::vector<NettingTrade>& trades,
    Date reference_date,
    const std::vector<RateInstrumentQuote>& instruments,
    DayCountConvention day_count,
    const Calendar& calendar,
    BusinessDayConvention convention,
    double bump_size) {
  const PreparedBucketedRateInstrumentSensitivityProgram prepared =
      prepare_bucketed_portfolio_instrument_sensitivity_aadc(
          trades, reference_date, instruments, day_count, calendar, convention);
  return bucketed_portfolio_instrument_sensitivity_aadc_1bp(prepared, instruments, bump_size);
}

std::vector<BucketedCreditDelta> bucketed_credit_delta_1bp(
    const NettingSet& netting_set,
    const ExposureCube& cube,
    const std::shared_ptr<const YieldTermStructure>& discount_curve,
    double bump_size) {
  const BilateralXvaCalculator calculator(discount_curve);
  const XvaReport base_report = calculator.calculate(netting_set, cube);
  const std::vector<Date> bucket_dates = annual_credit_bucket_dates(netting_set);

  std::vector<BucketedCreditDelta> deltas;
  deltas.reserve(bucket_dates.size());
  for (std::size_t i = 0; i < bucket_dates.size(); ++i) {
    const auto bumped_counterparty_curve =
        bumped_bucket_curve(*netting_set.counterparty().default_curve(), bucket_dates, i, bump_size);
    const auto bumped_own_curve =
        bumped_bucket_curve(*netting_set.own_party().default_curve(), bucket_dates, i, bump_size);

    const NettingSet bumped_counterparty_set(
        netting_set.id(),
        netting_set.trades(),
        Counterparty(
            netting_set.counterparty().name(),
            netting_set.counterparty().recovery_rate(),
            bumped_counterparty_curve),
        netting_set.own_party(),
        netting_set.csa_terms());
    const NettingSet bumped_own_set(
        netting_set.id(),
        netting_set.trades(),
        netting_set.counterparty(),
        Counterparty(
            netting_set.own_party().name(),
            netting_set.own_party().recovery_rate(),
            bumped_own_curve),
        netting_set.csa_terms());

    const XvaReport counterparty_report = calculator.calculate(bumped_counterparty_set, cube);
    const XvaReport own_report = calculator.calculate(bumped_own_set, cube);
    deltas.push_back(BucketedCreditDelta{
        bucket_dates[i],
        counterparty_report.cva - base_report.cva,
        own_report.dva - base_report.dva,
    });
  }

  return deltas;
}

}  // namespace rates
