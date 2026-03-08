#pragma once

#include "deterministic_runtime.hpp"
#include "rates/curve_bootstrap.hpp"
#include "rates/portfolio_examples.hpp"
#include "rates/xva_calculator.hpp"
#include "rates/yield_term_structure.hpp"

#include <memory>
#include <vector>

namespace rates {

struct BucketedRateDelta {
  Date bucket_date;
  double pv_change_1bp = 0.0;
};

struct BucketedRateInstrumentDelta {
  std::string instrument_id;
  Date bucket_date;
  RateInstrumentType instrument_type = RateInstrumentType::Deposit;
  double pv_change_1bp = 0.0;
};

struct BucketedRateInstrumentSensitivityResult {
  double base_npv = 0.0;
  std::vector<BucketedRateInstrumentDelta> deltas;
};

struct PreparedBucketedRateInstrumentSensitivityProgram {
  fastad::DeterministicProgram program;
  std::vector<RateInstrumentQuote> sorted_instruments;
  std::vector<std::size_t> sorted_to_original;
};

std::vector<Date> standard_rate_bucket_dates(const Date& reference_date, int horizon_years = 10);
std::vector<Date> portfolio_rate_bucket_dates(const Date& portfolio_start_date, const Date& final_date);

double portfolio_npv(
    const std::vector<NettingTrade>& trades,
    const std::shared_ptr<const YieldTermStructure>& curve);

std::vector<BucketedRateDelta> bucketed_portfolio_delta_1bp(
    const std::vector<NettingTrade>& trades,
    const std::shared_ptr<const LogLinearDiscountCurve>& curve,
    double bump_size = 1e-4);

std::vector<BucketedRateInstrumentDelta> bucketed_portfolio_instrument_delta_1bp(
    const std::vector<NettingTrade>& trades,
    Date reference_date,
    const std::vector<RateInstrumentQuote>& instruments,
    DayCountConvention day_count,
    const Calendar& calendar,
    BusinessDayConvention convention,
    double bump_size = 1e-4);

PreparedBucketedRateInstrumentSensitivityProgram prepare_bucketed_portfolio_instrument_sensitivity_aadc(
    const std::vector<NettingTrade>& trades,
    Date reference_date,
    const std::vector<RateInstrumentQuote>& instruments,
    DayCountConvention day_count,
    const Calendar& calendar,
    BusinessDayConvention convention);

BucketedRateInstrumentSensitivityResult bucketed_portfolio_instrument_sensitivity_aadc_1bp(
    const PreparedBucketedRateInstrumentSensitivityProgram& prepared,
    const std::vector<RateInstrumentQuote>& instruments,
    double bump_size = 1e-4);

BucketedRateInstrumentSensitivityResult bucketed_portfolio_instrument_sensitivity_aadc_1bp(
    const std::vector<NettingTrade>& trades,
    Date reference_date,
    const std::vector<RateInstrumentQuote>& instruments,
    DayCountConvention day_count,
    const Calendar& calendar,
    BusinessDayConvention convention,
    double bump_size = 1e-4);

struct BucketedCreditDelta {
  Date bucket_date;
  double cva_change_1bp = 0.0;
  double dva_change_1bp = 0.0;
};

std::vector<BucketedCreditDelta> bucketed_credit_delta_1bp(
    const NettingSet& netting_set,
    const ExposureCube& cube,
    const std::shared_ptr<const YieldTermStructure>& discount_curve,
    double bump_size = 1e-4);

}  // namespace rates
