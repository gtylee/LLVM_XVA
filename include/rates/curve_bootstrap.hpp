#pragma once

#include "rates/schedule.hpp"
#include "rates/yield_term_structure.hpp"

#include <memory>
#include <string>
#include <vector>

namespace rates {

enum class RateInstrumentType {
  Deposit,
  Swap,
};

struct RateInstrumentQuote {
  std::string id;
  RateInstrumentType type = RateInstrumentType::Deposit;
  Date maturity;
  double quote = 0.0;
};

std::shared_ptr<const LogLinearDiscountCurve> bootstrap_log_linear_discount_curve(
    Date reference_date,
    const std::vector<RateInstrumentQuote>& instruments,
    DayCountConvention day_count,
    const Calendar& calendar,
    BusinessDayConvention convention);

}  // namespace rates
