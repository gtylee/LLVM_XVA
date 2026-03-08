#pragma once

#include "rates/date.hpp"

namespace rates {

enum class DayCountConvention {
  Actual360,
  Actual365Fixed,
  Thirty360,
};

double year_fraction(const Date& start, const Date& end, DayCountConvention convention);

}  // namespace rates
