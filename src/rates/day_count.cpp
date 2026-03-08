#include "rates/day_count.hpp"

#include <algorithm>
#include <stdexcept>

namespace rates {

double year_fraction(const Date& start, const Date& end, DayCountConvention convention) {
  const double days = static_cast<double>(end.serial() - start.serial());
  switch (convention) {
    case DayCountConvention::Actual360:
      return days / 360.0;
    case DayCountConvention::Actual365Fixed:
      return days / 365.0;
    case DayCountConvention::Thirty360: {
      const int d1 = std::min(static_cast<int>(start.day()), 30);
      const int d2 = std::min(static_cast<int>(end.day()), d1 == 30 ? 30 : static_cast<int>(end.day()));
      return (360.0 * static_cast<double>(end.year() - start.year()) +
              30.0 * static_cast<double>(static_cast<int>(end.month()) - static_cast<int>(start.month())) +
              static_cast<double>(d2 - d1)) /
             360.0;
    }
  }
  throw std::runtime_error("Unsupported day count convention");
}

}  // namespace rates
