#pragma once

#include "rates/date.hpp"

#include <vector>

namespace rates {

enum class DateGenerationRule {
  Forward,
  Backward,
};

class Schedule {
 public:
  Schedule() = default;
  Schedule(
      Date effective_date,
      Date termination_date,
      Period tenor,
      const Calendar& calendar,
      BusinessDayConvention convention,
      BusinessDayConvention termination_convention,
      DateGenerationRule rule = DateGenerationRule::Forward,
      bool end_of_month = false);

  const std::vector<Date>& dates() const;
  std::size_t size() const;
  const Date& operator[](std::size_t index) const;

 private:
  std::vector<Date> dates_;
};

}  // namespace rates
