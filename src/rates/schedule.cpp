#include "rates/schedule.hpp"

#include <algorithm>
#include <stdexcept>

namespace rates {
namespace {

Date unadjusted_advance(const Date& date, const Period& tenor, bool end_of_month) {
  switch (tenor.unit) {
    case TimeUnit::Days:
      return date.add_days(tenor.length);
    case TimeUnit::Months:
      return date.add_months(tenor.length, end_of_month);
    case TimeUnit::Years:
      return date.add_months(12 * tenor.length, end_of_month);
  }
  return date;
}

Date unadjusted_retreat(const Date& date, const Period& tenor, bool end_of_month) {
  switch (tenor.unit) {
    case TimeUnit::Days:
      return date.add_days(-tenor.length);
    case TimeUnit::Months:
      return date.add_months(-tenor.length, end_of_month);
    case TimeUnit::Years:
      return date.add_months(-12 * tenor.length, end_of_month);
  }
  return date;
}

}  // namespace

Schedule::Schedule(
    Date effective_date,
    Date termination_date,
    Period tenor,
    const Calendar& calendar,
    BusinessDayConvention convention,
    BusinessDayConvention termination_convention,
    DateGenerationRule rule,
    bool end_of_month) {
  if (tenor.length <= 0) {
    throw std::runtime_error("Schedule tenor must be positive");
  }
  if (termination_date < effective_date) {
    throw std::runtime_error("Schedule termination date precedes effective date");
  }

  std::vector<Date> unadjusted_dates;
  if (rule == DateGenerationRule::Forward) {
    Date current = effective_date;
    unadjusted_dates.push_back(current);
    while (current < termination_date) {
      Date next = unadjusted_advance(current, tenor, end_of_month);
      if (next >= termination_date) {
        break;
      }
      unadjusted_dates.push_back(next);
      current = next;
    }
    unadjusted_dates.push_back(termination_date);
  } else {
    Date current = termination_date;
    unadjusted_dates.push_back(current);
    while (current > effective_date) {
      Date previous = unadjusted_retreat(current, tenor, end_of_month);
      if (previous <= effective_date) {
        break;
      }
      unadjusted_dates.push_back(previous);
      current = previous;
    }
    unadjusted_dates.push_back(effective_date);
    std::reverse(unadjusted_dates.begin(), unadjusted_dates.end());
  }

  dates_.reserve(unadjusted_dates.size());
  for (std::size_t i = 0; i < unadjusted_dates.size(); ++i) {
    const BusinessDayConvention bdc =
        i + 1 == unadjusted_dates.size() ? termination_convention : convention;
    dates_.push_back(calendar.adjust(unadjusted_dates[i], bdc));
  }
}

const std::vector<Date>& Schedule::dates() const {
  return dates_;
}

std::size_t Schedule::size() const {
  return dates_.size();
}

const Date& Schedule::operator[](std::size_t index) const {
  return dates_.at(index);
}

}  // namespace rates
