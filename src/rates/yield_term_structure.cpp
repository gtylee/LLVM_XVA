#include "rates/yield_term_structure.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace rates {
namespace {

double safe_discount(double value) {
  return std::max(value, std::numeric_limits<double>::min());
}

}  // namespace

YieldTermStructure::YieldTermStructure(Date reference_date, DayCountConvention day_count)
    : reference_date_(reference_date), day_count_(day_count) {}

const Date& YieldTermStructure::reference_date() const {
  return reference_date_;
}

DayCountConvention YieldTermStructure::day_count() const {
  return day_count_;
}

double YieldTermStructure::time_from_reference(const Date& date) const {
  return year_fraction(reference_date_, date, day_count_);
}

double YieldTermStructure::discount(const Date& date) const {
  return discount(time_from_reference(date));
}

double YieldTermStructure::zero_rate(double time) const {
  if (time <= 0.0) {
    return -std::log(safe_discount(discount(1.0 / 3650.0))) / (1.0 / 3650.0);
  }
  return -std::log(safe_discount(discount(time))) / time;
}

double YieldTermStructure::zero_rate(const Date& date) const {
  return zero_rate(time_from_reference(date));
}

double YieldTermStructure::forward_rate(double start_time, double end_time) const {
  const double dt = std::max(end_time - start_time, 1e-10);
  return std::log(safe_discount(discount(start_time)) / safe_discount(discount(end_time))) / dt;
}

double YieldTermStructure::forward_rate(const Date& start_date, const Date& end_date) const {
  return forward_rate(time_from_reference(start_date), time_from_reference(end_date));
}

LogLinearDiscountCurve::LogLinearDiscountCurve(
    Date reference_date,
    std::vector<Date> dates,
    std::vector<double> discounts,
    DayCountConvention day_count)
    : YieldTermStructure(reference_date, day_count),
      dates_(std::move(dates)),
      discounts_(std::move(discounts)) {
  if (dates_.empty() || dates_.size() != discounts_.size()) {
    throw std::runtime_error("LogLinearDiscountCurve requires matching non-empty nodes");
  }

  times_.reserve(dates_.size());
  log_discounts_.reserve(discounts_.size());
  double previous_time = 0.0;
  for (std::size_t i = 0; i < dates_.size(); ++i) {
    const double time = time_from_reference(dates_[i]);
    if (time <= previous_time) {
      throw std::runtime_error("Curve dates must be strictly increasing after reference date");
    }
    if (!(discounts_[i] > 0.0)) {
      throw std::runtime_error("Curve discounts must be positive");
    }
    times_.push_back(time);
    log_discounts_.push_back(std::log(discounts_[i]));
    previous_time = time;
  }
}

double LogLinearDiscountCurve::discount(double time) const {
  if (time <= 0.0) {
    return 1.0;
  }

  if (time <= times_.front()) {
    const double slope = log_discounts_.front() / times_.front();
    return std::exp(slope * time);
  }

  const auto upper = std::lower_bound(times_.begin(), times_.end(), time);
  if (upper == times_.end()) {
    const std::size_t last = times_.size() - 1;
    const std::size_t prev = last == 0 ? 0 : last - 1;
    const double t0 = prev == last ? 0.0 : times_[prev];
    const double l0 = prev == last ? 0.0 : log_discounts_[prev];
    const double slope = (log_discounts_[last] - l0) / (times_[last] - t0);
    return std::exp(log_discounts_[last] + slope * (time - times_[last]));
  }

  if (*upper == time) {
    return discounts_[static_cast<std::size_t>(upper - times_.begin())];
  }

  const std::size_t upper_index = static_cast<std::size_t>(upper - times_.begin());
  const std::size_t lower_index = upper_index - 1;
  const double t0 = times_[lower_index];
  const double t1 = times_[upper_index];
  const double w = (time - t0) / (t1 - t0);
  const double interpolated_log = (1.0 - w) * log_discounts_[lower_index] + w * log_discounts_[upper_index];
  return std::exp(interpolated_log);
}

double LogLinearDiscountCurve::instantaneous_forward(double time) const {
  if (time <= 0.0) {
    return -log_discounts_.front() / times_.front();
  }
  if (time <= times_.front()) {
    return -log_discounts_.front() / times_.front();
  }

  const auto upper = std::lower_bound(times_.begin(), times_.end(), time);
  if (upper == times_.end()) {
    const std::size_t last = times_.size() - 1;
    const std::size_t prev = last == 0 ? 0 : last - 1;
    const double t0 = prev == last ? 0.0 : times_[prev];
    const double l0 = prev == last ? 0.0 : log_discounts_[prev];
    return -(log_discounts_[last] - l0) / (times_[last] - t0);
  }

  const std::size_t upper_index = static_cast<std::size_t>(upper - times_.begin());
  if (upper_index == 0) {
    return -log_discounts_.front() / times_.front();
  }
  return -(log_discounts_[upper_index] - log_discounts_[upper_index - 1]) /
         (times_[upper_index] - times_[upper_index - 1]);
}

const std::vector<Date>& LogLinearDiscountCurve::dates() const {
  return dates_;
}

const std::vector<double>& LogLinearDiscountCurve::discounts() const {
  return discounts_;
}

const std::vector<double>& LogLinearDiscountCurve::times() const {
  return times_;
}

}  // namespace rates
