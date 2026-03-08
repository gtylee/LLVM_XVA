#include "rates/xva_credit.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace rates {

DefaultProbabilityTermStructure::DefaultProbabilityTermStructure(Date reference_date, DayCountConvention day_count)
    : reference_date_(reference_date), day_count_(day_count) {}

const Date& DefaultProbabilityTermStructure::reference_date() const {
  return reference_date_;
}

DayCountConvention DefaultProbabilityTermStructure::day_count() const {
  return day_count_;
}

double DefaultProbabilityTermStructure::time_from_reference(const Date& date) const {
  return year_fraction(reference_date_, date, day_count_);
}

double DefaultProbabilityTermStructure::survival_probability(const Date& date) const {
  return survival_probability(time_from_reference(date));
}

double DefaultProbabilityTermStructure::default_probability(double start_time, double end_time) const {
  const double start = std::max(start_time, 0.0);
  const double end = std::max(end_time, start);
  return std::max(0.0, survival_probability(start) - survival_probability(end));
}

double DefaultProbabilityTermStructure::default_probability(const Date& start_date, const Date& end_date) const {
  return default_probability(time_from_reference(start_date), time_from_reference(end_date));
}

FlatHazardRateCurve::FlatHazardRateCurve(Date reference_date, DayCountConvention day_count, double hazard_rate)
    : DefaultProbabilityTermStructure(reference_date, day_count), hazard_rate_(hazard_rate) {
  if (hazard_rate_ < 0.0) {
    throw std::runtime_error("FlatHazardRateCurve requires non-negative hazard rate");
  }
}

double FlatHazardRateCurve::survival_probability(double time) const {
  return std::exp(-hazard_rate_ * std::max(time, 0.0));
}

double FlatHazardRateCurve::hazard_rate(double) const {
  return hazard_rate_;
}

LogLinearSurvivalCurve::LogLinearSurvivalCurve(
    Date reference_date,
    std::vector<Date> dates,
    std::vector<double> survival_probabilities,
    DayCountConvention day_count)
    : DefaultProbabilityTermStructure(reference_date, day_count),
      dates_(std::move(dates)),
      survivals_(std::move(survival_probabilities)) {
  if (dates_.empty() || dates_.size() != survivals_.size()) {
    throw std::runtime_error("LogLinearSurvivalCurve requires matching non-empty nodes");
  }

  times_.reserve(dates_.size());
  log_survivals_.reserve(survivals_.size());
  double previous_time = 0.0;
  double previous_survival = 1.0;
  for (std::size_t i = 0; i < dates_.size(); ++i) {
    const double time = time_from_reference(dates_[i]);
    if (time <= previous_time) {
      throw std::runtime_error("Survival curve dates must be strictly increasing");
    }
    if (!(survivals_[i] > 0.0) || survivals_[i] > previous_survival + 1e-12) {
      throw std::runtime_error("Survival probabilities must be positive and non-increasing");
    }
    times_.push_back(time);
    log_survivals_.push_back(std::log(std::max(survivals_[i], std::numeric_limits<double>::min())));
    previous_time = time;
    previous_survival = survivals_[i];
  }
}

double LogLinearSurvivalCurve::survival_probability(double time) const {
  if (time <= 0.0) {
    return 1.0;
  }

  if (time <= times_.front()) {
    const double slope = log_survivals_.front() / times_.front();
    return std::exp(slope * time);
  }

  const auto upper = std::lower_bound(times_.begin(), times_.end(), time);
  if (upper == times_.end()) {
    const std::size_t last = times_.size() - 1;
    const std::size_t prev = last == 0 ? 0 : last - 1;
    const double t0 = prev == last ? 0.0 : times_[prev];
    const double l0 = prev == last ? 0.0 : log_survivals_[prev];
    const double slope = (log_survivals_[last] - l0) / (times_[last] - t0);
    return std::exp(log_survivals_[last] + slope * (time - times_[last]));
  }

  const std::size_t upper_index = static_cast<std::size_t>(upper - times_.begin());
  if (*upper == time) {
    return survivals_[upper_index];
  }

  const std::size_t lower_index = upper_index - 1;
  const double t0 = times_[lower_index];
  const double t1 = times_[upper_index];
  const double w = (time - t0) / (t1 - t0);
  const double log_survival =
      (1.0 - w) * log_survivals_[lower_index] + w * log_survivals_[upper_index];
  return std::exp(log_survival);
}

double LogLinearSurvivalCurve::hazard_rate(double time) const {
  if (time <= 0.0) {
    return -log_survivals_.front() / times_.front();
  }

  if (time <= times_.front()) {
    return -log_survivals_.front() / times_.front();
  }

  const auto upper = std::lower_bound(times_.begin(), times_.end(), time);
  if (upper == times_.end()) {
    const std::size_t last = times_.size() - 1;
    const std::size_t prev = last == 0 ? 0 : last - 1;
    const double t0 = prev == last ? 0.0 : times_[prev];
    const double l0 = prev == last ? 0.0 : log_survivals_[prev];
    return -(log_survivals_[last] - l0) / (times_[last] - t0);
  }

  const std::size_t upper_index = static_cast<std::size_t>(upper - times_.begin());
  return -(log_survivals_[upper_index] - log_survivals_[upper_index - 1]) /
         (times_[upper_index] - times_[upper_index - 1]);
}

Counterparty::Counterparty(std::string name, double recovery_rate, DefaultProbabilityHandle default_curve)
    : name_(std::move(name)), recovery_rate_(recovery_rate), default_curve_(std::move(default_curve)) {
  if (name_.empty()) {
    throw std::runtime_error("Counterparty requires a name");
  }
  if (recovery_rate_ < 0.0 || recovery_rate_ > 1.0) {
    throw std::runtime_error("Counterparty recovery rate must be in [0,1]");
  }
  if (default_curve_ == nullptr) {
    throw std::runtime_error("Counterparty requires a default curve");
  }
}

const std::string& Counterparty::name() const {
  return name_;
}

double Counterparty::recovery_rate() const {
  return recovery_rate_;
}

const DefaultProbabilityHandle& Counterparty::default_curve() const {
  return default_curve_;
}

}  // namespace rates
