#pragma once

#include "rates/date.hpp"
#include "rates/day_count.hpp"

#include <memory>
#include <string>
#include <vector>

namespace rates {

class DefaultProbabilityTermStructure {
 public:
  DefaultProbabilityTermStructure(Date reference_date, DayCountConvention day_count);
  virtual ~DefaultProbabilityTermStructure() = default;

  const Date& reference_date() const;
  DayCountConvention day_count() const;

  double time_from_reference(const Date& date) const;
  double survival_probability(const Date& date) const;
  virtual double survival_probability(double time) const = 0;
  virtual double hazard_rate(double time) const = 0;

  double default_probability(double start_time, double end_time) const;
  double default_probability(const Date& start_date, const Date& end_date) const;

 private:
  Date reference_date_;
  DayCountConvention day_count_;
};

using DefaultProbabilityHandle = std::shared_ptr<const DefaultProbabilityTermStructure>;

class FlatHazardRateCurve final : public DefaultProbabilityTermStructure {
 public:
  FlatHazardRateCurve(Date reference_date, DayCountConvention day_count, double hazard_rate);

  double survival_probability(double time) const override;
  double hazard_rate(double time) const override;

 private:
  double hazard_rate_ = 0.0;
};

class LogLinearSurvivalCurve final : public DefaultProbabilityTermStructure {
 public:
  LogLinearSurvivalCurve(
      Date reference_date,
      std::vector<Date> dates,
      std::vector<double> survival_probabilities,
      DayCountConvention day_count);

  double survival_probability(double time) const override;
  double hazard_rate(double time) const override;

 private:
  std::vector<Date> dates_;
  std::vector<double> times_;
  std::vector<double> survivals_;
  std::vector<double> log_survivals_;
};

class Counterparty {
 public:
  Counterparty(std::string name, double recovery_rate, DefaultProbabilityHandle default_curve);

  const std::string& name() const;
  double recovery_rate() const;
  const DefaultProbabilityHandle& default_curve() const;

 private:
  std::string name_;
  double recovery_rate_ = 0.0;
  DefaultProbabilityHandle default_curve_;
};

}  // namespace rates
