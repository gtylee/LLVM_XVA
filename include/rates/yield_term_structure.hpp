#pragma once

#include "rates/date.hpp"
#include "rates/day_count.hpp"

#include <memory>
#include <vector>

namespace rates {

class YieldTermStructure {
 public:
  YieldTermStructure(Date reference_date, DayCountConvention day_count);
  virtual ~YieldTermStructure() = default;

  const Date& reference_date() const;
  DayCountConvention day_count() const;

  double time_from_reference(const Date& date) const;
  double discount(const Date& date) const;
  virtual double discount(double time) const = 0;
  virtual double instantaneous_forward(double time) const = 0;

  double zero_rate(double time) const;
  double zero_rate(const Date& date) const;
  double forward_rate(double start_time, double end_time) const;
  double forward_rate(const Date& start_date, const Date& end_date) const;

 private:
  Date reference_date_;
  DayCountConvention day_count_;
};

using YieldTermStructureHandle = std::shared_ptr<const YieldTermStructure>;

class LogLinearDiscountCurve final : public YieldTermStructure {
 public:
  LogLinearDiscountCurve(
      Date reference_date,
      std::vector<Date> dates,
      std::vector<double> discounts,
      DayCountConvention day_count);

  double discount(double time) const override;
  double instantaneous_forward(double time) const override;

  const std::vector<Date>& dates() const;
  const std::vector<double>& discounts() const;
  const std::vector<double>& times() const;

 private:
  std::vector<Date> dates_;
  std::vector<double> discounts_;
  std::vector<double> times_;
  std::vector<double> log_discounts_;
};

}  // namespace rates
