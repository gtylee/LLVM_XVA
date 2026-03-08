#include "rates/vanilla_swap.hpp"

#include <cmath>
#include <stdexcept>

namespace rates {

double FixedCoupon::amount() const {
  return nominal * fixed_rate * accrual_factor;
}

IborIndex::IborIndex(
    std::string name,
    Period tenor,
    DayCountConvention day_count,
    std::shared_ptr<const Calendar> calendar,
    BusinessDayConvention convention,
    YieldTermStructureHandle forward_curve)
    : name_(std::move(name)),
      tenor_(tenor),
      day_count_(day_count),
      calendar_(std::move(calendar)),
      convention_(convention),
      forward_curve_(std::move(forward_curve)) {
  if (calendar_ == nullptr || forward_curve_ == nullptr) {
    throw std::runtime_error("IborIndex requires calendar and forward curve");
  }
}

const std::string& IborIndex::name() const {
  return name_;
}

const Period& IborIndex::tenor() const {
  return tenor_;
}

DayCountConvention IborIndex::day_count() const {
  return day_count_;
}

const Calendar& IborIndex::calendar() const {
  return *calendar_;
}

const std::shared_ptr<const Calendar>& IborIndex::calendar_handle() const {
  return calendar_;
}

BusinessDayConvention IborIndex::convention() const {
  return convention_;
}

const YieldTermStructureHandle& IborIndex::forward_curve() const {
  return forward_curve_;
}

double IborIndex::forward_rate(const Date& start_date, const Date& end_date) const {
  const double accrual = year_fraction(start_date, end_date, day_count_);
  if (accrual <= 0.0) {
    throw std::runtime_error("IborIndex accrual must be positive");
  }
  const double start_df = forward_curve_->discount(start_date);
  const double end_df = forward_curve_->discount(end_date);
  return (start_df / end_df - 1.0) / accrual;
}

VanillaSwap::VanillaSwap(
    SwapType type,
    double nominal,
    Schedule fixed_schedule,
    Schedule floating_schedule,
    double fixed_rate,
    DayCountConvention fixed_day_count,
    std::shared_ptr<IborIndex> ibor_index,
    double spread)
    : type_(type),
      nominal_(nominal),
      fixed_schedule_(std::move(fixed_schedule)),
      floating_schedule_(std::move(floating_schedule)),
      fixed_rate_(fixed_rate),
      fixed_day_count_(fixed_day_count),
      ibor_index_(std::move(ibor_index)),
      spread_(spread) {
  if (nominal_ <= 0.0 || ibor_index_ == nullptr) {
    throw std::runtime_error("VanillaSwap requires positive nominal and a valid index");
  }
  build_legs();
}

void VanillaSwap::set_pricing_engine(std::shared_ptr<const VanillaSwapEngine> engine) {
  pricing_engine_ = std::move(engine);
}

SwapType VanillaSwap::type() const {
  return type_;
}

double VanillaSwap::nominal() const {
  return nominal_;
}

double VanillaSwap::fixed_rate() const {
  return fixed_rate_;
}

double VanillaSwap::spread() const {
  return spread_;
}

DayCountConvention VanillaSwap::fixed_day_count() const {
  return fixed_day_count_;
}

DayCountConvention VanillaSwap::floating_day_count() const {
  return ibor_index_->day_count();
}

const Schedule& VanillaSwap::fixed_schedule() const {
  return fixed_schedule_;
}

const Schedule& VanillaSwap::floating_schedule() const {
  return floating_schedule_;
}

const std::shared_ptr<IborIndex>& VanillaSwap::ibor_index() const {
  return ibor_index_;
}

const std::vector<FixedCoupon>& VanillaSwap::fixed_leg() const {
  return fixed_leg_;
}

const std::vector<FloatingCoupon>& VanillaSwap::floating_leg() const {
  return floating_leg_;
}

SwapResults VanillaSwap::results() const {
  if (pricing_engine_ == nullptr) {
    throw std::runtime_error("VanillaSwap pricing engine not set");
  }
  return pricing_engine_->calculate(*this);
}

double VanillaSwap::NPV() const {
  return results().npv;
}

double VanillaSwap::fair_rate() const {
  return results().fair_rate;
}

double VanillaSwap::annuity() const {
  return results().annuity;
}

void VanillaSwap::build_legs() {
  if (fixed_schedule_.size() < 2 || floating_schedule_.size() < 2) {
    throw std::runtime_error("VanillaSwap schedules must contain at least two dates");
  }

  fixed_leg_.clear();
  floating_leg_.clear();

  for (std::size_t i = 1; i < fixed_schedule_.size(); ++i) {
    const Date& start = fixed_schedule_[i - 1];
    const Date& end = fixed_schedule_[i];
    fixed_leg_.push_back(FixedCoupon{
        start,
        end,
        end,
        year_fraction(start, end, fixed_day_count_),
        nominal_,
        fixed_rate_,
    });
  }

  for (std::size_t i = 1; i < floating_schedule_.size(); ++i) {
    const Date& start = floating_schedule_[i - 1];
    const Date& end = floating_schedule_[i];
    floating_leg_.push_back(FloatingCoupon{
        start,
        end,
        end,
        year_fraction(start, end, ibor_index_->day_count()),
        nominal_,
        spread_,
    });
  }
}

}  // namespace rates
