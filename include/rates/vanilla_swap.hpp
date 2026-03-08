#pragma once

#include "rates/day_count.hpp"
#include "rates/schedule.hpp"
#include "rates/yield_term_structure.hpp"

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace rates {

enum class SwapType {
  Payer,
  Receiver,
};

struct FixedCoupon {
  Date accrual_start;
  Date accrual_end;
  Date payment_date;
  double accrual_factor = 0.0;
  double nominal = 0.0;
  double fixed_rate = 0.0;

  double amount() const;
};

struct FloatingCoupon {
  Date accrual_start;
  Date accrual_end;
  Date payment_date;
  double accrual_factor = 0.0;
  double nominal = 0.0;
  double spread = 0.0;
};

class IborIndex {
 public:
  IborIndex(
      std::string name,
      Period tenor,
      DayCountConvention day_count,
      std::shared_ptr<const Calendar> calendar,
      BusinessDayConvention convention,
      YieldTermStructureHandle forward_curve);

  const std::string& name() const;
  const Period& tenor() const;
  DayCountConvention day_count() const;
  const Calendar& calendar() const;
  const std::shared_ptr<const Calendar>& calendar_handle() const;
  BusinessDayConvention convention() const;
  const YieldTermStructureHandle& forward_curve() const;

  double forward_rate(const Date& start_date, const Date& end_date) const;

 private:
  std::string name_;
  Period tenor_;
  DayCountConvention day_count_ = DayCountConvention::Actual360;
  std::shared_ptr<const Calendar> calendar_;
  BusinessDayConvention convention_ = BusinessDayConvention::ModifiedFollowing;
  YieldTermStructureHandle forward_curve_;
};

struct SwapResults {
  double npv = 0.0;
  double fixed_leg_npv = 0.0;
  double floating_leg_npv = 0.0;
  double annuity = 0.0;
  double fair_rate = 0.0;
};

class VanillaSwap;

class VanillaSwapEngine {
 public:
  virtual ~VanillaSwapEngine() = default;
  virtual SwapResults calculate(const VanillaSwap& swap) const = 0;
};

class VanillaSwap {
 public:
  VanillaSwap(
      SwapType type,
      double nominal,
      Schedule fixed_schedule,
      Schedule floating_schedule,
      double fixed_rate,
      DayCountConvention fixed_day_count,
      std::shared_ptr<IborIndex> ibor_index,
      double spread = 0.0);

  void set_pricing_engine(std::shared_ptr<const VanillaSwapEngine> engine);

  SwapType type() const;
  double nominal() const;
  double fixed_rate() const;
  double spread() const;
  DayCountConvention fixed_day_count() const;
  DayCountConvention floating_day_count() const;
  const Schedule& fixed_schedule() const;
  const Schedule& floating_schedule() const;
  const std::shared_ptr<IborIndex>& ibor_index() const;
  const std::vector<FixedCoupon>& fixed_leg() const;
  const std::vector<FloatingCoupon>& floating_leg() const;

  SwapResults results() const;
  double NPV() const;
  double fair_rate() const;
  double annuity() const;

 private:
  void build_legs();

  SwapType type_ = SwapType::Payer;
  double nominal_ = 0.0;
  Schedule fixed_schedule_;
  Schedule floating_schedule_;
  double fixed_rate_ = 0.0;
  DayCountConvention fixed_day_count_ = DayCountConvention::Actual365Fixed;
  std::shared_ptr<IborIndex> ibor_index_;
  double spread_ = 0.0;
  std::vector<FixedCoupon> fixed_leg_;
  std::vector<FloatingCoupon> floating_leg_;
  std::shared_ptr<const VanillaSwapEngine> pricing_engine_;
};

}  // namespace rates
