#pragma once

#include "rates/date.hpp"
#include "rates/vanilla_swap.hpp"

#include <memory>

namespace rates {

enum class SettlementType {
  Physical,
};

struct EuropeanExercise {
  Date exercise_date;
};

struct SwaptionResults {
  double npv = 0.0;
  double standard_error = 0.0;
};

class Swaption;

class SwaptionEngine {
 public:
  virtual ~SwaptionEngine() = default;
  virtual SwaptionResults calculate(const Swaption& swaption) const = 0;
};

class Swaption {
 public:
  Swaption(VanillaSwap underlying, EuropeanExercise exercise, SettlementType settlement = SettlementType::Physical);

  void set_pricing_engine(std::shared_ptr<const SwaptionEngine> engine);

  const VanillaSwap& underlying_swap() const;
  const EuropeanExercise& exercise() const;
  SettlementType settlement() const;

  SwaptionResults results() const;
  double NPV() const;
  double standard_error() const;

 private:
  VanillaSwap underlying_;
  EuropeanExercise exercise_;
  SettlementType settlement_ = SettlementType::Physical;
  std::shared_ptr<const SwaptionEngine> pricing_engine_;
};

}  // namespace rates
