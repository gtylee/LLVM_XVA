#pragma once

#include "rates/yield_term_structure.hpp"

#include <cstddef>
#include <cstdint>

namespace rates {

enum class OptionType {
  Call,
  Put,
};

class HullWhite {
 public:
  HullWhite(YieldTermStructureHandle term_structure, double mean_reversion, double sigma);

  const YieldTermStructureHandle& term_structure() const;
  double mean_reversion() const;
  double sigma() const;

  double B(double t, double T) const;
  double A(double t, double T) const;
  double phi(double t) const;
  double discount_bond(double t, double T, double short_rate_t) const;
  double discount_bond_option(OptionType type, double strike, double option_maturity, double bond_maturity) const;

  double state_variance(double time) const;
  double state_step_stddev(double dt) const;
  double evolve_state(double state, double dt, double z) const;

 private:
  YieldTermStructureHandle term_structure_;
  double mean_reversion_ = 0.0;
  double sigma_ = 0.0;
};

}  // namespace rates
