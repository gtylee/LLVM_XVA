#include "rates/hull_white.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace rates {
namespace {

constexpr double kInvSqrt2 = 0.70710678118654752440;

double normal_cdf(double x) {
  return 0.5 * (1.0 + std::erf(x * kInvSqrt2));
}

double safe_a(double value) {
  return std::fabs(value) < 1e-10 ? 0.0 : value;
}

}  // namespace

HullWhite::HullWhite(YieldTermStructureHandle term_structure, double mean_reversion, double sigma)
    : term_structure_(std::move(term_structure)), mean_reversion_(mean_reversion), sigma_(sigma) {
  if (term_structure_ == nullptr) {
    throw std::runtime_error("HullWhite requires a term structure");
  }
  if (sigma_ < 0.0) {
    throw std::runtime_error("HullWhite sigma must be non-negative");
  }
}

const YieldTermStructureHandle& HullWhite::term_structure() const {
  return term_structure_;
}

double HullWhite::mean_reversion() const {
  return mean_reversion_;
}

double HullWhite::sigma() const {
  return sigma_;
}

double HullWhite::B(double t, double T) const {
  if (T <= t) {
    return 0.0;
  }
  const double a = safe_a(mean_reversion_);
  if (a == 0.0) {
    return T - t;
  }
  return (1.0 - std::exp(-a * (T - t))) / a;
}

double HullWhite::A(double t, double T) const {
  if (T <= t) {
    return 1.0;
  }
  const double p0t = term_structure_->discount(t);
  const double p0T = term_structure_->discount(T);
  const double f0t = term_structure_->instantaneous_forward(t);
  const double b = B(t, T);
  const double a = safe_a(mean_reversion_);

  double variance_term = 0.0;
  if (a == 0.0) {
    variance_term = 0.5 * sigma_ * sigma_ * t * b * b;
  } else {
    variance_term = (sigma_ * sigma_ / (4.0 * a)) * (1.0 - std::exp(-2.0 * a * t)) * b * b;
  }
  return (p0T / p0t) * std::exp(b * f0t - variance_term);
}

double HullWhite::phi(double t) const {
  const double f0t = term_structure_->instantaneous_forward(t);
  const double a = safe_a(mean_reversion_);
  if (a == 0.0) {
    return f0t + 0.5 * sigma_ * sigma_ * t * t;
  }
  const double factor = (1.0 - std::exp(-a * t)) / a;
  return f0t + 0.5 * sigma_ * sigma_ * factor * factor;
}

double HullWhite::discount_bond(double t, double T, double short_rate_t) const {
  if (T <= t) {
    return 1.0;
  }
  return A(t, T) * std::exp(-B(t, T) * short_rate_t);
}

double HullWhite::discount_bond_option(
    OptionType type, double strike, double option_maturity, double bond_maturity) const {
  if (bond_maturity <= option_maturity) {
    return 0.0;
  }
  const double p0s = term_structure_->discount(option_maturity);
  const double p0t = term_structure_->discount(bond_maturity);
  const double a = safe_a(mean_reversion_);
  const double b = B(option_maturity, bond_maturity);
  const double variance =
      a == 0.0
          ? sigma_ * sigma_ * option_maturity * b * b
          : (sigma_ * sigma_ / (2.0 * a)) * (1.0 - std::exp(-2.0 * a * option_maturity)) * b * b;
  const double stddev = std::sqrt(std::max(variance, 0.0));
  if (stddev < 1e-12) {
    const double intrinsic =
        type == OptionType::Call ? std::max(p0t - strike * p0s, 0.0) : std::max(strike * p0s - p0t, 0.0);
    return intrinsic;
  }

  const double h = std::log(p0t / (strike * p0s)) / stddev + 0.5 * stddev;
  if (type == OptionType::Call) {
    return p0t * normal_cdf(h) - strike * p0s * normal_cdf(h - stddev);
  }
  return strike * p0s * normal_cdf(-h + stddev) - p0t * normal_cdf(-h);
}

double HullWhite::state_variance(double time) const {
  const double a = safe_a(mean_reversion_);
  if (a == 0.0) {
    return sigma_ * sigma_ * time;
  }
  return (sigma_ * sigma_ / (2.0 * a)) * (1.0 - std::exp(-2.0 * a * time));
}

double HullWhite::state_step_stddev(double dt) const {
  return std::sqrt(std::max(state_variance(dt), 0.0));
}

double HullWhite::evolve_state(double state, double dt, double z) const {
  const double a = safe_a(mean_reversion_);
  if (a == 0.0) {
    return state + sigma_ * std::sqrt(dt) * z;
  }
  const double mean = state * std::exp(-a * dt);
  const double variance = (sigma_ * sigma_ / (2.0 * a)) * (1.0 - std::exp(-2.0 * a * dt));
  return mean + std::sqrt(std::max(variance, 0.0)) * z;
}

}  // namespace rates
