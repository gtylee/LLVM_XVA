#include "bs_formula.hpp"

#include <cmath>
#include <limits>

namespace bs {
namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

bool invalid_inputs(double spot, double strike, double rate, double sigma, double maturity) {
  if (!std::isfinite(spot) || !std::isfinite(strike) || !std::isfinite(rate) ||
      !std::isfinite(sigma) || !std::isfinite(maturity)) {
    return true;
  }
  return spot <= 0.0 || strike <= 0.0;
}

double deterministic_call(double spot, double strike, double rate, double maturity) {
  const double discounted_strike = strike * std::exp(-rate * maturity);
  return std::fmax(spot - discounted_strike, 0.0);
}

double deterministic_put(double spot, double strike, double rate, double maturity) {
  const double discounted_strike = strike * std::exp(-rate * maturity);
  return std::fmax(discounted_strike - spot, 0.0);
}

}  // namespace

double normal_pdf(double x) {
  return std::exp(-0.5 * x * x) / std::sqrt(2.0 * kPi);
}

double normal_cdf(double x) {
  return 0.5 * (1.0 + std::erf(x / std::sqrt(2.0)));
}

double call_price(double spot, double strike, double rate, double sigma, double maturity) {
  if (invalid_inputs(spot, strike, rate, sigma, maturity)) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  if (maturity <= 0.0) {
    return std::fmax(spot - strike, 0.0);
  }
  if (sigma <= 0.0) {
    return deterministic_call(spot, strike, rate, maturity);
  }

  const double sqrt_t = std::sqrt(maturity);
  const double sigma_sqrt_t = sigma * sqrt_t;
  const double log_sk = std::log(spot / strike);
  const double drift = (rate + 0.5 * sigma * sigma) * maturity;
  const double d1 = (log_sk + drift) / sigma_sqrt_t;
  const double d2 = d1 - sigma_sqrt_t;

  return spot * normal_cdf(d1) - strike * std::exp(-rate * maturity) * normal_cdf(d2);
}

double put_price(double spot, double strike, double rate, double sigma, double maturity) {
  if (invalid_inputs(spot, strike, rate, sigma, maturity)) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  if (maturity <= 0.0) {
    return std::fmax(strike - spot, 0.0);
  }
  if (sigma <= 0.0) {
    return deterministic_put(spot, strike, rate, maturity);
  }

  const double sqrt_t = std::sqrt(maturity);
  const double sigma_sqrt_t = sigma * sqrt_t;
  const double log_sk = std::log(spot / strike);
  const double drift = (rate + 0.5 * sigma * sigma) * maturity;
  const double d1 = (log_sk + drift) / sigma_sqrt_t;
  const double d2 = d1 - sigma_sqrt_t;

  return strike * std::exp(-rate * maturity) * normal_cdf(-d2) - spot * normal_cdf(-d1);
}

}  // namespace bs
