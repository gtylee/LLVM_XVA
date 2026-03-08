#include "tape_bs.hpp"

#include <cmath>

namespace bs {
namespace {

constexpr double kInvSqrt2 = 0.70710678118654752440;

}  // namespace

aad::Var taped_normal_cdf(const aad::Var& x) {
  return 0.5 * (1.0 + aad::erf(kInvSqrt2 * x));
}

aad::Var taped_call_price(
    const aad::Var& spot,
    const aad::Var& strike,
    const aad::Var& rate,
    const aad::Var& sigma,
    const aad::Var& maturity) {
  const aad::Var sqrt_t = aad::sqrt(maturity);
  const aad::Var sigma_sqrt_t = sigma * sqrt_t;
  const aad::Var log_sk = aad::log(spot / strike);
  const aad::Var drift = (rate + 0.5 * sigma * sigma) * maturity;
  const aad::Var d1 = (log_sk + drift) / sigma_sqrt_t;
  const aad::Var d2 = d1 - sigma_sqrt_t;
  const aad::Var discount = aad::exp(-(rate * maturity));
  return spot * taped_normal_cdf(d1) - strike * discount * taped_normal_cdf(d2);
}

aad::Var taped_put_price(
    const aad::Var& spot,
    const aad::Var& strike,
    const aad::Var& rate,
    const aad::Var& sigma,
    const aad::Var& maturity) {
  const aad::Var sqrt_t = aad::sqrt(maturity);
  const aad::Var sigma_sqrt_t = sigma * sqrt_t;
  const aad::Var log_sk = aad::log(spot / strike);
  const aad::Var drift = (rate + 0.5 * sigma * sigma) * maturity;
  const aad::Var d1 = (log_sk + drift) / sigma_sqrt_t;
  const aad::Var d2 = d1 - sigma_sqrt_t;
  const aad::Var discount = aad::exp(-(rate * maturity));
  return strike * discount * taped_normal_cdf(-d2) - spot * taped_normal_cdf(-d1);
}

}  // namespace bs
