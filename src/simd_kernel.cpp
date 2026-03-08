#include "simd_kernel.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <dlfcn.h>
#include <limits>
#include <vector>

#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#endif

namespace bs {
namespace {

#if defined(__clang__) || defined(__GNUC__)
#define BS_RESTRICT __restrict__
#else
#define BS_RESTRICT
#endif

constexpr double kInvSqrt2 = 0.70710678118654752440;

using VvNormCdfFn = void (*)(double*, const double*, const int*);

VvNormCdfFn get_vvnormcdf_fn() {
#if defined(__APPLE__)
  static VvNormCdfFn fn = reinterpret_cast<VvNormCdfFn>(dlsym(RTLD_DEFAULT, "vvnormcdf"));
  return fn;
#else
  return nullptr;
#endif
}

void vector_exp(double* dst, const double* src, std::size_t n) {
#if defined(__APPLE__)
  std::size_t offset = 0;
  while (offset < n) {
    const int count = static_cast<int>(
        std::min<std::size_t>(n - offset, static_cast<std::size_t>(INT_MAX)));
    vvexp(dst + offset, src + offset, &count);
    offset += static_cast<std::size_t>(count);
  }
#else
  for (std::size_t i = 0; i < n; ++i) {
    dst[i] = std::exp(src[i]);
  }
#endif
}

void vector_log(double* dst, const double* src, std::size_t n) {
#if defined(__APPLE__)
  std::size_t offset = 0;
  while (offset < n) {
    const int count = static_cast<int>(
        std::min<std::size_t>(n - offset, static_cast<std::size_t>(INT_MAX)));
    vvlog(dst + offset, src + offset, &count);
    offset += static_cast<std::size_t>(count);
  }
#else
  for (std::size_t i = 0; i < n; ++i) {
    dst[i] = std::log(src[i]);
  }
#endif
}

void vector_sqrt(double* dst, const double* src, std::size_t n) {
#if defined(__APPLE__)
  std::size_t offset = 0;
  while (offset < n) {
    const int count = static_cast<int>(
        std::min<std::size_t>(n - offset, static_cast<std::size_t>(INT_MAX)));
    vvsqrt(dst + offset, src + offset, &count);
    offset += static_cast<std::size_t>(count);
  }
#else
  for (std::size_t i = 0; i < n; ++i) {
    dst[i] = std::sqrt(src[i]);
  }
#endif
}

void vector_normal_cdf(double* dst, const double* src, std::size_t n) {
#if defined(__APPLE__)
  const VvNormCdfFn vvnormcdf_fn = get_vvnormcdf_fn();
  if (vvnormcdf_fn != nullptr) {
    std::size_t offset = 0;
    while (offset < n) {
      const int count = static_cast<int>(
          std::min<std::size_t>(n - offset, static_cast<std::size_t>(INT_MAX)));
      vvnormcdf_fn(dst + offset, src + offset, &count);
      offset += static_cast<std::size_t>(count);
    }
    return;
  }
#endif
  for (std::size_t i = 0; i < n; ++i) {
    dst[i] = 0.5 * (1.0 + std::erf(src[i] * kInvSqrt2));
  }
}

inline double normal_cdf_fast(double x) {
  return 0.5 * (1.0 + std::erf(x * kInvSqrt2));
}

inline double call_scalar(double spot, double strike, double rate, double sigma, double maturity) {
  if (!std::isfinite(spot) || !std::isfinite(strike) || !std::isfinite(rate) ||
      !std::isfinite(sigma) || !std::isfinite(maturity) || spot <= 0.0 || strike <= 0.0) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  if (maturity <= 0.0) {
    return std::fmax(spot - strike, 0.0);
  }
  if (sigma <= 0.0) {
    return std::fmax(spot - strike * std::exp(-rate * maturity), 0.0);
  }

  const double sqrt_t = std::sqrt(maturity);
  const double sigma_sqrt_t = sigma * sqrt_t;
  const double d1 = (std::log(spot / strike) + (rate + 0.5 * sigma * sigma) * maturity) /
                    sigma_sqrt_t;
  const double d2 = d1 - sigma_sqrt_t;
  return spot * normal_cdf_fast(d1) - strike * std::exp(-rate * maturity) * normal_cdf_fast(d2);
}

inline double put_scalar(double spot, double strike, double rate, double sigma, double maturity) {
  if (!std::isfinite(spot) || !std::isfinite(strike) || !std::isfinite(rate) ||
      !std::isfinite(sigma) || !std::isfinite(maturity) || spot <= 0.0 || strike <= 0.0) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  if (maturity <= 0.0) {
    return std::fmax(strike - spot, 0.0);
  }
  if (sigma <= 0.0) {
    return std::fmax(strike * std::exp(-rate * maturity) - spot, 0.0);
  }

  const double sqrt_t = std::sqrt(maturity);
  const double sigma_sqrt_t = sigma * sqrt_t;
  const double d1 = (std::log(spot / strike) + (rate + 0.5 * sigma * sigma) * maturity) /
                    sigma_sqrt_t;
  const double d2 = d1 - sigma_sqrt_t;
  return strike * std::exp(-rate * maturity) * normal_cdf_fast(-d2) -
         spot * normal_cdf_fast(-d1);
}

}  // namespace

void bs_call_batch(
    const double* BS_RESTRICT spot,
    const double* BS_RESTRICT strike,
    const double* BS_RESTRICT rate,
    const double* BS_RESTRICT sigma,
    const double* BS_RESTRICT maturity,
    double* BS_RESTRICT out,
    std::size_t n) {
  std::vector<std::size_t> idx;
  idx.reserve(n);
  std::vector<double> log_arg;
  std::vector<double> t_arg;
  log_arg.reserve(n);
  t_arg.reserve(n);

  for (std::size_t i = 0; i < n; ++i) {
    if (!std::isfinite(spot[i]) || !std::isfinite(strike[i]) || !std::isfinite(rate[i]) ||
        !std::isfinite(sigma[i]) || !std::isfinite(maturity[i]) || spot[i] <= 0.0 || strike[i] <= 0.0) {
      out[i] = std::numeric_limits<double>::quiet_NaN();
      continue;
    }
    if (maturity[i] <= 0.0 || sigma[i] <= 0.0) {
      out[i] = call_scalar(spot[i], strike[i], rate[i], sigma[i], maturity[i]);
      continue;
    }
    idx.push_back(i);
    log_arg.push_back(spot[i] / strike[i]);
    t_arg.push_back(maturity[i]);
  }

  const std::size_t m = idx.size();
  if (m == 0) {
    return;
  }

  std::vector<double> log_sk(m), sqrt_t(m), sigma_sqrt_t(m), d1(m), d2(m);
  std::vector<double> discount_arg(m), discount(m), cdf_d1(m), cdf_d2(m);

  vector_log(log_sk.data(), log_arg.data(), m);
  vector_sqrt(sqrt_t.data(), t_arg.data(), m);

  for (std::size_t j = 0; j < m; ++j) {
    const std::size_t i = idx[j];
    const double sig = sigma[i];
    const double t = maturity[i];
    sigma_sqrt_t[j] = sig * sqrt_t[j];
    d1[j] = (log_sk[j] + (rate[i] + 0.5 * sig * sig) * t) / sigma_sqrt_t[j];
    d2[j] = d1[j] - sigma_sqrt_t[j];
    discount_arg[j] = -rate[i] * t;
  }

  vector_exp(discount.data(), discount_arg.data(), m);
  vector_normal_cdf(cdf_d1.data(), d1.data(), m);
  vector_normal_cdf(cdf_d2.data(), d2.data(), m);

  for (std::size_t j = 0; j < m; ++j) {
    const std::size_t i = idx[j];
    out[i] = spot[i] * cdf_d1[j] - strike[i] * discount[j] * cdf_d2[j];
  }
}

void bs_put_batch(
    const double* BS_RESTRICT spot,
    const double* BS_RESTRICT strike,
    const double* BS_RESTRICT rate,
    const double* BS_RESTRICT sigma,
    const double* BS_RESTRICT maturity,
    double* BS_RESTRICT out,
    std::size_t n) {
  std::vector<std::size_t> idx;
  idx.reserve(n);
  std::vector<double> log_arg;
  std::vector<double> t_arg;
  log_arg.reserve(n);
  t_arg.reserve(n);

  for (std::size_t i = 0; i < n; ++i) {
    if (!std::isfinite(spot[i]) || !std::isfinite(strike[i]) || !std::isfinite(rate[i]) ||
        !std::isfinite(sigma[i]) || !std::isfinite(maturity[i]) || spot[i] <= 0.0 || strike[i] <= 0.0) {
      out[i] = std::numeric_limits<double>::quiet_NaN();
      continue;
    }
    if (maturity[i] <= 0.0 || sigma[i] <= 0.0) {
      out[i] = put_scalar(spot[i], strike[i], rate[i], sigma[i], maturity[i]);
      continue;
    }
    idx.push_back(i);
    log_arg.push_back(spot[i] / strike[i]);
    t_arg.push_back(maturity[i]);
  }

  const std::size_t m = idx.size();
  if (m == 0) {
    return;
  }

  std::vector<double> log_sk(m), sqrt_t(m), sigma_sqrt_t(m), d1(m), d2(m);
  std::vector<double> discount_arg(m), discount(m), cdf_neg_d1(m), cdf_neg_d2(m);

  vector_log(log_sk.data(), log_arg.data(), m);
  vector_sqrt(sqrt_t.data(), t_arg.data(), m);

  for (std::size_t j = 0; j < m; ++j) {
    const std::size_t i = idx[j];
    const double sig = sigma[i];
    const double t = maturity[i];
    sigma_sqrt_t[j] = sig * sqrt_t[j];
    d1[j] = (log_sk[j] + (rate[i] + 0.5 * sig * sig) * t) / sigma_sqrt_t[j];
    d2[j] = d1[j] - sigma_sqrt_t[j];
    discount_arg[j] = -rate[i] * t;
  }

  vector_exp(discount.data(), discount_arg.data(), m);
  for (std::size_t j = 0; j < m; ++j) {
    d1[j] = -d1[j];
    d2[j] = -d2[j];
  }
  vector_normal_cdf(cdf_neg_d1.data(), d1.data(), m);
  vector_normal_cdf(cdf_neg_d2.data(), d2.data(), m);

  for (std::size_t j = 0; j < m; ++j) {
    const std::size_t i = idx[j];
    out[i] = strike[i] * discount[j] * cdf_neg_d2[j] - spot[i] * cdf_neg_d1[j];
  }
}

#undef BS_RESTRICT

}  // namespace bs
