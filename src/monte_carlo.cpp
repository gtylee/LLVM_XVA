#include "monte_carlo.hpp"
#include "stochastic_runtime.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <vector>

#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#endif

namespace bs {
namespace {

constexpr double kTwoPi = 6.283185307179586476925286766559;
constexpr double kInv2Pow64 = 5.4210108624275221700372640043497e-20;  // 1 / 2^64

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

inline std::uint64_t rotl(const std::uint64_t x, int k) {
  return (x << k) | (x >> (64 - k));
}

// SplitMix64 is used only for seeding the main generator state.
class SplitMix64 {
 public:
  explicit SplitMix64(std::uint64_t seed) : state_(seed) {}

  std::uint64_t next() {
    std::uint64_t z = (state_ += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }

 private:
  std::uint64_t state_;
};

// Small, fast generator with good statistical quality for simulation workloads.
class Xoshiro256StarStar {
 public:
  explicit Xoshiro256StarStar(std::uint64_t seed) {
    SplitMix64 sm(seed);
    s0_ = sm.next();
    s1_ = sm.next();
    s2_ = sm.next();
    s3_ = sm.next();
  }

  std::uint64_t next_u64() {
    const std::uint64_t result = rotl(s1_ * 5ULL, 7) * 9ULL;
    const std::uint64_t t = s1_ << 17;
    s2_ ^= s0_;
    s3_ ^= s1_;
    s1_ ^= s2_;
    s0_ ^= s3_;
    s2_ ^= t;
    s3_ = rotl(s3_, 45);
    return result;
  }

  double next_uniform_open01() {
    // Map to (0,1) to keep log(u) numerically safe.
    return (static_cast<double>(next_u64()) + 0.5) * kInv2Pow64;
  }

 private:
  std::uint64_t s0_ = 0;
  std::uint64_t s1_ = 0;
  std::uint64_t s2_ = 0;
  std::uint64_t s3_ = 0;
};

class BoxMullerNormal {
 public:
  explicit BoxMullerNormal(Xoshiro256StarStar& rng) : rng_(rng) {}

  double next() {
    if (has_spare_) {
      has_spare_ = false;
      return spare_;
    }

    const double u1 = rng_.next_uniform_open01();
    const double u2 = rng_.next_uniform_open01();
    const double r = std::sqrt(-2.0 * std::log(u1));
    const double theta = kTwoPi * u2;
    spare_ = r * std::sin(theta);
    has_spare_ = true;
    return r * std::cos(theta);
  }

 private:
  Xoshiro256StarStar& rng_;
  bool has_spare_ = false;
  double spare_ = 0.0;
};

template <typename NormalSampler>
double mc_call_impl(
    double spot,
    double strike,
    double rate,
    double sigma,
    double maturity,
    std::size_t paths,
    NormalSampler& normal) {
  const double discount = std::exp(-rate * maturity);
  const double drift = (rate - 0.5 * sigma * sigma) * maturity;
  const double vol = sigma * std::sqrt(maturity);

  double sum_payoff = 0.0;
  const std::size_t pairs = paths / 2;

  // Antithetic variates reduce variance while keeping the implementation simple.
  for (std::size_t i = 0; i < pairs; ++i) {
    const double z = normal.next();
    const double st_pos = spot * std::exp(drift + vol * z);
    const double st_neg = spot * std::exp(drift - vol * z);
    sum_payoff += std::fmax(st_pos - strike, 0.0);
    sum_payoff += std::fmax(st_neg - strike, 0.0);
  }

  if (paths % 2 != 0) {
    const double z = normal.next();
    const double st = spot * std::exp(drift + vol * z);
    sum_payoff += std::fmax(st - strike, 0.0);
  }

  return discount * (sum_payoff / static_cast<double>(paths));
}

template <typename NormalSampler>
double mc_put_impl(
    double spot,
    double strike,
    double rate,
    double sigma,
    double maturity,
    std::size_t paths,
    NormalSampler& normal) {
  const double discount = std::exp(-rate * maturity);
  const double drift = (rate - 0.5 * sigma * sigma) * maturity;
  const double vol = sigma * std::sqrt(maturity);

  double sum_payoff = 0.0;
  const std::size_t pairs = paths / 2;

  for (std::size_t i = 0; i < pairs; ++i) {
    const double z = normal.next();
    const double st_pos = spot * std::exp(drift + vol * z);
    const double st_neg = spot * std::exp(drift - vol * z);
    sum_payoff += std::fmax(strike - st_pos, 0.0);
    sum_payoff += std::fmax(strike - st_neg, 0.0);
  }

  if (paths % 2 != 0) {
    const double z = normal.next();
    const double st = spot * std::exp(drift + vol * z);
    sum_payoff += std::fmax(strike - st, 0.0);
  }

  return discount * (sum_payoff / static_cast<double>(paths));
}

bool invalid_inputs(double spot, double strike, double rate, double sigma, double maturity) {
  if (!std::isfinite(spot) || !std::isfinite(strike) || !std::isfinite(rate) ||
      !std::isfinite(sigma) || !std::isfinite(maturity)) {
    return true;
  }
  return spot <= 0.0 || strike <= 0.0;
}

double deterministic_call(double spot, double strike, double rate, double maturity) {
  return std::fmax(spot - strike * std::exp(-rate * maturity), 0.0);
}

double deterministic_put(double spot, double strike, double rate, double maturity) {
  return std::fmax(strike * std::exp(-rate * maturity) - spot, 0.0);
}

}  // namespace

double mc_call_price(
    double spot,
    double strike,
    double rate,
    double sigma,
    double maturity,
    std::size_t paths,
    std::uint64_t seed) {
  fastad::StochasticWorkspace workspace(fastad::make_european_call_program());
  workspace.set_batch_size(1);
  workspace.set_input(0, &spot);
  workspace.set_input(1, &strike);
  workspace.set_input(2, &rate);
  workspace.set_input(3, &sigma);
  workspace.set_input(4, &maturity);
  workspace.run(fastad::StochasticRunConfig{paths, seed, 1, true});
  return workspace.output_values(0)[0];
}

double mc_put_price(
    double spot,
    double strike,
    double rate,
    double sigma,
    double maturity,
    std::size_t paths,
    std::uint64_t seed) {
  fastad::StochasticWorkspace workspace(fastad::make_european_put_program());
  workspace.set_batch_size(1);
  workspace.set_input(0, &spot);
  workspace.set_input(1, &strike);
  workspace.set_input(2, &rate);
  workspace.set_input(3, &sigma);
  workspace.set_input(4, &maturity);
  workspace.run(fastad::StochasticRunConfig{paths, seed, 1, true});
  return workspace.output_values(0)[0];
}

void mc_call_batch(
    const double* spot,
    const double* strike,
    const double* rate,
    const double* sigma,
    const double* maturity,
    double* out,
    std::size_t n,
    std::size_t paths_per_option,
    std::uint64_t seed) {
  fastad::StochasticWorkspace workspace(fastad::make_european_call_program());
  workspace.set_batch_size(n);
  workspace.set_input(0, spot);
  workspace.set_input(1, strike);
  workspace.set_input(2, rate);
  workspace.set_input(3, sigma);
  workspace.set_input(4, maturity);
  workspace.run(fastad::StochasticRunConfig{paths_per_option, seed, 1, true});
  std::copy(workspace.output_values(0), workspace.output_values(0) + n, out);
}

void mc_put_batch(
    const double* spot,
    const double* strike,
    const double* rate,
    const double* sigma,
    const double* maturity,
    double* out,
    std::size_t n,
    std::size_t paths_per_option,
    std::uint64_t seed) {
  fastad::StochasticWorkspace workspace(fastad::make_european_put_program());
  workspace.set_batch_size(n);
  workspace.set_input(0, spot);
  workspace.set_input(1, strike);
  workspace.set_input(2, rate);
  workspace.set_input(3, sigma);
  workspace.set_input(4, maturity);
  workspace.run(fastad::StochasticRunConfig{paths_per_option, seed, 1, true});
  std::copy(workspace.output_values(0), workspace.output_values(0) + n, out);
}

void mc_call_batch_abstraction_heavy(
    const double* spot,
    const double* strike,
    const double* rate,
    const double* sigma,
    const double* maturity,
    double* out,
    std::size_t n,
    std::size_t paths_per_option,
    std::uint64_t seed) {
  struct IPathTransform {
    virtual ~IPathTransform() = default;
    virtual double terminal(double s, double drift, double vol, double z) const = 0;
  };
  struct ExpTransform final : IPathTransform {
    double terminal(double s, double drift, double vol, double z) const override {
      return s * std::exp(drift + vol * z);
    }
  };
  struct IPayoff {
    virtual ~IPayoff() = default;
    virtual double eval(double st, double k) const = 0;
  };
  struct CallPayoff final : IPayoff {
    double eval(double st, double k) const override {
      return std::fmax(st - k, 0.0);
    }
  };

  std::mt19937_64 master(seed);
  std::uniform_int_distribution<std::uint64_t> seed_dist;

  for (std::size_t i = 0; i < n; ++i) {
    if (invalid_inputs(spot[i], strike[i], rate[i], sigma[i], maturity[i]) || paths_per_option == 0) {
      out[i] = std::numeric_limits<double>::quiet_NaN();
      continue;
    }
    if (maturity[i] <= 0.0) {
      out[i] = std::fmax(spot[i] - strike[i], 0.0);
      continue;
    }
    if (sigma[i] <= 0.0) {
      out[i] = deterministic_call(spot[i], strike[i], rate[i], maturity[i]);
      continue;
    }

    // Deliberately hostile to optimization:
    // - runtime polymorphism
    // - std::function indirection
    // - per-path heap allocation of temporary objects
    // - temporary vectors that force extra memory traffic
    std::unique_ptr<IPathTransform> transform = std::make_unique<ExpTransform>();
    std::unique_ptr<IPayoff> payoff = std::make_unique<CallPayoff>();
    std::function<double(double, double, double, double)> terminal =
        [&transform](double s, double drift, double vol, double z) {
          return transform->terminal(s, drift, vol, z);
        };
    std::function<double(double, double)> payoff_fn = [&payoff](double st, double k) {
      return payoff->eval(st, k);
    };

    const double discount = std::exp(-rate[i] * maturity[i]);
    const double drift = (rate[i] - 0.5 * sigma[i] * sigma[i]) * maturity[i];
    const double vol = sigma[i] * std::sqrt(maturity[i]);
    const std::uint64_t local_seed = seed_dist(master);
    std::mt19937_64 rng(local_seed);
    std::normal_distribution<double> standard_normal(0.0, 1.0);

    std::vector<double> payoffs;
    payoffs.reserve(paths_per_option);
    for (std::size_t p = 0; p < paths_per_option; ++p) {
      // Heap allocation per path to intentionally add overhead.
      auto z_box = std::make_unique<double>(standard_normal(rng));
      const double st = terminal(spot[i], drift, vol, *z_box);
      payoffs.push_back(payoff_fn(st, strike[i]));
    }

    double sum = 0.0;
    for (double v : payoffs) {
      sum += v;
    }
    out[i] = discount * (sum / static_cast<double>(paths_per_option));
  }
}

}  // namespace bs
