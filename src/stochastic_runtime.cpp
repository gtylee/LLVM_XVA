#include "stochastic_runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace fastad {
namespace {

constexpr double kTwoPi = 6.283185307179586476925286766559;
constexpr double kInv2Pow64 = 5.4210108624275221700372640043497e-20;

inline std::uint64_t rotl(std::uint64_t x, int k) {
  return (x << k) | (x >> (64 - k));
}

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

struct InputView {
  double spot = 0.0;
  double strike = 0.0;
  double rate = 0.0;
  double sigma = 0.0;
  double maturity = 0.0;
  double barrier = 0.0;
};

bool invalid_inputs(const InputView& in) {
  if (!std::isfinite(in.spot) || !std::isfinite(in.strike) || !std::isfinite(in.rate) ||
      !std::isfinite(in.sigma) || !std::isfinite(in.maturity)) {
    return true;
  }
  return in.spot <= 0.0 || in.strike <= 0.0;
}

double intrinsic_payoff(StochasticPayoffKind payoff_kind, double terminal, double strike, bool knocked_out) {
  if (knocked_out) {
    return 0.0;
  }
  switch (payoff_kind) {
    case StochasticPayoffKind::EuropeanCall:
    case StochasticPayoffKind::ArithmeticAsianCall:
    case StochasticPayoffKind::UpAndOutCall:
      return std::fmax(terminal - strike, 0.0);
    case StochasticPayoffKind::EuropeanPut:
      return std::fmax(strike - terminal, 0.0);
  }
  return 0.0;
}

InputView load_input_view(
    const StochasticKernelProgram& program,
    const std::vector<double>& values,
    std::size_t batch_size,
    std::size_t batch_index) {
  InputView in;
  for (std::size_t slot = 0; slot < program.inputs.size(); ++slot) {
    const double value = values[slot * batch_size + batch_index];
    switch (program.inputs[slot].role) {
      case StochasticInputRole::Spot:
        in.spot = value;
        break;
      case StochasticInputRole::Strike:
        in.strike = value;
        break;
      case StochasticInputRole::Rate:
        in.rate = value;
        break;
      case StochasticInputRole::Sigma:
        in.sigma = value;
        break;
      case StochasticInputRole::Maturity:
        in.maturity = value;
        break;
      case StochasticInputRole::Barrier:
        in.barrier = value;
        break;
    }
  }
  if (program.has_fixed_barrier) {
    in.barrier = program.fixed_barrier;
  }
  return in;
}

double deterministic_discounted_payoff(
    const StochasticKernelProgram& program, const InputView& in, std::size_t steps) {
  if (in.maturity <= 0.0) {
    const bool knocked_out = program.payoff_kind == StochasticPayoffKind::UpAndOutCall &&
                             in.barrier > 0.0 && in.spot >= in.barrier;
    return intrinsic_payoff(program.payoff_kind, in.spot, in.strike, knocked_out);
  }

  const double dt = in.maturity / static_cast<double>(steps);
  double spot_t = in.spot;
  double running_sum = 0.0;
  bool knocked_out =
      program.payoff_kind == StochasticPayoffKind::UpAndOutCall && in.barrier > 0.0 && spot_t >= in.barrier;
  for (std::size_t step = 0; step < steps; ++step) {
    spot_t *= std::exp(in.rate * dt);
    running_sum += spot_t;
    if (program.payoff_kind == StochasticPayoffKind::UpAndOutCall && in.barrier > 0.0 &&
        spot_t >= in.barrier) {
      knocked_out = true;
    }
  }
  const double terminal = program.payoff_kind == StochasticPayoffKind::ArithmeticAsianCall
                              ? (running_sum / static_cast<double>(steps))
                              : spot_t;
  return std::exp(-in.rate * in.maturity) *
         intrinsic_payoff(program.payoff_kind, terminal, in.strike, knocked_out);
}

double simulate_path_payoff(
    const StochasticKernelProgram& program,
    const InputView& in,
    std::size_t steps,
    BoxMullerNormal& normal) {
  const double dt = in.maturity / static_cast<double>(steps);
  const double drift = (in.rate - 0.5 * in.sigma * in.sigma) * dt;
  const double vol = in.sigma * std::sqrt(dt);
  double spot_t = in.spot;
  double running_sum = 0.0;
  bool knocked_out =
      program.payoff_kind == StochasticPayoffKind::UpAndOutCall && in.barrier > 0.0 && spot_t >= in.barrier;
  for (std::size_t step = 0; step < steps; ++step) {
    const double z = normal.next();
    spot_t *= std::exp(drift + vol * z);
    running_sum += spot_t;
    if (program.payoff_kind == StochasticPayoffKind::UpAndOutCall && in.barrier > 0.0 &&
        spot_t >= in.barrier) {
      knocked_out = true;
    }
  }
  const double terminal = program.payoff_kind == StochasticPayoffKind::ArithmeticAsianCall
                              ? (running_sum / static_cast<double>(steps))
                              : spot_t;
  return std::exp(-in.rate * in.maturity) *
         intrinsic_payoff(program.payoff_kind, terminal, in.strike, knocked_out);
}

std::pair<double, double> simulate_antithetic_pair_payoff(
    const StochasticKernelProgram& program,
    const InputView& in,
    std::size_t steps,
    BoxMullerNormal& normal) {
  const double dt = in.maturity / static_cast<double>(steps);
  const double drift = (in.rate - 0.5 * in.sigma * in.sigma) * dt;
  const double vol = in.sigma * std::sqrt(dt);
  double spot_pos = in.spot;
  double spot_neg = in.spot;
  double running_sum_pos = 0.0;
  double running_sum_neg = 0.0;
  bool knocked_out_pos =
      program.payoff_kind == StochasticPayoffKind::UpAndOutCall && in.barrier > 0.0 && spot_pos >= in.barrier;
  bool knocked_out_neg =
      program.payoff_kind == StochasticPayoffKind::UpAndOutCall && in.barrier > 0.0 && spot_neg >= in.barrier;

  for (std::size_t step = 0; step < steps; ++step) {
    const double z = normal.next();
    spot_pos *= std::exp(drift + vol * z);
    spot_neg *= std::exp(drift - vol * z);
    running_sum_pos += spot_pos;
    running_sum_neg += spot_neg;
    if (program.payoff_kind == StochasticPayoffKind::UpAndOutCall && in.barrier > 0.0) {
      if (spot_pos >= in.barrier) {
        knocked_out_pos = true;
      }
      if (spot_neg >= in.barrier) {
        knocked_out_neg = true;
      }
    }
  }

  const double terminal_pos = program.payoff_kind == StochasticPayoffKind::ArithmeticAsianCall
                                  ? (running_sum_pos / static_cast<double>(steps))
                                  : spot_pos;
  const double terminal_neg = program.payoff_kind == StochasticPayoffKind::ArithmeticAsianCall
                                  ? (running_sum_neg / static_cast<double>(steps))
                                  : spot_neg;
  const double discount = std::exp(-in.rate * in.maturity);
  return {
      discount * intrinsic_payoff(program.payoff_kind, terminal_pos, in.strike, knocked_out_pos),
      discount * intrinsic_payoff(program.payoff_kind, terminal_neg, in.strike, knocked_out_neg),
  };
}

std::uint64_t hash_double(double value) {
  std::uint64_t bits = 0;
  std::memcpy(&bits, &value, sizeof(double));
  return bits;
}

std::uint64_t mix_seed(std::uint64_t seed, const InputView& in) {
  std::uint64_t mixed = seed;
  const std::uint64_t components[] = {
      hash_double(in.spot),
      hash_double(in.strike),
      hash_double(in.rate),
      hash_double(in.sigma),
      hash_double(in.maturity),
      hash_double(in.barrier),
  };
  for (std::uint64_t component : components) {
    SplitMix64 mixer(mixed ^ component);
    mixed = mixer.next();
  }
  return mixed;
}

}  // namespace

StochasticWorkspace::StochasticWorkspace(StochasticKernelProgram program) {
  load_program(std::move(program));
}

void StochasticWorkspace::load_program(StochasticKernelProgram program) {
  if (program.inputs.empty() || program.outputs.empty()) {
    throw std::runtime_error("StochasticWorkspace requires inputs and outputs");
  }
  program_ = std::move(program);
  if (batch_size_ > 0) {
    input_values_.assign(program_.inputs.size() * batch_size_, 0.0);
    output_values_.assign(program_.outputs.size() * batch_size_, 0.0);
  }
}

void StochasticWorkspace::set_batch_size(std::size_t batch_size) {
  batch_size_ = batch_size;
  input_values_.assign(program_.inputs.size() * batch_size_, 0.0);
  output_values_.assign(program_.outputs.size() * batch_size_, 0.0);
}

void StochasticWorkspace::set_simd_mode(StochasticSimdMode mode) {
  simd_mode_ = mode;
}

StochasticSimdMode StochasticWorkspace::simd_mode() const {
  return simd_mode_;
}

std::size_t StochasticWorkspace::input_count() const {
  return program_.inputs.size();
}

std::size_t StochasticWorkspace::output_count() const {
  return program_.outputs.size();
}

std::size_t StochasticWorkspace::input_offset(std::size_t slot, std::size_t batch_index) const {
  return slot * batch_size_ + batch_index;
}

std::size_t StochasticWorkspace::output_offset(std::size_t slot, std::size_t batch_index) const {
  return slot * batch_size_ + batch_index;
}

void StochasticWorkspace::set_input(std::size_t input_slot, const double* values) {
  if (batch_size_ == 0) {
    throw std::runtime_error("StochasticWorkspace requires batch_size > 0");
  }
  if (input_slot >= program_.inputs.size()) {
    throw std::runtime_error("StochasticWorkspace input slot out of range");
  }
  double* dst = &input_values_[input_offset(input_slot, 0)];
  std::copy(values, values + batch_size_, dst);
}

void StochasticWorkspace::set_input(std::size_t input_slot, double value) {
  if (batch_size_ == 0) {
    throw std::runtime_error("StochasticWorkspace requires batch_size > 0");
  }
  if (input_slot >= program_.inputs.size()) {
    throw std::runtime_error("StochasticWorkspace input slot out of range");
  }
  double* dst = &input_values_[input_offset(input_slot, 0)];
  std::fill(dst, dst + batch_size_, value);
}

const double* StochasticWorkspace::input_values(std::size_t input_slot) const {
  if (input_slot >= program_.inputs.size()) {
    throw std::runtime_error("StochasticWorkspace input slot out of range");
  }
  return &input_values_[input_offset(input_slot, 0)];
}

const double* StochasticWorkspace::output_values(std::size_t output_slot) const {
  if (output_slot >= program_.outputs.size()) {
    throw std::runtime_error("StochasticWorkspace output slot out of range");
  }
  return &output_values_[output_offset(output_slot, 0)];
}

void StochasticWorkspace::run(const StochasticRunConfig& config) {
  if (batch_size_ == 0) {
    throw std::runtime_error("StochasticWorkspace requires batch_size > 0");
  }
  if (config.paths_per_instance == 0) {
    throw std::runtime_error("StochasticWorkspace requires paths_per_instance > 0");
  }

  const std::size_t steps = config.steps > 0 ? config.steps : std::max<std::size_t>(program_.default_steps, 1);
  const bool legacy_rng = config.legacy_batch_rng && program_.legacy_batch_rng;
  Xoshiro256StarStar shared_rng(config.seed);
  BoxMullerNormal shared_normal(shared_rng);

  for (std::size_t batch_index = 0; batch_index < batch_size_; ++batch_index) {
    const InputView in = load_input_view(program_, input_values_, batch_size_, batch_index);
    if (invalid_inputs(in)) {
      for (std::size_t output_slot = 0; output_slot < program_.outputs.size(); ++output_slot) {
        output_values_[output_offset(output_slot, batch_index)] = std::numeric_limits<double>::quiet_NaN();
      }
      continue;
    }

    if (in.sigma <= 0.0 || in.maturity <= 0.0) {
      const double deterministic = deterministic_discounted_payoff(program_, in, steps);
      for (std::size_t output_slot = 0; output_slot < program_.outputs.size(); ++output_slot) {
        output_values_[output_offset(output_slot, batch_index)] =
            program_.outputs[output_slot].kind == StochasticOutputKind::Price ? deterministic : 0.0;
      }
      continue;
    }

    Xoshiro256StarStar local_rng(config.seed);
    if (!legacy_rng) {
      local_rng = Xoshiro256StarStar(mix_seed(config.seed, in));
    }
    BoxMullerNormal local_normal(local_rng);
    BoxMullerNormal& normal = legacy_rng ? shared_normal : local_normal;

    double sum = 0.0;
    double sum_sq = 0.0;
    const std::size_t pair_count = program_.use_antithetic ? (config.paths_per_instance / 2) : 0;
    std::size_t paths_done = 0;

    for (std::size_t pair = 0; pair < pair_count; ++pair) {
      const std::pair<double, double> payoffs = simulate_antithetic_pair_payoff(program_, in, steps, normal);
      const double payoff_pos = payoffs.first;
      const double payoff_neg = payoffs.second;
      sum += payoff_pos + payoff_neg;
      sum_sq += payoff_pos * payoff_pos + payoff_neg * payoff_neg;
      paths_done += 2;
    }
    while (paths_done < config.paths_per_instance) {
      const double payoff = simulate_path_payoff(program_, in, steps, normal);
      sum += payoff;
      sum_sq += payoff * payoff;
      ++paths_done;
    }

    const double path_count = static_cast<double>(config.paths_per_instance);
    const double mean = sum / path_count;
    const double variance = std::max(0.0, (sum_sq / path_count) - mean * mean);
    const double stderr = std::sqrt(variance / path_count);

    for (std::size_t output_slot = 0; output_slot < program_.outputs.size(); ++output_slot) {
      output_values_[output_offset(output_slot, batch_index)] =
          program_.outputs[output_slot].kind == StochasticOutputKind::Price ? mean : stderr;
    }
  }
}

StochasticStats StochasticWorkspace::stats() const {
  return StochasticStats{
      program_.inputs.size(),
      program_.outputs.size(),
      batch_size_,
      (input_values_.size() + output_values_.size()) * sizeof(double),
  };
}

const StochasticKernelProgram& StochasticWorkspace::program() const {
  return program_;
}

StochasticKernelProgram make_european_call_program() {
  return StochasticKernelProgram{
      {
          {"spot", StochasticInputRole::Spot},
          {"strike", StochasticInputRole::Strike},
          {"rate", StochasticInputRole::Rate},
          {"sigma", StochasticInputRole::Sigma},
          {"maturity", StochasticInputRole::Maturity},
      },
      {{"price", StochasticOutputKind::Price}},
      StochasticPayoffKind::EuropeanCall,
      1,
      true,
      true,
      false,
      0.0};
}

StochasticKernelProgram make_european_put_program() {
  StochasticKernelProgram program = make_european_call_program();
  program.payoff_kind = StochasticPayoffKind::EuropeanPut;
  return program;
}

StochasticKernelProgram make_arithmetic_asian_call_program(std::size_t default_steps) {
  StochasticKernelProgram program = make_european_call_program();
  program.payoff_kind = StochasticPayoffKind::ArithmeticAsianCall;
  program.default_steps = std::max<std::size_t>(default_steps, 1);
  return program;
}

StochasticKernelProgram make_up_and_out_call_program(std::size_t default_steps, double barrier) {
  StochasticKernelProgram program = make_european_call_program();
  program.payoff_kind = StochasticPayoffKind::UpAndOutCall;
  program.default_steps = std::max<std::size_t>(default_steps, 1);
  program.has_fixed_barrier = true;
  program.fixed_barrier = barrier;
  return program;
}

}  // namespace fastad
