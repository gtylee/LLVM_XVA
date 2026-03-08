#include "rates/xva_exposure.hpp"

#include "aadc/aadc.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <thread>
#include <utility>

namespace rates {
namespace {

constexpr double kTolerance = 1e-10;
constexpr std::size_t kMinWorkPerThread = 8;

struct DiscountBondCoefficients {
  double a = 1.0;
  double b = 0.0;
  bool enabled = false;
};

struct FixedCouponTermCache {
  double amount = 0.0;
  DiscountBondCoefficients payment_discount;
};

struct FloatingCouponTermCache {
  double nominal = 0.0;
  double spread_accrual = 0.0;
  DiscountBondCoefficients start_discount;
  DiscountBondCoefficients end_discount;
};

struct SwapTimeCache {
  std::vector<FixedCouponTermCache> fixed_terms;
  std::vector<FloatingCouponTermCache> floating_terms;
};

struct PeriodValueCache {
  double fixed_amount = 0.0;
  double nominal = 0.0;
  double spread_accrual = 0.0;
  DiscountBondCoefficients fixed_payment_discount;
  DiscountBondCoefficients floating_end_discount;
  bool enabled = false;
};

DiscountBondCoefficients make_discount_bond_coefficients(
    const HullWhite& model, double time, double maturity) {
  if (maturity <= time + kTolerance) {
    return {};
  }
  return DiscountBondCoefficients{
      model.A(time, maturity),
      model.B(time, maturity),
      true,
  };
}

double discount_bond_from_coefficients(const DiscountBondCoefficients& coefficients, double short_rate) {
  if (!coefficients.enabled) {
    return 1.0;
  }
  return coefficients.a * std::exp(-coefficients.b * short_rate);
}

double discount_bond_at_state(const HullWhite& model, const ScenarioState& state, double maturity) {
  if (maturity <= state.time + kTolerance) {
    return 1.0;
  }
  return model.discount_bond(state.time, maturity, state.short_rate);
}

SwapTimeCache make_swap_time_cache(const HullWhite& model, const VanillaSwap& swap, double time) {
  if (swap.fixed_schedule()[0] != swap.floating_schedule()[0]) {
    throw std::runtime_error("HullWhiteSwapExposureEngine requires aligned fixed and floating schedules");
  }

  SwapTimeCache cache;
  cache.fixed_terms.reserve(swap.fixed_leg().size());
  cache.floating_terms.reserve(swap.floating_leg().size());

  for (const FixedCoupon& coupon : swap.fixed_leg()) {
    const double start_time = swap.ibor_index()->forward_curve()->time_from_reference(coupon.accrual_start);
    const double payment_time = swap.ibor_index()->forward_curve()->time_from_reference(coupon.payment_date);
    if (payment_time <= time + kTolerance) {
      continue;
    }
    if (start_time < time - kTolerance && payment_time > time + kTolerance) {
      throw std::runtime_error(
          "HullWhiteSwapExposureEngine requires exposure times aligned with coupon boundaries");
    }
    cache.fixed_terms.push_back(FixedCouponTermCache{
        coupon.amount(),
        make_discount_bond_coefficients(model, time, payment_time),
    });
  }

  for (const FloatingCoupon& coupon : swap.floating_leg()) {
    const double start_time = swap.ibor_index()->forward_curve()->time_from_reference(coupon.accrual_start);
    const double end_time = swap.ibor_index()->forward_curve()->time_from_reference(coupon.accrual_end);
    const double payment_time = swap.ibor_index()->forward_curve()->time_from_reference(coupon.payment_date);
    if (payment_time <= time + kTolerance) {
      continue;
    }
    if (start_time < time - kTolerance && end_time > time + kTolerance) {
      throw std::runtime_error(
          "HullWhiteSwapExposureEngine requires exposure times aligned with reset boundaries");
    }

    FloatingCouponTermCache term;
    term.nominal = coupon.nominal;
    term.spread_accrual = coupon.spread * coupon.accrual_factor;
    if (start_time > time + kTolerance) {
      term.start_discount = make_discount_bond_coefficients(model, time, start_time);
    }
    term.end_discount = make_discount_bond_coefficients(model, time, end_time);
    cache.floating_terms.push_back(std::move(term));
  }

  return cache;
}

double swap_npv_from_cache(const SwapTimeCache& cache, SwapType type, double short_rate) {
  double fixed_leg_value = 0.0;
  for (const FixedCouponTermCache& term : cache.fixed_terms) {
    fixed_leg_value += term.amount * discount_bond_from_coefficients(term.payment_discount, short_rate);
  }

  double floating_leg_value = 0.0;
  for (const FloatingCouponTermCache& term : cache.floating_terms) {
    const double start_discount = discount_bond_from_coefficients(term.start_discount, short_rate);
    const double end_discount = discount_bond_from_coefficients(term.end_discount, short_rate);
    floating_leg_value +=
        term.nominal * (start_discount - end_discount + term.spread_accrual * end_discount);
  }

  return type == SwapType::Payer ? floating_leg_value - fixed_leg_value : fixed_leg_value - floating_leg_value;
}

PeriodValueCache make_period_value_cache(
    const HullWhite& model, const VanillaSwap& swap, std::size_t period_index, double time) {
  PeriodValueCache cache;
  const FixedCoupon& fixed_coupon = swap.fixed_leg().at(period_index);
  const FloatingCoupon& floating_coupon = swap.floating_leg().at(period_index);
  const double fixed_payment_time =
      swap.ibor_index()->forward_curve()->time_from_reference(fixed_coupon.payment_date);
  const double floating_end_time =
      swap.ibor_index()->forward_curve()->time_from_reference(floating_coupon.accrual_end);

  if (fixed_payment_time <= time + kTolerance || floating_end_time <= time + kTolerance) {
    return cache;
  }

  cache.fixed_amount = fixed_coupon.amount();
  cache.nominal = floating_coupon.nominal;
  cache.spread_accrual = floating_coupon.spread * floating_coupon.accrual_factor;
  cache.fixed_payment_discount = make_discount_bond_coefficients(model, time, fixed_payment_time);
  cache.floating_end_discount = make_discount_bond_coefficients(model, time, floating_end_time);
  cache.enabled = true;
  return cache;
}

double period_present_value_from_cache(const PeriodValueCache& cache, SwapType type, double short_rate) {
  if (!cache.enabled) {
    return 0.0;
  }
  const double fixed_value = cache.fixed_amount * discount_bond_from_coefficients(cache.fixed_payment_discount, short_rate);
  const double end_discount = discount_bond_from_coefficients(cache.floating_end_discount, short_rate);
  const double floating_value = cache.nominal * (1.0 - end_discount + cache.spread_accrual * end_discount);
  return type == SwapType::Payer ? floating_value - fixed_value : fixed_value - floating_value;
}

std::pair<double, double> box_muller_pair(std::mt19937_64& rng) {
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  const double u1 = std::max(uniform(rng), std::numeric_limits<double>::min());
  const double u2 = uniform(rng);
  const double radius = std::sqrt(-2.0 * std::log(u1));
  const double angle = 2.0 * 3.14159265358979323846 * u2;
  return {radius * std::cos(angle), radius * std::sin(angle)};
}

double swap_npv_at_state(const HullWhite& model, const VanillaSwap& swap, const ScenarioState& state) {
  if (swap.fixed_schedule()[0] != swap.floating_schedule()[0]) {
    throw std::runtime_error("HullWhiteSwapExposureEngine requires aligned fixed and floating schedules");
  }

  double fixed_leg_value = 0.0;
  for (const FixedCoupon& coupon : swap.fixed_leg()) {
    const double start_time = swap.ibor_index()->forward_curve()->time_from_reference(coupon.accrual_start);
    const double payment_time = swap.ibor_index()->forward_curve()->time_from_reference(coupon.payment_date);
    if (payment_time <= state.time + kTolerance) {
      continue;
    }
    if (start_time < state.time - kTolerance && payment_time > state.time + kTolerance) {
      throw std::runtime_error(
          "HullWhiteSwapExposureEngine requires exposure times aligned with coupon boundaries");
    }
    fixed_leg_value += coupon.amount() * discount_bond_at_state(model, state, payment_time);
  }

  double floating_leg_value = 0.0;
  for (const FloatingCoupon& coupon : swap.floating_leg()) {
    const double start_time = swap.ibor_index()->forward_curve()->time_from_reference(coupon.accrual_start);
    const double end_time = swap.ibor_index()->forward_curve()->time_from_reference(coupon.accrual_end);
    const double payment_time = swap.ibor_index()->forward_curve()->time_from_reference(coupon.payment_date);
    if (payment_time <= state.time + kTolerance) {
      continue;
    }
    if (start_time < state.time - kTolerance && end_time > state.time + kTolerance) {
      throw std::runtime_error(
          "HullWhiteSwapExposureEngine requires exposure times aligned with reset boundaries");
    }

    const double start_discount =
        start_time <= state.time + kTolerance ? 1.0 : discount_bond_at_state(model, state, start_time);
    const double end_discount = discount_bond_at_state(model, state, end_time);
    floating_leg_value +=
        coupon.nominal * (start_discount - end_discount + coupon.spread * coupon.accrual_factor * end_discount);
  }

  return swap.type() == SwapType::Payer ? floating_leg_value - fixed_leg_value
                                        : fixed_leg_value - floating_leg_value;
}

std::vector<double> make_unique_sorted_times(std::vector<double> times) {
  for (double time : times) {
    if (time < -kTolerance) {
      throw std::runtime_error("Exposure times must be non-negative");
    }
  }
  times.push_back(0.0);
  std::sort(times.begin(), times.end());
  std::vector<double> unique_times;
  unique_times.reserve(times.size());
  for (double time : times) {
    if (unique_times.empty() || std::fabs(time - unique_times.back()) > kTolerance) {
      unique_times.push_back(std::max(time, 0.0));
    }
  }
  return unique_times;
}

std::size_t trade_offset(
    const ExposureCube& cube, std::size_t trade_index, std::size_t path_index, std::size_t time_index) {
  return (trade_index * cube.paths + path_index) * cube.times.size() + time_index;
}

std::size_t netting_offset(const ExposureCube& cube, std::size_t path_index, std::size_t time_index) {
  return path_index * cube.times.size() + time_index;
}

ExposureCube make_empty_cube(
    const NettingSet& netting_set, const std::vector<double>& times, std::size_t paths) {
  ExposureCube cube;
  cube.times = times;
  cube.paths = paths;
  cube.trade_ids.reserve(netting_set.trades().size());
  for (const NettingTrade& trade : netting_set.trades()) {
    cube.trade_ids.push_back(trade.id);
  }

  const std::size_t trade_count = netting_set.trades().size();
  const std::size_t time_count = cube.times.size();
  cube.trade_npvs.assign(trade_count * cube.paths * time_count, 0.0);
  cube.netting_npvs.assign(cube.paths * time_count, 0.0);
  cube.collateral_balances.assign(cube.paths * time_count, 0.0);
  cube.collateralized_npvs.assign(cube.paths * time_count, 0.0);
  return cube;
}

template <class Function>
void parallel_for_blocks(std::size_t item_count, Function&& function) {
  if (item_count == 0) {
    return;
  }
  const unsigned int hw_threads = std::thread::hardware_concurrency();
  const std::size_t available_threads =
      hw_threads == 0U ? 1U : static_cast<std::size_t>(hw_threads);
  const std::size_t block_count =
      std::min(item_count, std::max<std::size_t>(1, available_threads));
  if (block_count <= 1 || item_count < block_count * kMinWorkPerThread) {
    function(0, item_count);
    return;
  }

  std::vector<std::thread> threads;
  threads.reserve(block_count);
  std::size_t begin = 0;
  for (std::size_t block = 0; block < block_count; ++block) {
    const std::size_t remaining = item_count - begin;
    const std::size_t blocks_left = block_count - block;
    const std::size_t block_size = remaining / blocks_left;
    const std::size_t end = begin + block_size;
    threads.emplace_back([begin, end, &function]() { function(begin, end); });
    begin = end;
  }
  for (std::thread& thread : threads) {
    thread.join();
  }
}

std::vector<double> simulate_short_rates(
    const HullWhite& model, const std::vector<double>& times, const ExposureSimulationConfig& config) {
  if (config.paths == 0) {
    throw std::runtime_error("Exposure simulation requires paths > 0");
  }

  const std::size_t time_count = times.size();
  std::vector<double> short_rates(time_count * config.paths, 0.0);
  const bool zero_mean_reversion = std::fabs(model.mean_reversion()) < 1e-10;
  std::vector<double> phi_cache(time_count, 0.0);
  std::vector<double> state_decay_cache(time_count, 1.0);
  std::vector<double> state_step_stddev_cache(time_count, 0.0);
  for (std::size_t time_index = 0; time_index < time_count; ++time_index) {
    phi_cache[time_index] = model.phi(times[time_index]);
    if (time_index > 0) {
      const double dt = times[time_index] - times[time_index - 1];
      state_decay_cache[time_index] = zero_mean_reversion ? 1.0 : std::exp(-model.mean_reversion() * dt);
      state_step_stddev_cache[time_index] = model.state_step_stddev(dt);
    }
  }
  std::mt19937_64 rng(config.seed);
  const std::size_t pair_count = config.antithetic ? config.paths / 2 : 0;
  std::size_t next_path = 0;

  auto set_short_rate = [&](std::size_t time_index, std::size_t path_index, double state) {
    short_rates[time_index * config.paths + path_index] = state + phi_cache[time_index];
  };

  for (std::size_t pair = 0; pair < pair_count; ++pair) {
    double state_pos = 0.0;
    double state_neg = 0.0;
    set_short_rate(0, next_path, state_pos);
    set_short_rate(0, next_path + 1, state_neg);
    for (std::size_t time_index = 1; time_index < time_count; ++time_index) {
      const auto normals = box_muller_pair(rng);
      if (zero_mean_reversion) {
        const double dt = times[time_index] - times[time_index - 1];
        state_pos = state_pos + model.sigma() * std::sqrt(dt) * normals.first;
        state_neg = state_neg + model.sigma() * std::sqrt(dt) * (-normals.first);
      } else {
        state_pos = state_pos * state_decay_cache[time_index] + state_step_stddev_cache[time_index] * normals.first;
        state_neg = state_neg * state_decay_cache[time_index] + state_step_stddev_cache[time_index] * (-normals.first);
      }
      set_short_rate(time_index, next_path, state_pos);
      set_short_rate(time_index, next_path + 1, state_neg);
    }
    next_path += 2;
  }

  while (next_path < config.paths) {
    double state = 0.0;
    set_short_rate(0, next_path, state);
    for (std::size_t time_index = 1; time_index < time_count; ++time_index) {
      const auto normals = box_muller_pair(rng);
      if (zero_mean_reversion) {
        const double dt = times[time_index] - times[time_index - 1];
        state = state + model.sigma() * std::sqrt(dt) * normals.first;
      } else {
        state = state * state_decay_cache[time_index] + state_step_stddev_cache[time_index] * normals.first;
      }
      set_short_rate(time_index, next_path, state);
    }
    ++next_path;
  }

  return short_rates;
}

std::vector<double> make_default_time_grid(
    const HullWhite& model, const NettingSet& netting_set) {
  std::vector<double> times;
  for (const NettingTrade& trade : netting_set.trades()) {
    const auto append_schedule = [&](const Schedule& schedule) {
      for (const Date& date : schedule.dates()) {
        times.push_back(model.term_structure()->time_from_reference(date));
      }
    };
    append_schedule(trade.swap.fixed_schedule());
    append_schedule(trade.swap.floating_schedule());
  }
  return make_unique_sorted_times(std::move(times));
}

void apply_csa(ExposureCube& cube, const NettingSet& netting_set) {
  const std::size_t time_count = cube.time_count();
  parallel_for_blocks(cube.paths, [&](std::size_t begin_path, std::size_t end_path) {
    for (std::size_t path_index = begin_path; path_index < end_path; ++path_index) {
      if (!netting_set.csa_terms().has_value() || !netting_set.csa_terms()->enabled) {
        for (std::size_t time_index = 0; time_index < time_count; ++time_index) {
          const double netting_value = cube.netting_npvs[netting_offset(cube, path_index, time_index)];
          cube.collateralized_npvs[netting_offset(cube, path_index, time_index)] = netting_value;
        }
        continue;
      }

      const CsaTerms& csa_terms = *netting_set.csa_terms();
      CollateralState collateral_state{};
      for (std::size_t time_index = 0; time_index < time_count; ++time_index) {
        if (time_index % csa_terms.call_frequency_steps == 0) {
          const std::size_t call_index =
              time_index > csa_terms.margin_lag_steps ? time_index - csa_terms.margin_lag_steps : 0;
          collateral_state = update_collateral_state(
              collateral_state, cube.netting_npvs[netting_offset(cube, path_index, call_index)], csa_terms);
        }
        cube.collateral_balances[netting_offset(cube, path_index, time_index)] = collateral_state.balance;
        cube.collateralized_npvs[netting_offset(cube, path_index, time_index)] = collateralized_exposure(
            cube.netting_npvs[netting_offset(cube, path_index, time_index)], collateral_state);
      }
    }
  });
}

aad::Var discount_bond_var(const HullWhite& model, double time, double maturity, const aad::Var& short_rate) {
  if (maturity <= time + kTolerance) {
    return aad::constant(*short_rate.tape, 1.0);
  }
  const double a = model.A(time, maturity);
  const double b = model.B(time, maturity);
  return aad::constant(*short_rate.tape, a) * aad::exp(aad::constant(*short_rate.tape, -b) * short_rate);
}

fastad::DeterministicWorkspace make_workspace_for_trade_time(
    const HullWhite& model,
    const VanillaSwap& swap,
    double time,
    std::size_t batch_size) {
  aadc::AADCFunctions<double> kernel;
  kernel.startRecording();
  aadc::AADCArgument short_rate_arg;
  const aad::Var short_rate = kernel.input(0.0, "short_rate", &short_rate_arg);
  aad::Var fixed_leg = aad::constant(*short_rate.tape, 0.0);
  aad::Var floating_leg = aad::constant(*short_rate.tape, 0.0);

  if (swap.fixed_schedule()[0] != swap.floating_schedule()[0]) {
    throw std::runtime_error("HullWhiteAadcExposureSimulator requires aligned fixed and floating schedules");
  }

  for (const FixedCoupon& coupon : swap.fixed_leg()) {
    const double start_time = swap.ibor_index()->forward_curve()->time_from_reference(coupon.accrual_start);
    const double payment_time = swap.ibor_index()->forward_curve()->time_from_reference(coupon.payment_date);
    if (payment_time <= time + kTolerance) {
      continue;
    }
    if (start_time < time - kTolerance && payment_time > time + kTolerance) {
      throw std::runtime_error(
          "HullWhiteAadcExposureSimulator requires exposure times aligned with coupon boundaries");
    }
    fixed_leg = fixed_leg + aad::constant(*short_rate.tape, coupon.amount()) *
                                discount_bond_var(model, time, payment_time, short_rate);
  }

  for (const FloatingCoupon& coupon : swap.floating_leg()) {
    const double start_time = swap.ibor_index()->forward_curve()->time_from_reference(coupon.accrual_start);
    const double end_time = swap.ibor_index()->forward_curve()->time_from_reference(coupon.accrual_end);
    const double payment_time = swap.ibor_index()->forward_curve()->time_from_reference(coupon.payment_date);
    if (payment_time <= time + kTolerance) {
      continue;
    }
    if (start_time < time - kTolerance && end_time > time + kTolerance) {
      throw std::runtime_error(
          "HullWhiteAadcExposureSimulator requires exposure times aligned with reset boundaries");
    }

    const aad::Var start_discount =
        start_time <= time + kTolerance ? aad::constant(*short_rate.tape, 1.0)
                                        : discount_bond_var(model, time, start_time, short_rate);
    const aad::Var end_discount = discount_bond_var(model, time, end_time, short_rate);
    floating_leg =
        floating_leg +
        aad::constant(*short_rate.tape, coupon.nominal) *
            (start_discount - end_discount +
             aad::constant(*short_rate.tape, coupon.spread * coupon.accrual_factor) * end_discount);
  }

  const aad::Var npv =
      swap.type() == SwapType::Payer ? floating_leg - fixed_leg : fixed_leg - floating_leg;
  kernel.registerOutput(npv.mark_as_output("npv"));
  kernel.stopRecording();

  fastad::DeterministicWorkspace workspace(kernel.program());
  workspace.set_batch_size(batch_size);
  return workspace;
}

fastad::DeterministicWorkspace make_workspace_for_period_time(
    const HullWhite& model,
    const VanillaSwap& swap,
    double time,
    int period_index,
    std::size_t batch_size) {
  aadc::AADCFunctions<double> kernel;
  kernel.startRecording();
  aadc::AADCArgument short_rate_arg;
  const aad::Var short_rate = kernel.input(0.0, "short_rate", &short_rate_arg);
  aad::Var period_value = aad::constant(*short_rate.tape, 0.0);
  if (period_index >= 0) {
    const FixedCoupon& fixed_coupon = swap.fixed_leg().at(static_cast<std::size_t>(period_index));
    const FloatingCoupon& floating_coupon = swap.floating_leg().at(static_cast<std::size_t>(period_index));
    const double fixed_payment_time =
        swap.ibor_index()->forward_curve()->time_from_reference(fixed_coupon.payment_date);
    const double floating_end_time =
        swap.ibor_index()->forward_curve()->time_from_reference(floating_coupon.accrual_end);
    const aad::Var fixed_df = discount_bond_var(model, time, fixed_payment_time, short_rate);
    const aad::Var end_df = discount_bond_var(model, time, floating_end_time, short_rate);
    const aad::Var fixed_value = aad::constant(*short_rate.tape, fixed_coupon.amount()) * fixed_df;
    const aad::Var floating_value =
        aad::constant(*short_rate.tape, floating_coupon.nominal) *
        (aad::constant(*short_rate.tape, 1.0) - end_df +
         aad::constant(*short_rate.tape, floating_coupon.spread * floating_coupon.accrual_factor) * end_df);
    period_value =
        swap.type() == SwapType::Payer ? floating_value - fixed_value : fixed_value - floating_value;
  }
  kernel.registerOutput(period_value.mark_as_output("period_value"));
  kernel.stopRecording();

  fastad::DeterministicWorkspace workspace(kernel.program());
  workspace.set_batch_size(batch_size);
  return workspace;
}

}  // namespace

HullWhiteSwapExposureEngine::HullWhiteSwapExposureEngine(std::shared_ptr<const HullWhite> model)
    : model_(std::move(model)) {
  if (model_ == nullptr) {
    throw std::runtime_error("HullWhiteSwapExposureEngine requires a model");
  }
}

double HullWhiteSwapExposureEngine::npv(const VanillaSwap& swap, const ScenarioState& state) const {
  return swap_npv_at_state(*model_, swap, state);
}

const std::shared_ptr<const HullWhite>& HullWhiteSwapExposureEngine::model() const {
  return model_;
}

double ExposureCube::trade_npv(std::size_t trade_index, std::size_t path_index, std::size_t time_index) const {
  return trade_npvs.at(trade_offset(*this, trade_index, path_index, time_index));
}

double ExposureCube::netting_npv(std::size_t path_index, std::size_t time_index) const {
  return netting_npvs.at(netting_offset(*this, path_index, time_index));
}

double ExposureCube::collateral_balance(std::size_t path_index, std::size_t time_index) const {
  return collateral_balances.at(netting_offset(*this, path_index, time_index));
}

double ExposureCube::collateralized_npv(std::size_t path_index, std::size_t time_index) const {
  return collateralized_npvs.at(netting_offset(*this, path_index, time_index));
}

std::size_t ExposureCube::trade_count() const {
  return trade_ids.size();
}

std::size_t ExposureCube::time_count() const {
  return times.size();
}

HullWhiteExposureSimulator::HullWhiteExposureSimulator(std::shared_ptr<const HullWhite> model)
    : model_(std::move(model)) {
  if (model_ == nullptr) {
    throw std::runtime_error("HullWhiteExposureSimulator requires a model");
  }
}

ExposureCube HullWhiteExposureSimulator::simulate(
    const NettingSet& netting_set, const ExposureSimulationConfig& config) const {
  const std::vector<double> times =
      config.times.empty() ? default_time_grid(netting_set) : make_unique_sorted_times(config.times);
  ExposureCube cube = make_empty_cube(netting_set, times, config.paths);
  const std::vector<double> short_rates = simulate_short_rates(*model_, cube.times, config);
  std::vector<SwapTimeCache> trade_time_caches;
  trade_time_caches.reserve(cube.trade_count() * cube.time_count());
  for (const NettingTrade& trade : netting_set.trades()) {
    for (double time : cube.times) {
      trade_time_caches.push_back(make_swap_time_cache(*model_, trade.swap, time));
    }
  }

  parallel_for_blocks(cube.paths, [&](std::size_t begin_path, std::size_t end_path) {
    for (std::size_t path_index = begin_path; path_index < end_path; ++path_index) {
      for (std::size_t time_index = 0; time_index < cube.time_count(); ++time_index) {
        const double short_rate = short_rates[time_index * cube.paths + path_index];
        double netting_value = 0.0;
        for (std::size_t trade_index = 0; trade_index < cube.trade_count(); ++trade_index) {
          const SwapTimeCache& cache = trade_time_caches[trade_index * cube.time_count() + time_index];
          const double npv = swap_npv_from_cache(
              cache, netting_set.trades()[trade_index].swap.type(), short_rate);
          cube.trade_npvs[trade_offset(cube, trade_index, path_index, time_index)] = npv;
          netting_value += npv;
        }
        cube.netting_npvs[netting_offset(cube, path_index, time_index)] = netting_value;
      }
    }
  });

  apply_csa(cube, netting_set);
  return cube;
}

std::vector<double> HullWhiteExposureSimulator::default_time_grid(const NettingSet& netting_set) const {
  return make_default_time_grid(*model_, netting_set);
}

const std::shared_ptr<const HullWhite>& HullWhiteExposureSimulator::model() const {
  return model_;
}

HullWhiteAadcExposureSimulator::HullWhiteAadcExposureSimulator(std::shared_ptr<const HullWhite> model)
    : model_(std::move(model)) {
  if (model_ == nullptr) {
    throw std::runtime_error("HullWhiteAadcExposureSimulator requires a model");
  }
}

HullWhiteAadcExposureSimulator::PreparedKernels HullWhiteAadcExposureSimulator::prepare(
    const NettingSet& netting_set, const ExposureSimulationConfig& config) const {
  PreparedKernels prepared;
  prepared.times = config.times.empty() ? default_time_grid(netting_set) : make_unique_sorted_times(config.times);
  prepared.workspaces.reserve(netting_set.trades().size() * prepared.times.size());
  for (const NettingTrade& trade : netting_set.trades()) {
    for (double time : prepared.times) {
      prepared.workspaces.push_back(make_workspace_for_trade_time(*model_, trade.swap, time, config.paths));
    }
  }
  return prepared;
}

ExposureCube HullWhiteAadcExposureSimulator::simulate(
    const NettingSet& netting_set, const ExposureSimulationConfig& config) const {
  PreparedKernels prepared = prepare(netting_set, config);
  return simulate_prepared(netting_set, config, prepared);
}

ExposureCube HullWhiteAadcExposureSimulator::simulate_prepared(
    const NettingSet& netting_set,
    const ExposureSimulationConfig& config,
    PreparedKernels& prepared) const {
  ExposureCube cube = make_empty_cube(netting_set, prepared.times, config.paths);
  const std::vector<double> short_rates = simulate_short_rates(*model_, cube.times, config);
  const std::size_t time_count = cube.time_count();

  for (std::size_t trade_index = 0; trade_index < cube.trade_count(); ++trade_index) {
    for (std::size_t time_index = 0; time_index < time_count; ++time_index) {
      fastad::DeterministicWorkspace& workspace =
          prepared.workspaces[trade_index * time_count + time_index];
      workspace.set_input(0, short_rates.data() + time_index * cube.paths);
      workspace.forward();
      const double* npvs = workspace.output_values(0);
      for (std::size_t path_index = 0; path_index < cube.paths; ++path_index) {
        cube.trade_npvs[trade_offset(cube, trade_index, path_index, time_index)] = npvs[path_index];
        cube.netting_npvs[netting_offset(cube, path_index, time_index)] += npvs[path_index];
      }
    }
  }

  apply_csa(cube, netting_set);
  return cube;
}

std::vector<double> HullWhiteAadcExposureSimulator::default_time_grid(const NettingSet& netting_set) const {
  return make_default_time_grid(*model_, netting_set);
}

const std::shared_ptr<const HullWhite>& HullWhiteAadcExposureSimulator::model() const {
  return model_;
}

HullWhiteAmcExposureSimulator::HullWhiteAmcExposureSimulator(
    std::shared_ptr<const HullWhite> model, AmcSimulationConfig config)
    : model_(std::move(model)), config_(std::move(config)) {
  if (model_ == nullptr) {
    throw std::runtime_error("HullWhiteAmcExposureSimulator requires a model");
  }
}

ExposureCube HullWhiteAmcExposureSimulator::simulate(
    const NettingSet& netting_set, const ExposureSimulationConfig& config) const {
  const std::vector<double> times =
      config.times.empty() ? default_time_grid(netting_set) : make_unique_sorted_times(config.times);
  ExposureCube cube = make_empty_cube(netting_set, times, config.paths);

  AmcSimulationConfig amc_config = config_;
  amc_config.paths = config.paths;
  amc_config.seed = config.seed;
  amc_config.antithetic = config.antithetic;
  const AmcPaths paths = simulate_hull_white_amc_paths(*model_, cube.times, amc_config);
  std::vector<double> phi_cache(cube.time_count(), 0.0);
  for (std::size_t time_index = 0; time_index < cube.time_count(); ++time_index) {
    phi_cache[time_index] = model_->phi(cube.times[time_index]);
  }

  for (std::size_t trade_index = 0; trade_index < cube.trade_count(); ++trade_index) {
    const VanillaSwap& swap = netting_set.trades()[trade_index].swap;
    const std::vector<int> period_indices = period_index_by_time(swap, cube.times);
    std::vector<PeriodValueCache> period_caches(cube.time_count());
    for (std::size_t time_index = 0; time_index + 1 < cube.time_count(); ++time_index) {
      if (period_indices[time_index] >= 0) {
        period_caches[time_index] = make_period_value_cache(
            *model_, swap, static_cast<std::size_t>(period_indices[time_index]), cube.times[time_index]);
      }
    }
    std::vector<double> immediate_values(cube.time_count() * cube.paths, 0.0);
    for (std::size_t time_index = 0; time_index + 1 < cube.time_count(); ++time_index) {
      if (period_indices[time_index] < 0) {
        continue;
      }
      for (std::size_t path_index = 0; path_index < cube.paths; ++path_index) {
        const double short_rate = paths.states[time_index * cube.paths + path_index] + phi_cache[time_index];
        immediate_values[time_index * cube.paths + path_index] =
            period_present_value_from_cache(period_caches[time_index], swap.type(), short_rate);
      }
    }
    const std::vector<double> trade_values =
        estimate_amc_values(paths, immediate_values, amc_config.basis_order);
    for (std::size_t time_index = 0; time_index < cube.time_count(); ++time_index) {
      for (std::size_t path_index = 0; path_index < cube.paths; ++path_index) {
        const double npv = trade_values[time_index * cube.paths + path_index];
        cube.trade_npvs[trade_offset(cube, trade_index, path_index, time_index)] = npv;
        cube.netting_npvs[netting_offset(cube, path_index, time_index)] += npv;
      }
    }
  }

  apply_csa(cube, netting_set);
  return cube;
}

std::vector<double> HullWhiteAmcExposureSimulator::default_time_grid(const NettingSet& netting_set) const {
  return make_default_time_grid(*model_, netting_set);
}

const std::shared_ptr<const HullWhite>& HullWhiteAmcExposureSimulator::model() const {
  return model_;
}

const AmcSimulationConfig& HullWhiteAmcExposureSimulator::amc_config() const {
  return config_;
}

HullWhiteAadcAmcExposureSimulator::HullWhiteAadcAmcExposureSimulator(
    std::shared_ptr<const HullWhite> model, AmcSimulationConfig config)
    : model_(std::move(model)), config_(std::move(config)) {
  if (model_ == nullptr) {
    throw std::runtime_error("HullWhiteAadcAmcExposureSimulator requires a model");
  }
}

HullWhiteAadcAmcExposureSimulator::PreparedKernels HullWhiteAadcAmcExposureSimulator::prepare(
    const NettingSet& netting_set, const ExposureSimulationConfig& config) const {
  PreparedKernels prepared;
  prepared.times = config.times.empty() ? default_time_grid(netting_set) : make_unique_sorted_times(config.times);
  prepared.trade_period_indices.reserve(netting_set.trades().size());
  prepared.workspaces.reserve(netting_set.trades().size() * prepared.times.size());
  for (const NettingTrade& trade : netting_set.trades()) {
    const std::vector<int> period_indices = period_index_by_time(trade.swap, prepared.times);
    prepared.trade_period_indices.push_back(period_indices);
    for (std::size_t time_index = 0; time_index < prepared.times.size(); ++time_index) {
      prepared.workspaces.push_back(make_workspace_for_period_time(
          *model_, trade.swap, prepared.times[time_index], period_indices[time_index], config.paths));
    }
  }
  return prepared;
}

ExposureCube HullWhiteAadcAmcExposureSimulator::simulate(
    const NettingSet& netting_set, const ExposureSimulationConfig& config) const {
  PreparedKernels prepared = prepare(netting_set, config);
  return simulate_prepared(netting_set, config, prepared);
}

ExposureCube HullWhiteAadcAmcExposureSimulator::simulate_prepared(
    const NettingSet& netting_set,
    const ExposureSimulationConfig& config,
    PreparedKernels& prepared) const {
  ExposureCube cube = make_empty_cube(netting_set, prepared.times, config.paths);

  AmcSimulationConfig amc_config = config_;
  amc_config.paths = config.paths;
  amc_config.seed = config.seed;
  amc_config.antithetic = config.antithetic;
  const AmcPaths paths = simulate_hull_white_amc_paths(*model_, prepared.times, amc_config);

  std::vector<double> short_rates(cube.time_count() * cube.paths, 0.0);
  for (std::size_t time_index = 0; time_index < cube.time_count(); ++time_index) {
    const double phi = model_->phi(cube.times[time_index]);
    for (std::size_t path_index = 0; path_index < cube.paths; ++path_index) {
      short_rates[time_index * cube.paths + path_index] =
          paths.states[time_index * cube.paths + path_index] + phi;
    }
  }

  const std::size_t time_count = cube.time_count();
  for (std::size_t trade_index = 0; trade_index < cube.trade_count(); ++trade_index) {
    std::vector<double> immediate_values(time_count * cube.paths, 0.0);
    for (std::size_t time_index = 0; time_index < time_count; ++time_index) {
      fastad::DeterministicWorkspace& workspace =
          prepared.workspaces[trade_index * time_count + time_index];
      workspace.set_input(0, short_rates.data() + time_index * cube.paths);
      workspace.forward();
      const double* period_values = workspace.output_values(0);
      for (std::size_t path_index = 0; path_index < cube.paths; ++path_index) {
        immediate_values[time_index * cube.paths + path_index] = period_values[path_index];
      }
    }

    const std::vector<double> trade_values =
        estimate_amc_values(paths, immediate_values, amc_config.basis_order);
    for (std::size_t time_index = 0; time_index < time_count; ++time_index) {
      for (std::size_t path_index = 0; path_index < cube.paths; ++path_index) {
        const double npv = trade_values[time_index * cube.paths + path_index];
        cube.trade_npvs[trade_offset(cube, trade_index, path_index, time_index)] = npv;
        cube.netting_npvs[netting_offset(cube, path_index, time_index)] += npv;
      }
    }
  }

  apply_csa(cube, netting_set);
  return cube;
}

std::vector<double> HullWhiteAadcAmcExposureSimulator::default_time_grid(const NettingSet& netting_set) const {
  return make_default_time_grid(*model_, netting_set);
}

const std::shared_ptr<const HullWhite>& HullWhiteAadcAmcExposureSimulator::model() const {
  return model_;
}

const AmcSimulationConfig& HullWhiteAadcAmcExposureSimulator::amc_config() const {
  return config_;
}

}  // namespace rates
