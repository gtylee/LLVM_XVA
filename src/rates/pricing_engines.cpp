#include "rates/pricing_engines.hpp"

#include "aadc/aadc.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <numeric>
#include <utility>
#include <vector>

namespace rates {
namespace {

struct FixedLegTerm {
  double payment_time = 0.0;
  double coefficient = 0.0;
};

std::vector<FixedLegTerm> fixed_leg_terms(const VanillaSwap& swap, double effective_fixed_rate) {
  std::vector<FixedLegTerm> terms;
  const std::vector<FixedCoupon>& leg = swap.fixed_leg();
  terms.reserve(leg.size());
  for (std::size_t i = 0; i < leg.size(); ++i) {
    double coefficient = effective_fixed_rate * leg[i].accrual_factor;
    if (i + 1 == leg.size()) {
      coefficient += 1.0;
    }
    terms.push_back(FixedLegTerm{
        swap.ibor_index()->forward_curve()->time_from_reference(leg[i].payment_date),
        coefficient,
    });
  }
  return terms;
}

double payer_swap_value_at_exercise(
    const HullWhite& model, double exercise_time, double short_rate, const VanillaSwap& swap) {
  if (swap.floating_schedule()[0] != swap.fixed_schedule()[0]) {
    throw std::runtime_error("Hull-White engines require spot-starting swaps in this first version");
  }

  const double effective_fixed_rate = swap.fixed_rate() - swap.spread();
  const std::vector<FixedLegTerm> terms = fixed_leg_terms(swap, effective_fixed_rate);
  double sum = 0.0;
  for (const FixedLegTerm& term : terms) {
    sum += term.coefficient * model.discount_bond(exercise_time, term.payment_time, short_rate);
  }
  return swap.nominal() * (1.0 - sum);
}

double receiver_swap_value_at_exercise(
    const HullWhite& model, double exercise_time, double short_rate, const VanillaSwap& swap) {
  return -payer_swap_value_at_exercise(model, exercise_time, short_rate, swap);
}

double swap_value_at_exercise(
    const HullWhite& model, double exercise_time, double short_rate, const VanillaSwap& swap) {
  if (swap.type() == SwapType::Payer) {
    return payer_swap_value_at_exercise(model, exercise_time, short_rate, swap);
  }
  return receiver_swap_value_at_exercise(model, exercise_time, short_rate, swap);
}

double jamshidian_root(const HullWhite& model, double exercise_time, const VanillaSwap& swap) {
  auto objective = [&](double short_rate) {
    return payer_swap_value_at_exercise(model, exercise_time, short_rate, swap);
  };

  double left = -2.0;
  double right = 2.0;
  double f_left = objective(left);
  int expansions = 0;
  while (f_left * objective(right) > 0.0 && expansions < 20) {
    left -= 1.0;
    right += 1.0;
    f_left = objective(left);
    ++expansions;
  }
  if (f_left * objective(right) > 0.0) {
    throw std::runtime_error("Failed to bracket Jamshidian root");
  }

  for (int i = 0; i < 100; ++i) {
    const double mid = 0.5 * (left + right);
    const double f_mid = objective(mid);
    if (std::fabs(f_mid) < 1e-14) {
      return mid;
    }
    if (f_left * f_mid <= 0.0) {
      right = mid;
    } else {
      left = mid;
      f_left = f_mid;
    }
  }
  return 0.5 * (left + right);
}

std::pair<double, double> box_muller_pair(std::mt19937_64& rng) {
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  const double u1 = std::max(uniform(rng), std::numeric_limits<double>::min());
  const double u2 = uniform(rng);
  const double radius = std::sqrt(-2.0 * std::log(u1));
  const double angle = 2.0 * 3.14159265358979323846 * u2;
  return {radius * std::cos(angle), radius * std::sin(angle)};
}

double discounted_swaption_payoff_from_state(
    const HullWhite& model, const Swaption& swaption, double state, double discount) {
  const double exercise_time =
      model.term_structure()->time_from_reference(swaption.exercise().exercise_date);
  const double short_rate_at_exercise = state + model.phi(exercise_time);
  const double payoff = std::max(
      swap_value_at_exercise(model, exercise_time, short_rate_at_exercise, swaption.underlying_swap()), 0.0);
  return discount * payoff;
}

std::vector<Date> amc_dates_for_swap(const VanillaSwap& swap, const AmcSimulationConfig& config) {
  std::vector<Date> dates = config.dates.empty() ? default_amc_dates(swap) : config.dates;
  std::sort(dates.begin(), dates.end());
  dates.erase(std::unique(dates.begin(), dates.end()), dates.end());
  if (dates.empty()) {
    throw std::runtime_error("AMC engine requires a non-empty date grid");
  }
  return dates;
}

void validate_amc_swap(const VanillaSwap& swap) {
  if (swap.fixed_schedule().size() != swap.floating_schedule().size()) {
    throw std::runtime_error("AMC swap engine requires aligned fixed and floating schedules");
  }
  for (std::size_t i = 0; i < swap.fixed_schedule().size(); ++i) {
    if (swap.fixed_schedule()[i] != swap.floating_schedule()[i]) {
      throw std::runtime_error("AMC swap engine requires identical fixed and floating schedules");
    }
  }
}

double period_present_value(
    const HullWhite& model,
    const VanillaSwap& swap,
    std::size_t period_index,
    double time,
    double short_rate) {
  const FixedCoupon& fixed_coupon = swap.fixed_leg().at(period_index);
  const FloatingCoupon& floating_coupon = swap.floating_leg().at(period_index);
  const double fixed_df = model.discount_bond(
      time,
      swap.ibor_index()->forward_curve()->time_from_reference(fixed_coupon.payment_date),
      short_rate);
  const double end_df = model.discount_bond(
      time,
      swap.ibor_index()->forward_curve()->time_from_reference(floating_coupon.accrual_end),
      short_rate);
  const double fixed_value = fixed_coupon.amount() * fixed_df;
  const double floating_value =
      floating_coupon.nominal *
      (1.0 - end_df + floating_coupon.spread * floating_coupon.accrual_factor * end_df);
  return swap.type() == SwapType::Payer ? floating_value - fixed_value : fixed_value - floating_value;
}

aad::Var discount_bond_var(
    const HullWhite& model,
    double time,
    double maturity,
    const aad::Var& short_rate) {
  if (maturity <= time) {
    return aad::constant(*short_rate.tape, 1.0);
  }
  const double a = model.A(time, maturity);
  const double b = model.B(time, maturity);
  return aad::constant(*short_rate.tape, a) * aad::exp(aad::constant(*short_rate.tape, -b) * short_rate);
}

fastad::DeterministicWorkspace make_workspace_for_period(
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

double amc_estimate_from_paths(
    const AmcPaths& paths,
    const std::vector<double>& immediate_values,
    int basis_order) {
  const std::size_t time_count = paths.times.size();
  const std::size_t path_count = paths.paths;
  std::vector<double> next_values(path_count, 0.0);
  std::vector<double> current_values(path_count, 0.0);
  std::vector<double> regression_targets(path_count, 0.0);
  std::vector<double> state_slice(path_count, 0.0);

  for (std::size_t time_index = time_count - 1; time_index-- > 0;) {
    for (std::size_t path_index = 0; path_index < path_count; ++path_index) {
      regression_targets[path_index] =
          paths.step_discounts[time_index * path_count + path_index] * next_values[path_index];
      state_slice[path_index] = paths.states[time_index * path_count + path_index];
    }
    const AmcRegressionModel model =
        fit_amc_regression(state_slice.data(), regression_targets.data(), path_count, basis_order);
    for (std::size_t path_index = 0; path_index < path_count; ++path_index) {
      current_values[path_index] =
          immediate_values[time_index * path_count + path_index] +
          evaluate_amc_regression(model, state_slice[path_index]);
    }
    next_values.swap(current_values);
  }

  return std::accumulate(next_values.begin(), next_values.end(), 0.0) / static_cast<double>(path_count);
}

double discounted_swaption_payoff_path(
    const HullWhite& model, const Swaption& swaption, std::size_t time_steps, std::mt19937_64& rng) {
  const double exercise_time =
      model.term_structure()->time_from_reference(swaption.exercise().exercise_date);
  if (exercise_time <= 0.0) {
    return std::max(swap_value_at_exercise(model, 0.0, model.phi(0.0), swaption.underlying_swap()), 0.0);
  }

  const double dt = exercise_time / static_cast<double>(time_steps);
  double state = 0.0;
  double discount = 1.0;
  for (std::size_t step = 0; step < time_steps; ++step) {
    const auto normals = box_muller_pair(rng);
    const double z = normals.first;
    const double t_mid = (static_cast<double>(step) + 0.5) * dt;
    const double short_rate = state + model.phi(t_mid);
    discount *= std::exp(-short_rate * dt);
    state = model.evolve_state(state, dt, z);
  }
  return discounted_swaption_payoff_from_state(model, swaption, state, discount);
}

std::pair<double, double> discounted_swaption_payoff_antithetic_pair(
    const HullWhite& model, const Swaption& swaption, std::size_t time_steps, std::mt19937_64& rng) {
  const double exercise_time =
      model.term_structure()->time_from_reference(swaption.exercise().exercise_date);
  if (exercise_time <= 0.0) {
    const double value = std::max(swap_value_at_exercise(model, 0.0, model.phi(0.0), swaption.underlying_swap()), 0.0);
    return {value, value};
  }

  const double dt = exercise_time / static_cast<double>(time_steps);
  double state_pos = 0.0;
  double state_neg = 0.0;
  double discount_pos = 1.0;
  double discount_neg = 1.0;
  for (std::size_t step = 0; step < time_steps; ++step) {
    const auto normals = box_muller_pair(rng);
    const double z = normals.first;
    const double t_mid = (static_cast<double>(step) + 0.5) * dt;
    discount_pos *= std::exp(-(state_pos + model.phi(t_mid)) * dt);
    discount_neg *= std::exp(-(state_neg + model.phi(t_mid)) * dt);
    state_pos = model.evolve_state(state_pos, dt, z);
    state_neg = model.evolve_state(state_neg, dt, -z);
  }
  return {
      discounted_swaption_payoff_from_state(model, swaption, state_pos, discount_pos),
      discounted_swaption_payoff_from_state(model, swaption, state_neg, discount_neg),
  };
}

}  // namespace

DiscountingSwapEngine::DiscountingSwapEngine(YieldTermStructureHandle discount_curve)
    : discount_curve_(std::move(discount_curve)) {
  if (discount_curve_ == nullptr) {
    throw std::runtime_error("DiscountingSwapEngine requires a discount curve");
  }
}

SwapResults DiscountingSwapEngine::calculate(const VanillaSwap& swap) const {
  SwapResults result;
  for (const FixedCoupon& coupon : swap.fixed_leg()) {
    const double df = discount_curve_->discount(coupon.payment_date);
    result.fixed_leg_npv += coupon.amount() * df;
    result.annuity += coupon.nominal * coupon.accrual_factor * df;
  }

  for (const FloatingCoupon& coupon : swap.floating_leg()) {
    const double forward = swap.ibor_index()->forward_rate(coupon.accrual_start, coupon.accrual_end);
    const double amount = coupon.nominal * (forward + coupon.spread) * coupon.accrual_factor;
    result.floating_leg_npv += amount * discount_curve_->discount(coupon.payment_date);
  }

  result.fair_rate =
      result.annuity > 0.0
          ? result.floating_leg_npv / result.annuity - swap.spread()
          : std::numeric_limits<double>::quiet_NaN();

  result.npv = swap.type() == SwapType::Payer ? result.floating_leg_npv - result.fixed_leg_npv
                                              : result.fixed_leg_npv - result.floating_leg_npv;
  return result;
}

HullWhiteAmcSwapEngine::HullWhiteAmcSwapEngine(
    std::shared_ptr<const HullWhite> model,
    AmcSimulationConfig config)
    : model_(std::move(model)), config_(std::move(config)) {
  if (model_ == nullptr || config_.paths == 0 || config_.basis_order < 0) {
    throw std::runtime_error("HullWhiteAmcSwapEngine requires model, paths, and non-negative basis order");
  }
}

SwapResults HullWhiteAmcSwapEngine::calculate(const VanillaSwap& swap) const {
  validate_amc_swap(swap);
  const std::vector<Date> dates = amc_dates_for_swap(swap, config_);
  const AmcPaths paths = simulate_hull_white_amc_paths(*model_, dates, config_);
  const std::vector<int> period_indices = period_index_by_date(swap, dates);

  std::vector<double> immediate_values(paths.times.size() * paths.paths, 0.0);
  for (std::size_t time_index = 0; time_index + 1 < paths.times.size(); ++time_index) {
    if (period_indices[time_index] < 0) {
      continue;
    }
    for (std::size_t path_index = 0; path_index < paths.paths; ++path_index) {
      const double state = paths.states[time_index * paths.paths + path_index];
      const double short_rate = state + model_->phi(paths.times[time_index]);
      immediate_values[time_index * paths.paths + path_index] = period_present_value(
          *model_,
          swap,
          static_cast<std::size_t>(period_indices[time_index]),
          paths.times[time_index],
          short_rate);
    }
  }

  DiscountingSwapEngine baseline(model_->term_structure());
  SwapResults result = baseline.calculate(swap);
  result.npv = amc_estimate_from_paths(paths, immediate_values, config_.basis_order);
  return result;
}

HullWhiteAadcAmcSwapEngine::HullWhiteAadcAmcSwapEngine(
    std::shared_ptr<const HullWhite> model,
    AmcSimulationConfig config)
    : model_(std::move(model)), config_(std::move(config)) {
  if (model_ == nullptr || config_.paths == 0 || config_.basis_order < 0) {
    throw std::runtime_error("HullWhiteAadcAmcSwapEngine requires model, paths, and non-negative basis order");
  }
}

HullWhiteAadcAmcSwapEngine::PreparedKernels HullWhiteAadcAmcSwapEngine::prepare(
    const VanillaSwap& swap) const {
  validate_amc_swap(swap);
  PreparedKernels prepared;
  prepared.dates = amc_dates_for_swap(swap, config_);
  prepared.period_indices = period_index_by_date(swap, prepared.dates);
  prepared.times.reserve(prepared.dates.size());
  prepared.workspaces.reserve(prepared.dates.size());
  for (std::size_t time_index = 0; time_index < prepared.dates.size(); ++time_index) {
    const double time = model_->term_structure()->time_from_reference(prepared.dates[time_index]);
    prepared.times.push_back(time);
    prepared.workspaces.push_back(make_workspace_for_period(
        *model_,
        swap,
        time,
        prepared.period_indices[time_index],
        config_.paths));
  }
  return prepared;
}

SwapResults HullWhiteAadcAmcSwapEngine::calculate(const VanillaSwap& swap) const {
  PreparedKernels prepared = prepare(swap);
  return calculate_prepared(swap, prepared);
}

SwapResults HullWhiteAadcAmcSwapEngine::calculate_prepared(
    const VanillaSwap& swap,
    PreparedKernels& prepared) const {
  const AmcPaths paths = simulate_hull_white_amc_paths(*model_, prepared.dates, config_);
  std::vector<double> short_rates(paths.times.size() * paths.paths, 0.0);
  for (std::size_t time_index = 0; time_index < paths.times.size(); ++time_index) {
    const double phi = model_->phi(paths.times[time_index]);
    for (std::size_t path_index = 0; path_index < paths.paths; ++path_index) {
      short_rates[time_index * paths.paths + path_index] = paths.states[time_index * paths.paths + path_index] + phi;
    }
  }

  std::vector<double> immediate_values(paths.times.size() * paths.paths, 0.0);
  for (std::size_t time_index = 0; time_index + 1 < paths.times.size(); ++time_index) {
    fastad::DeterministicWorkspace& workspace = prepared.workspaces[time_index];
    workspace.set_input(0, short_rates.data() + time_index * paths.paths);
    workspace.forward();
    const double* values = workspace.output_values(0);
    for (std::size_t path_index = 0; path_index < paths.paths; ++path_index) {
      immediate_values[time_index * paths.paths + path_index] = values[path_index];
    }
  }

  DiscountingSwapEngine baseline(model_->term_structure());
  SwapResults result = baseline.calculate(swap);
  result.npv = amc_estimate_from_paths(paths, immediate_values, config_.basis_order);
  return result;
}

JamshidianSwaptionEngine::JamshidianSwaptionEngine(std::shared_ptr<const HullWhite> model)
    : model_(std::move(model)) {
  if (model_ == nullptr) {
    throw std::runtime_error("JamshidianSwaptionEngine requires a Hull-White model");
  }
}

SwaptionResults JamshidianSwaptionEngine::calculate(const Swaption& swaption) const {
  const VanillaSwap& swap = swaption.underlying_swap();
  if (swaption.exercise().exercise_date != swap.fixed_schedule()[0] ||
      swaption.exercise().exercise_date != swap.floating_schedule()[0]) {
    throw std::runtime_error("JamshidianSwaptionEngine expects exercise date to equal swap start");
  }

  const double exercise_time = model_->term_structure()->time_from_reference(swaption.exercise().exercise_date);
  const double r_star = jamshidian_root(*model_, exercise_time, swap);
  const double effective_fixed_rate = swap.fixed_rate() - swap.spread();
  const std::vector<FixedLegTerm> terms = fixed_leg_terms(swap, effective_fixed_rate);

  double npv = 0.0;
  for (const FixedLegTerm& term : terms) {
    const double strike = model_->discount_bond(exercise_time, term.payment_time, r_star);
    const OptionType option_type = swap.type() == SwapType::Payer ? OptionType::Put : OptionType::Call;
    npv += term.coefficient *
           model_->discount_bond_option(option_type, strike, exercise_time, term.payment_time);
  }
  return SwaptionResults{swap.nominal() * npv, 0.0};
}

HullWhiteMonteCarloEngine::HullWhiteMonteCarloEngine(
    std::shared_ptr<const HullWhite> model,
    std::size_t paths,
    std::size_t time_steps,
    std::uint64_t seed,
    bool antithetic)
    : model_(std::move(model)),
      paths_(paths),
      time_steps_(time_steps),
      seed_(seed),
      antithetic_(antithetic) {
  if (model_ == nullptr || paths_ == 0 || time_steps_ == 0) {
    throw std::runtime_error("HullWhiteMonteCarloEngine requires model, paths, and time steps");
  }
}

SwaptionResults HullWhiteMonteCarloEngine::calculate(const Swaption& swaption) const {
  if (swaption.exercise().exercise_date != swaption.underlying_swap().fixed_schedule()[0] ||
      swaption.exercise().exercise_date != swaption.underlying_swap().floating_schedule()[0]) {
    throw std::runtime_error("HullWhiteMonteCarloEngine expects exercise date to equal swap start");
  }

  std::mt19937_64 rng(seed_);
  double sum = 0.0;
  double sum_sq = 0.0;

  const std::size_t pairs = antithetic_ ? paths_ / 2 : 0;
  std::size_t done = 0;
  for (std::size_t i = 0; i < pairs; ++i) {
    const auto pv_pair = discounted_swaption_payoff_antithetic_pair(*model_, swaption, time_steps_, rng);
    const double pv_pos = pv_pair.first;
    const double pv_neg = pv_pair.second;
    sum += pv_pos + pv_neg;
    sum_sq += pv_pos * pv_pos + pv_neg * pv_neg;
    done += 2;
  }
  while (done < paths_) {
    const double pv = discounted_swaption_payoff_path(*model_, swaption, time_steps_, rng);
    sum += pv;
    sum_sq += pv * pv;
    ++done;
  }

  const double count = static_cast<double>(paths_);
  const double mean = sum / count;
  const double variance = std::max(0.0, sum_sq / count - mean * mean);
  return SwaptionResults{mean, std::sqrt(variance / count)};
}

}  // namespace rates
