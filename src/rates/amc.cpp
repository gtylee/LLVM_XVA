#include "rates/amc.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>

namespace rates {
namespace {

std::pair<double, double> box_muller_pair(std::mt19937_64& rng) {
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  const double u1 = std::max(uniform(rng), std::numeric_limits<double>::min());
  const double u2 = uniform(rng);
  const double radius = std::sqrt(-2.0 * std::log(u1));
  const double angle = 2.0 * 3.14159265358979323846 * u2;
  return {radius * std::cos(angle), radius * std::sin(angle)};
}

std::vector<Date> unique_sorted_dates(std::vector<Date> dates) {
  if (dates.empty()) {
    throw std::runtime_error("AMC requires at least one simulation date");
  }
  std::sort(dates.begin(), dates.end());
  dates.erase(std::unique(dates.begin(), dates.end()), dates.end());
  return dates;
}

std::vector<double> unique_sorted_times(std::vector<double> times) {
  if (times.empty()) {
    throw std::runtime_error("AMC requires at least one simulation time");
  }
  std::sort(times.begin(), times.end());
  std::vector<double> unique_times;
  unique_times.reserve(times.size());
  for (double time : times) {
    if (unique_times.empty() || std::fabs(time - unique_times.back()) > 1e-12) {
      unique_times.push_back(time);
    }
  }
  return unique_times;
}

std::vector<double> solve_linear_system(
    std::vector<double> matrix,
    std::vector<double> rhs,
    std::size_t n) {
  auto at = [&](std::size_t row, std::size_t col) -> double& { return matrix[row * n + col]; };
  for (std::size_t col = 0; col < n; ++col) {
    std::size_t pivot = col;
    for (std::size_t row = col + 1; row < n; ++row) {
      if (std::fabs(at(row, col)) > std::fabs(at(pivot, col))) {
        pivot = row;
      }
    }
    if (std::fabs(at(pivot, col)) < 1e-14) {
      at(pivot, col) = 1e-14;
    }
    if (pivot != col) {
      for (std::size_t j = 0; j < n; ++j) {
        std::swap(at(pivot, j), at(col, j));
      }
      std::swap(rhs[pivot], rhs[col]);
    }
    const double inv_pivot = 1.0 / at(col, col);
    for (std::size_t j = col; j < n; ++j) {
      at(col, j) *= inv_pivot;
    }
    rhs[col] *= inv_pivot;
    for (std::size_t row = 0; row < n; ++row) {
      if (row == col) {
        continue;
      }
      const double factor = at(row, col);
      for (std::size_t j = col; j < n; ++j) {
        at(row, j) -= factor * at(col, j);
      }
      rhs[row] -= factor * rhs[col];
    }
  }
  return rhs;
}

void fill_polynomial_basis(double state, std::vector<double>& basis) {
  if (basis.empty()) {
    return;
  }
  basis[0] = 1.0;
  for (std::size_t i = 1; i < basis.size(); ++i) {
    basis[i] = basis[i - 1] * state;
  }
}

double evaluate_polynomial_horner(const std::vector<double>& coefficients, double state) {
  double value = 0.0;
  for (std::size_t i = coefficients.size(); i-- > 0;) {
    value = value * state + coefficients[i];
  }
  return value;
}

}  // namespace

std::vector<Date> default_amc_dates(const VanillaSwap& swap) {
  std::vector<Date> dates;
  dates.push_back(swap.ibor_index()->forward_curve()->reference_date());
  for (const Date& date : swap.fixed_schedule().dates()) {
    dates.push_back(date);
  }
  for (const Date& date : swap.floating_schedule().dates()) {
    dates.push_back(date);
  }
  return unique_sorted_dates(std::move(dates));
}

AmcPaths simulate_hull_white_amc_paths(
    const HullWhite& model,
    const std::vector<Date>& input_dates,
    const AmcSimulationConfig& config) {
  std::vector<Date> dates = unique_sorted_dates(input_dates);
  std::vector<double> times;
  times.reserve(dates.size());
  for (const Date& date : dates) {
    times.push_back(model.term_structure()->time_from_reference(date));
  }
  AmcPaths result = simulate_hull_white_amc_paths(model, times, config);
  result.dates = std::move(dates);
  return result;
}

AmcPaths simulate_hull_white_amc_paths(
    const HullWhite& model,
    const std::vector<double>& input_times,
    const AmcSimulationConfig& config) {
  if (config.paths == 0) {
    throw std::runtime_error("AMC requires paths > 0");
  }
  if (config.basis_order < 0) {
    throw std::runtime_error("AMC basis order must be non-negative");
  }

  AmcPaths result;
  result.times = unique_sorted_times(input_times);
  result.paths = config.paths;
  const std::size_t time_count = result.times.size();
  const bool zero_mean_reversion = std::fabs(model.mean_reversion()) < 1e-10;
  result.states.assign(time_count * result.paths, 0.0);
  result.step_discounts.assign((time_count - 1) * result.paths, 1.0);
  std::vector<double> phi_mid_cache(time_count > 0 ? time_count - 1 : 0, 0.0);
  std::vector<double> state_decay_cache(time_count > 0 ? time_count - 1 : 0, 1.0);
  std::vector<double> state_step_stddev_cache(time_count > 0 ? time_count - 1 : 0, 0.0);
  for (std::size_t time_index = 0; time_index + 1 < time_count; ++time_index) {
    const double dt = result.times[time_index + 1] - result.times[time_index];
    const double mid_time = 0.5 * (result.times[time_index] + result.times[time_index + 1]);
    phi_mid_cache[time_index] = model.phi(mid_time);
    state_decay_cache[time_index] = zero_mean_reversion ? 1.0 : std::exp(-model.mean_reversion() * dt);
    state_step_stddev_cache[time_index] = model.state_step_stddev(dt);
  }

  std::mt19937_64 rng(config.seed);
  const std::size_t pair_count = config.antithetic ? result.paths / 2 : 0;
  std::size_t next_path = 0;

  auto state_offset = [&](std::size_t time_index, std::size_t path_index) {
    return time_index * result.paths + path_index;
  };
  auto step_offset = [&](std::size_t time_index, std::size_t path_index) {
    return time_index * result.paths + path_index;
  };

  for (std::size_t pair = 0; pair < pair_count; ++pair) {
    double state_pos = 0.0;
    double state_neg = 0.0;
    result.states[state_offset(0, next_path)] = state_pos;
    result.states[state_offset(0, next_path + 1)] = state_neg;
    for (std::size_t time_index = 0; time_index + 1 < time_count; ++time_index) {
      const double dt = result.times[time_index + 1] - result.times[time_index];
      result.step_discounts[step_offset(time_index, next_path)] =
          std::exp(-(state_pos + phi_mid_cache[time_index]) * dt);
      result.step_discounts[step_offset(time_index, next_path + 1)] =
          std::exp(-(state_neg + phi_mid_cache[time_index]) * dt);
      const auto normals = box_muller_pair(rng);
      if (zero_mean_reversion) {
        state_pos = state_pos + model.sigma() * std::sqrt(dt) * normals.first;
        state_neg = state_neg + model.sigma() * std::sqrt(dt) * (-normals.first);
      } else {
        state_pos = state_pos * state_decay_cache[time_index] + state_step_stddev_cache[time_index] * normals.first;
        state_neg = state_neg * state_decay_cache[time_index] + state_step_stddev_cache[time_index] * (-normals.first);
      }
      result.states[state_offset(time_index + 1, next_path)] = state_pos;
      result.states[state_offset(time_index + 1, next_path + 1)] = state_neg;
    }
    next_path += 2;
  }

  while (next_path < result.paths) {
    double state = 0.0;
    result.states[state_offset(0, next_path)] = state;
    for (std::size_t time_index = 0; time_index + 1 < time_count; ++time_index) {
      const double dt = result.times[time_index + 1] - result.times[time_index];
      result.step_discounts[step_offset(time_index, next_path)] =
          std::exp(-(state + phi_mid_cache[time_index]) * dt);
      const auto normals = box_muller_pair(rng);
      if (zero_mean_reversion) {
        state = state + model.sigma() * std::sqrt(dt) * normals.first;
      } else {
        state = state * state_decay_cache[time_index] + state_step_stddev_cache[time_index] * normals.first;
      }
      result.states[state_offset(time_index + 1, next_path)] = state;
    }
    ++next_path;
  }

  return result;
}

std::vector<double> polynomial_basis(double state, int basis_order) {
  std::vector<double> basis(static_cast<std::size_t>(basis_order + 1), 1.0);
  for (int i = 1; i <= basis_order; ++i) {
    basis[static_cast<std::size_t>(i)] = basis[static_cast<std::size_t>(i - 1)] * state;
  }
  return basis;
}

AmcRegressionModel fit_amc_regression(
    const double* states,
    const double* targets,
    std::size_t count,
    int basis_order) {
  if (count == 0) {
    throw std::runtime_error("AMC regression requires at least one observation");
  }

  AmcRegressionModel model;
  model.basis_order = basis_order;
  const std::size_t basis_size = static_cast<std::size_t>(basis_order + 1);
  model.coefficients.assign(basis_size, 0.0);

  double mean_target = 0.0;
  double mean_state = 0.0;
  for (std::size_t i = 0; i < count; ++i) {
    mean_target += targets[i];
    mean_state += states[i];
  }
  mean_target /= static_cast<double>(count);
  mean_state /= static_cast<double>(count);
  double state_var = 0.0;
  for (std::size_t i = 0; i < count; ++i) {
    const double diff = states[i] - mean_state;
    state_var += diff * diff;
  }
  if (state_var < 1e-14) {
    model.coefficients[0] = mean_target;
    return model;
  }

  std::vector<double> normal_matrix(basis_size * basis_size, 0.0);
  std::vector<double> rhs(basis_size, 0.0);
  std::vector<double> basis(basis_size, 1.0);
  for (std::size_t i = 0; i < count; ++i) {
    fill_polynomial_basis(states[i], basis);
    for (std::size_t row = 0; row < basis_size; ++row) {
      rhs[row] += basis[row] * targets[i];
      for (std::size_t col = 0; col < basis_size; ++col) {
        normal_matrix[row * basis_size + col] += basis[row] * basis[col];
      }
    }
  }
  for (std::size_t i = 0; i < basis_size; ++i) {
    normal_matrix[i * basis_size + i] += 1e-12;
  }
  model.coefficients = solve_linear_system(std::move(normal_matrix), std::move(rhs), basis_size);
  return model;
}

double evaluate_amc_regression(const AmcRegressionModel& model, double state) {
  return evaluate_polynomial_horner(model.coefficients, state);
}

std::vector<int> period_index_by_date(const VanillaSwap& swap, const std::vector<Date>& dates) {
  if (swap.fixed_leg().size() != swap.floating_leg().size()) {
    throw std::runtime_error("AMC swap engine requires aligned fixed and floating legs");
  }
  std::vector<int> indices(dates.size(), -1);
  for (std::size_t date_index = 0; date_index < dates.size(); ++date_index) {
    for (std::size_t period_index = 0; period_index < swap.fixed_leg().size(); ++period_index) {
      if (swap.fixed_leg()[period_index].accrual_start == dates[date_index] &&
          swap.floating_leg()[period_index].accrual_start == dates[date_index]) {
        indices[date_index] = static_cast<int>(period_index);
        break;
      }
    }
  }
  return indices;
}

std::vector<int> period_index_by_time(const VanillaSwap& swap, const std::vector<double>& times) {
  if (swap.fixed_leg().size() != swap.floating_leg().size()) {
    throw std::runtime_error("AMC swap engine requires aligned fixed and floating legs");
  }
  std::vector<int> indices(times.size(), -1);
  for (std::size_t time_index = 0; time_index < times.size(); ++time_index) {
    for (std::size_t period_index = 0; period_index < swap.fixed_leg().size(); ++period_index) {
      const double start_time =
          swap.ibor_index()->forward_curve()->time_from_reference(swap.fixed_leg()[period_index].accrual_start);
      if (std::fabs(start_time - times[time_index]) <= 1e-10) {
        indices[time_index] = static_cast<int>(period_index);
        break;
      }
    }
  }
  return indices;
}

std::vector<double> estimate_amc_values(
    const AmcPaths& paths,
    const std::vector<double>& immediate_values,
    int basis_order) {
  const std::size_t time_count = paths.times.size();
  const std::size_t path_count = paths.paths;
  if (immediate_values.size() != time_count * path_count) {
    throw std::runtime_error("AMC immediate value matrix size mismatch");
  }

  std::vector<double> estimated_values(time_count * path_count, 0.0);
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
      estimated_values[time_index * path_count + path_index] = current_values[path_index];
    }
    next_values.swap(current_values);
  }

  return estimated_values;
}

}  // namespace rates
