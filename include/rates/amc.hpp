#pragma once

#include "rates/date.hpp"
#include "rates/hull_white.hpp"
#include "rates/vanilla_swap.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace rates {

struct AmcSimulationConfig {
  std::size_t paths = 0;
  std::uint64_t seed = 42ULL;
  bool antithetic = true;
  int basis_order = 4;
  std::vector<Date> dates;
};

struct AmcPaths {
  std::vector<Date> dates;
  std::vector<double> times;
  std::size_t paths = 0;
  std::vector<double> states;
  std::vector<double> step_discounts;
};

struct AmcRegressionModel {
  int basis_order = 4;
  std::vector<double> coefficients;
};

std::vector<Date> default_amc_dates(const VanillaSwap& swap);

AmcPaths simulate_hull_white_amc_paths(
    const HullWhite& model,
    const std::vector<Date>& dates,
    const AmcSimulationConfig& config);

AmcPaths simulate_hull_white_amc_paths(
    const HullWhite& model,
    const std::vector<double>& times,
    const AmcSimulationConfig& config);

std::vector<double> polynomial_basis(double state, int basis_order);

AmcRegressionModel fit_amc_regression(
    const double* states,
    const double* targets,
    std::size_t count,
    int basis_order);

double evaluate_amc_regression(const AmcRegressionModel& model, double state);

std::vector<int> period_index_by_date(const VanillaSwap& swap, const std::vector<Date>& dates);
std::vector<int> period_index_by_time(const VanillaSwap& swap, const std::vector<double>& times);

std::vector<double> estimate_amc_values(
    const AmcPaths& paths,
    const std::vector<double>& immediate_values,
    int basis_order);

}  // namespace rates
