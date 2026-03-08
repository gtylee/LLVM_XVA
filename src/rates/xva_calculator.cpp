#include "rates/xva_calculator.hpp"

#include <algorithm>
#include <stdexcept>

namespace rates {

BilateralXvaCalculator::BilateralXvaCalculator(YieldTermStructureHandle discount_curve)
    : discount_curve_(std::move(discount_curve)) {
  if (discount_curve_ == nullptr) {
    throw std::runtime_error("BilateralXvaCalculator requires a discount curve");
  }
}

ExposureProfile BilateralXvaCalculator::exposure_profile(const ExposureCube& cube) const {
  ExposureProfile profile;
  profile.times = cube.times;
  const std::size_t time_count = cube.time_count();
  profile.ee.assign(time_count, 0.0);
  profile.ene.assign(time_count, 0.0);
  profile.collateralized_ee.assign(time_count, 0.0);
  profile.collateralized_ene.assign(time_count, 0.0);
  profile.expected_collateral.assign(time_count, 0.0);

  const double path_count = static_cast<double>(cube.paths);
  for (std::size_t path_index = 0; path_index < cube.paths; ++path_index) {
    const std::size_t offset = path_index * time_count;
    for (std::size_t time_index = 0; time_index < time_count; ++time_index) {
      const double uncollateralized = cube.netting_npvs[offset + time_index];
      const double collateralized = cube.collateralized_npvs[offset + time_index];
      const double collateral = cube.collateral_balances[offset + time_index];
      profile.ee[time_index] += std::max(uncollateralized, 0.0);
      profile.ene[time_index] += std::max(-uncollateralized, 0.0);
      profile.collateralized_ee[time_index] += std::max(collateralized, 0.0);
      profile.collateralized_ene[time_index] += std::max(-collateralized, 0.0);
      profile.expected_collateral[time_index] += collateral;
    }
  }
  for (std::size_t time_index = 0; time_index < time_count; ++time_index) {
    profile.ee[time_index] /= path_count;
    profile.ene[time_index] /= path_count;
    profile.collateralized_ee[time_index] /= path_count;
    profile.collateralized_ene[time_index] /= path_count;
    profile.expected_collateral[time_index] /= path_count;
  }

  return profile;
}

XvaReport BilateralXvaCalculator::calculate(const NettingSet& netting_set, const ExposureCube& cube) const {
  XvaReport report;
  report.profile = exposure_profile(cube);
  for (std::size_t time_index = 1; time_index < cube.time_count(); ++time_index) {
    const double start_time = cube.times[time_index - 1];
    const double end_time = cube.times[time_index];
    const double discount = discount_curve_->discount(end_time);
    const double cpty_increment =
        netting_set.counterparty().default_curve()->default_probability(start_time, end_time);
    const double own_increment = netting_set.own_party().default_curve()->default_probability(start_time, end_time);

    report.cva +=
        (1.0 - netting_set.counterparty().recovery_rate()) * discount *
        report.profile.collateralized_ee[time_index] * cpty_increment;
    report.dva +=
        (1.0 - netting_set.own_party().recovery_rate()) * discount *
        report.profile.collateralized_ene[time_index] * own_increment;
  }
  return report;
}

}  // namespace rates
