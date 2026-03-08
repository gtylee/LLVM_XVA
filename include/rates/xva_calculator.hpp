#pragma once

#include "rates/xva_exposure.hpp"

#include <vector>

namespace rates {

struct ExposureProfile {
  std::vector<double> times;
  std::vector<double> ee;
  std::vector<double> ene;
  std::vector<double> collateralized_ee;
  std::vector<double> collateralized_ene;
  std::vector<double> expected_collateral;
};

struct XvaReport {
  double cva = 0.0;
  double dva = 0.0;
  ExposureProfile profile;
};

class BilateralXvaCalculator {
 public:
  explicit BilateralXvaCalculator(YieldTermStructureHandle discount_curve);

  ExposureProfile exposure_profile(const ExposureCube& cube) const;
  XvaReport calculate(const NettingSet& netting_set, const ExposureCube& cube) const;

 private:
  YieldTermStructureHandle discount_curve_;
};

}  // namespace rates
