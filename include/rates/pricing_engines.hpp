#pragma once

#include "deterministic_runtime.hpp"
#include "rates/amc.hpp"
#include "rates/hull_white.hpp"
#include "rates/swaption.hpp"
#include "rates/vanilla_swap.hpp"

#include <memory>

namespace rates {

class DiscountingSwapEngine final : public VanillaSwapEngine {
 public:
  explicit DiscountingSwapEngine(YieldTermStructureHandle discount_curve);

  SwapResults calculate(const VanillaSwap& swap) const override;

 private:
  YieldTermStructureHandle discount_curve_;
};

class HullWhiteAmcSwapEngine final : public VanillaSwapEngine {
 public:
  HullWhiteAmcSwapEngine(std::shared_ptr<const HullWhite> model, AmcSimulationConfig config);

  SwapResults calculate(const VanillaSwap& swap) const override;

 private:
  std::shared_ptr<const HullWhite> model_;
  AmcSimulationConfig config_;
};

class HullWhiteAadcAmcSwapEngine final : public VanillaSwapEngine {
 public:
  struct PreparedKernels {
    std::vector<Date> dates;
    std::vector<double> times;
    std::vector<int> period_indices;
    std::vector<fastad::DeterministicWorkspace> workspaces;
  };

  HullWhiteAadcAmcSwapEngine(std::shared_ptr<const HullWhite> model, AmcSimulationConfig config);

  PreparedKernels prepare(const VanillaSwap& swap) const;
  SwapResults calculate(const VanillaSwap& swap) const override;
  SwapResults calculate_prepared(const VanillaSwap& swap, PreparedKernels& prepared) const;

 private:
  std::shared_ptr<const HullWhite> model_;
  AmcSimulationConfig config_;
};

class JamshidianSwaptionEngine final : public SwaptionEngine {
 public:
  explicit JamshidianSwaptionEngine(std::shared_ptr<const HullWhite> model);

  SwaptionResults calculate(const Swaption& swaption) const override;

 private:
  std::shared_ptr<const HullWhite> model_;
};

class HullWhiteMonteCarloEngine final : public SwaptionEngine {
 public:
  HullWhiteMonteCarloEngine(
      std::shared_ptr<const HullWhite> model,
      std::size_t paths,
      std::size_t time_steps,
      std::uint64_t seed,
      bool antithetic = true);

  SwaptionResults calculate(const Swaption& swaption) const override;

 private:
  std::shared_ptr<const HullWhite> model_;
  std::size_t paths_ = 0;
  std::size_t time_steps_ = 0;
  std::uint64_t seed_ = 0;
  bool antithetic_ = true;
};

}  // namespace rates
