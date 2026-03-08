#pragma once

#include "deterministic_runtime.hpp"
#include "rates/amc.hpp"
#include "rates/hull_white.hpp"
#include "rates/xva_netting.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace rates {

struct ScenarioState {
  double time = 0.0;
  double short_rate_state = 0.0;
  double short_rate = 0.0;
};

class TradeScenarioValuationEngine {
 public:
  virtual ~TradeScenarioValuationEngine() = default;
  virtual double npv(const VanillaSwap& swap, const ScenarioState& state) const = 0;
};

class HullWhiteSwapExposureEngine final : public TradeScenarioValuationEngine {
 public:
  explicit HullWhiteSwapExposureEngine(std::shared_ptr<const HullWhite> model);

  double npv(const VanillaSwap& swap, const ScenarioState& state) const override;
  const std::shared_ptr<const HullWhite>& model() const;

 private:
  std::shared_ptr<const HullWhite> model_;
};

struct ExposureSimulationConfig {
  std::size_t paths = 0;
  std::uint64_t seed = 42ULL;
  bool antithetic = true;
  std::vector<double> times;
};

struct ExposureCube {
  std::vector<double> times;
  std::vector<std::string> trade_ids;
  std::size_t paths = 0;
  std::vector<double> trade_npvs;
  std::vector<double> netting_npvs;
  std::vector<double> collateral_balances;
  std::vector<double> collateralized_npvs;

  double trade_npv(std::size_t trade_index, std::size_t path_index, std::size_t time_index) const;
  double netting_npv(std::size_t path_index, std::size_t time_index) const;
  double collateral_balance(std::size_t path_index, std::size_t time_index) const;
  double collateralized_npv(std::size_t path_index, std::size_t time_index) const;

  std::size_t trade_count() const;
  std::size_t time_count() const;
};

class ExposureSimulator {
 public:
  virtual ~ExposureSimulator() = default;
  virtual ExposureCube simulate(const NettingSet& netting_set, const ExposureSimulationConfig& config) const = 0;
  virtual std::vector<double> default_time_grid(const NettingSet& netting_set) const = 0;
};

class HullWhiteExposureSimulator final : public ExposureSimulator {
 public:
  explicit HullWhiteExposureSimulator(std::shared_ptr<const HullWhite> model);

  ExposureCube simulate(const NettingSet& netting_set, const ExposureSimulationConfig& config) const override;

  std::vector<double> default_time_grid(const NettingSet& netting_set) const override;
  const std::shared_ptr<const HullWhite>& model() const;

 private:
  std::shared_ptr<const HullWhite> model_;
};

class HullWhiteAadcExposureSimulator final : public ExposureSimulator {
 public:
  struct PreparedKernels {
    std::vector<double> times;
    std::vector<fastad::DeterministicWorkspace> workspaces;
  };

  explicit HullWhiteAadcExposureSimulator(std::shared_ptr<const HullWhite> model);

  PreparedKernels prepare(const NettingSet& netting_set, const ExposureSimulationConfig& config) const;
  ExposureCube simulate(const NettingSet& netting_set, const ExposureSimulationConfig& config) const override;
  ExposureCube simulate_prepared(
      const NettingSet& netting_set,
      const ExposureSimulationConfig& config,
      PreparedKernels& prepared) const;

  std::vector<double> default_time_grid(const NettingSet& netting_set) const override;
  const std::shared_ptr<const HullWhite>& model() const;

 private:
  std::shared_ptr<const HullWhite> model_;
};

class HullWhiteAmcExposureSimulator final : public ExposureSimulator {
 public:
  HullWhiteAmcExposureSimulator(std::shared_ptr<const HullWhite> model, AmcSimulationConfig config);

  ExposureCube simulate(const NettingSet& netting_set, const ExposureSimulationConfig& config) const override;
  std::vector<double> default_time_grid(const NettingSet& netting_set) const override;
  const std::shared_ptr<const HullWhite>& model() const;
  const AmcSimulationConfig& amc_config() const;

 private:
  std::shared_ptr<const HullWhite> model_;
  AmcSimulationConfig config_;
};

class HullWhiteAadcAmcExposureSimulator final : public ExposureSimulator {
 public:
  struct PreparedKernels {
    std::vector<double> times;
    std::vector<std::vector<int>> trade_period_indices;
    std::vector<fastad::DeterministicWorkspace> workspaces;
  };

  HullWhiteAadcAmcExposureSimulator(std::shared_ptr<const HullWhite> model, AmcSimulationConfig config);

  PreparedKernels prepare(const NettingSet& netting_set, const ExposureSimulationConfig& config) const;
  ExposureCube simulate(const NettingSet& netting_set, const ExposureSimulationConfig& config) const override;
  ExposureCube simulate_prepared(
      const NettingSet& netting_set,
      const ExposureSimulationConfig& config,
      PreparedKernels& prepared) const;
  std::vector<double> default_time_grid(const NettingSet& netting_set) const override;
  const std::shared_ptr<const HullWhite>& model() const;
  const AmcSimulationConfig& amc_config() const;

 private:
  std::shared_ptr<const HullWhite> model_;
  AmcSimulationConfig config_;
};

}  // namespace rates
