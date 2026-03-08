#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace fastad {

enum class StochasticInputRole {
  Spot,
  Strike,
  Rate,
  Sigma,
  Maturity,
  Barrier,
};

enum class StochasticOutputKind {
  Price,
  StandardError,
};

enum class StochasticPayoffKind {
  EuropeanCall,
  EuropeanPut,
  ArithmeticAsianCall,
  UpAndOutCall,
};

enum class StochasticSimdMode {
  Auto,
  ForceOff,
  ForceOn,
};

struct StochasticInputSpec {
  std::string name;
  StochasticInputRole role = StochasticInputRole::Spot;
};

struct StochasticOutputSpec {
  std::string name;
  StochasticOutputKind kind = StochasticOutputKind::Price;
};

struct StochasticKernelProgram {
  std::vector<StochasticInputSpec> inputs;
  std::vector<StochasticOutputSpec> outputs;
  StochasticPayoffKind payoff_kind = StochasticPayoffKind::EuropeanCall;
  std::size_t default_steps = 1;
  bool use_antithetic = true;
  bool legacy_batch_rng = true;
  bool has_fixed_barrier = false;
  double fixed_barrier = 0.0;
};

struct StochasticRunConfig {
  std::size_t paths_per_instance = 0;
  std::uint64_t seed = 42ULL;
  std::size_t steps = 0;
  bool legacy_batch_rng = true;
};

struct StochasticStats {
  std::size_t input_count = 0;
  std::size_t output_count = 0;
  std::size_t batch_size = 0;
  std::size_t approx_memory_bytes = 0;
};

class StochasticWorkspace {
 public:
  StochasticWorkspace() = default;
  explicit StochasticWorkspace(StochasticKernelProgram program);

  void load_program(StochasticKernelProgram program);
  void set_batch_size(std::size_t batch_size);
  void set_simd_mode(StochasticSimdMode mode);
  StochasticSimdMode simd_mode() const;

  std::size_t input_count() const;
  std::size_t output_count() const;

  void set_input(std::size_t input_slot, const double* values);
  void set_input(std::size_t input_slot, double value);
  const double* input_values(std::size_t input_slot) const;
  const double* output_values(std::size_t output_slot) const;

  void run(const StochasticRunConfig& config);
  StochasticStats stats() const;

  const StochasticKernelProgram& program() const;

 private:
  StochasticKernelProgram program_;
  std::size_t batch_size_ = 0;
  StochasticSimdMode simd_mode_ = StochasticSimdMode::Auto;
  std::vector<double> input_values_;
  std::vector<double> output_values_;

  std::size_t input_offset(std::size_t slot, std::size_t batch_index) const;
  std::size_t output_offset(std::size_t slot, std::size_t batch_index) const;
};

StochasticKernelProgram make_european_call_program();
StochasticKernelProgram make_european_put_program();
StochasticKernelProgram make_arithmetic_asian_call_program(std::size_t default_steps);
StochasticKernelProgram make_up_and_out_call_program(std::size_t default_steps, double barrier);

}  // namespace fastad
