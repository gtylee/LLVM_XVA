#pragma once

#include "dual_number.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace bs {

enum class BatchTapeSimdMode {
  Auto,
  ForceOff,
  ForceOn,
};

struct BatchTapeStats {
  std::size_t node_count = 0;
  std::size_t batch_size = 0;
  std::size_t value_elements = 0;
  std::size_t adjoint_elements = 0;
  std::size_t approx_memory_bytes = 0;
  bool simd_available = false;
  bool simd_enabled = false;
};

// High-level flow:
//
//   taped_call_price(...) with aad::Var inputs
//       -> aad::Tape records nodes in topological order
//       -> BatchTapeProgram stores {nodes, input indices, output index}
//       -> choose an execution engine:
//            * BatchTapeBSCall: replay forward/reverse over many batch lanes
//            * ORC codegen: lower the same recorded nodes into LLVM IR
//
// The key idea is that recording the graph is separate from executing it.
struct BatchTapeProgram {
  std::vector<aad::Node> nodes;
  std::vector<int> input_indices;
  std::vector<std::string> input_names;
  std::vector<int> output_indices;
  std::vector<std::string> output_names;
};

// Step 1 API: record graph once.
BatchTapeProgram record_batch_program(
    const std::vector<aad::InputRef>& inputs,
    const std::vector<aad::OutputRef>& outputs);
BatchTapeProgram record_bs_call_program();
std::string format_batch_tape_program_dot(const BatchTapeProgram& program);

// Step 2 API: execute forward/reverse many times on recorded program.
class BatchTapeWorkspace {
 public:
  BatchTapeWorkspace();
  explicit BatchTapeWorkspace(BatchTapeProgram program);

  void set_batch_size(std::size_t batch_size);
  void set_simd_mode(BatchTapeSimdMode mode);
  BatchTapeSimdMode simd_mode() const;
  void load_program(BatchTapeProgram program);
  std::size_t input_count() const;
  std::size_t output_count() const;

  void set_input(std::size_t input_slot, const double* values);
  void set_input(std::size_t input_slot, double value);
  void set_output_seed(std::size_t output_slot, const double* values);
  void set_output_seed(std::size_t output_slot, double value);
  void clear_output_seeds();
  void forward();
  void reverse();
  const double* input_values(std::size_t input_slot) const;
  const double* output_values(std::size_t output_slot) const;
  const double* input_adjoints(std::size_t input_slot) const;
  const double* output_adjoints(std::size_t output_slot) const;

  BatchTapeStats stats() const;

 private:
  std::size_t batch_size_ = 0;
  std::vector<aad::Node> nodes_;
  std::vector<int> input_indices_;
  std::vector<int> output_indices_;
  std::vector<double> values_;
  std::vector<double> adjoints_;
  std::vector<double> output_seeds_;
  BatchTapeSimdMode simd_mode_ = BatchTapeSimdMode::Auto;

  std::size_t offset(std::size_t node_index, std::size_t batch_index) const;
  std::size_t seed_offset(std::size_t output_slot, std::size_t batch_index) const;
  bool simd_available() const;
  bool simd_enabled() const;
  void forward_pass();
  void reverse_pass();
};

class BatchTapeBSCall {
 public:
  BatchTapeBSCall();
  explicit BatchTapeBSCall(BatchTapeProgram program);

  void set_batch_size(std::size_t batch_size);
  void set_simd_mode(BatchTapeSimdMode mode);
  BatchTapeSimdMode simd_mode() const;
  void load_program(BatchTapeProgram program);

  void price_and_greeks(
      const double* spot,
      const double* strike,
      const double* rate,
      const double* sigma,
      const double* maturity,
      double* out_price,
      double* out_delta,
      double* out_vega,
      double* out_rho);

  BatchTapeStats stats() const;

 private:
  BatchTapeWorkspace workspace_;
};

}  // namespace bs
