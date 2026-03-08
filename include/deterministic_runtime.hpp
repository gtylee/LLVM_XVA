#pragma once

#include "batch_tape.hpp"
#include "llvm_codegen.hpp"

#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace fastad {

using SimdMode = bs::BatchTapeSimdMode;
using RuntimeStats = bs::BatchTapeStats;

class DeterministicProgram {
 public:
  DeterministicProgram() = default;
  explicit DeterministicProgram(bs::BatchTapeProgram program) : program_(std::move(program)) {}

  std::size_t input_count() const { return program_.input_indices.size(); }
  std::size_t output_count() const { return program_.output_indices.size(); }
  const std::string& input_name(std::size_t slot) const { return program_.input_names.at(slot); }
  const std::string& output_name(std::size_t slot) const { return program_.output_names.at(slot); }

  const bs::BatchTapeProgram& raw() const { return program_; }
  bs::BatchTapeProgram& raw() { return program_; }

 private:
  bs::BatchTapeProgram program_;
};

inline DeterministicProgram record_program(
    const std::vector<aad::InputRef>& inputs,
    const std::vector<aad::OutputRef>& outputs) {
  return DeterministicProgram(bs::record_batch_program(inputs, outputs));
}

class DeterministicWorkspace {
 public:
  DeterministicWorkspace() = default;
  explicit DeterministicWorkspace(DeterministicProgram program) : workspace_(program.raw()) {}

  void load_program(DeterministicProgram program) { workspace_.load_program(program.raw()); }
  void set_batch_size(std::size_t batch_size) { workspace_.set_batch_size(batch_size); }
  void set_simd_mode(SimdMode mode) { workspace_.set_simd_mode(mode); }
  SimdMode simd_mode() const { return workspace_.simd_mode(); }

  std::size_t input_count() const { return workspace_.input_count(); }
  std::size_t output_count() const { return workspace_.output_count(); }

  void set_input(std::size_t input_slot, const double* values) { workspace_.set_input(input_slot, values); }
  void set_input(std::size_t input_slot, double value) { workspace_.set_input(input_slot, value); }
  void set_output_seed(std::size_t output_slot, const double* values) {
    workspace_.set_output_seed(output_slot, values);
  }
  void set_output_seed(std::size_t output_slot, double value) { workspace_.set_output_seed(output_slot, value); }
  void clear_output_seeds() { workspace_.clear_output_seeds(); }
  void forward() { workspace_.forward(); }
  void reverse() { workspace_.reverse(); }

  const double* input_values(std::size_t input_slot) const { return workspace_.input_values(input_slot); }
  const double* output_values(std::size_t output_slot) const { return workspace_.output_values(output_slot); }
  const double* input_adjoints(std::size_t input_slot) const { return workspace_.input_adjoints(input_slot); }
  const double* output_adjoints(std::size_t output_slot) const {
    return workspace_.output_adjoints(output_slot);
  }

  RuntimeStats stats() const { return workspace_.stats(); }

  const bs::BatchTapeWorkspace& raw() const { return workspace_; }
  bs::BatchTapeWorkspace& raw() { return workspace_; }

 private:
  bs::BatchTapeWorkspace workspace_;
};

class DeterministicCompiler {
 public:
  static bs::JitBatchKernel compile_forward(
      const DeterministicProgram& program, const std::string& output_dir) {
    return bs::build_jit_batch_kernel(program.raw(), output_dir);
  }
};

}  // namespace fastad
