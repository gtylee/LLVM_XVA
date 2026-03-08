#pragma once

#include "../deterministic_runtime.hpp"
#include "../dual_number.hpp"

#include <array>
#include <cstddef>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace aadc {

template <typename MmType>
constexpr std::size_t mmSize() {
  static_assert(sizeof(MmType) % sizeof(double) == 0, "MmType must pack doubles");
  return sizeof(MmType) / sizeof(double);
}

struct AADCArgument {
  std::size_t slot = 0;
  std::string name;
};

struct AADCResult {
  std::size_t slot = 0;
  std::string name;
};

template <typename MmType>
class AADCWorkSpace {
 public:
  explicit AADCWorkSpace(fastad::DeterministicProgram program) : workspace_(std::move(program)) {
    workspace_.set_batch_size(mmSize<MmType>());
  }

  template <typename Packed = MmType, typename = std::enable_if_t<!std::is_same_v<Packed, double>>>
  void setVal(const AADCArgument& arg, const Packed& value) {
    const std::array<double, mmSize<MmType>()> unpacked = unpack_mm(value);
    workspace_.set_input(arg.slot, unpacked.data());
  }

  void setVal(const AADCArgument& arg, double value) {
    workspace_.set_input(arg.slot, value);
  }

  template <typename Packed = MmType, typename = std::enable_if_t<!std::is_same_v<Packed, double>>>
  void setDiff(const AADCResult& result, const Packed& value) {
    const std::array<double, mmSize<MmType>()> unpacked = unpack_mm(value);
    workspace_.set_output_seed(result.slot, unpacked.data());
  }

  void setDiff(const AADCResult& result, double value) {
    workspace_.set_output_seed(result.slot, value);
  }

  const double* valp(const AADCArgument& arg) const { return workspace_.input_values(arg.slot); }
  const double* valp(const AADCResult& result) const { return workspace_.output_values(result.slot); }
  const double* diffp(const AADCArgument& arg) const { return workspace_.input_adjoints(arg.slot); }
  const double* diffp(const AADCResult& result) const { return workspace_.output_adjoints(result.slot); }

  fastad::DeterministicWorkspace& raw() { return workspace_; }
  const fastad::DeterministicWorkspace& raw() const { return workspace_; }

 private:
  template <typename Packed>
  static std::array<double, mmSize<Packed>()> unpack_mm(const Packed& value) {
    static_assert(std::is_trivially_copyable_v<Packed>, "Packed type must be trivially copyable");
    std::array<double, mmSize<Packed>()> unpacked{};
    std::memcpy(unpacked.data(), &value, sizeof(Packed));
    return unpacked;
  }

  fastad::DeterministicWorkspace workspace_;
};

template <typename MmType>
class AADCFunctions {
 public:
  void startRecording() {
    tape_.reset();
    inputs_.clear();
    outputs_.clear();
    program_ = fastad::DeterministicProgram();
    recording_ = true;
  }

  aad::Var input(double value, std::string name, AADCArgument* out_handle = nullptr) {
    ensure_recording();
    aad::Var var = aad::make_input(tape_, value);
    if (out_handle != nullptr) {
      *out_handle = registerInput(var.mark_as_input(std::move(name)));
    } else {
      registerInput(var.mark_as_input(std::move(name)));
    }
    return var;
  }

  AADCArgument registerInput(aad::InputRef ref) {
    ensure_recording();
    if (ref.tape != &tape_) {
      throw std::runtime_error("AADCFunctions input handle must belong to the active tape");
    }
    inputs_.push_back(ref);
    return AADCArgument{inputs_.size() - 1, ref.name};
  }

  AADCResult registerOutput(aad::OutputRef ref) {
    ensure_recording();
    if (ref.tape != &tape_) {
      throw std::runtime_error("AADCFunctions output handle must belong to the active tape");
    }
    outputs_.push_back(ref);
    return AADCResult{outputs_.size() - 1, ref.name};
  }

  void stopRecording() {
    ensure_recording();
    program_ = fastad::record_program(inputs_, outputs_);
    recording_ = false;
  }

  std::shared_ptr<AADCWorkSpace<MmType>> createWorkSpace() const {
    if (program_.input_count() == 0 && program_.output_count() == 0) {
      throw std::runtime_error("AADCFunctions requires stopRecording() before createWorkSpace()");
    }
    return std::make_shared<AADCWorkSpace<MmType>>(program_);
  }

  void forward(AADCWorkSpace<MmType>& workspace) const {
    workspace.raw().forward();
  }

  void reverse(AADCWorkSpace<MmType>& workspace) const {
    workspace.raw().reverse();
  }

  const fastad::DeterministicProgram& program() const { return program_; }

 private:
  void ensure_recording() const {
    if (!recording_) {
      throw std::runtime_error("AADCFunctions must be in recording mode");
    }
  }

  aad::Tape tape_;
  std::vector<aad::InputRef> inputs_;
  std::vector<aad::OutputRef> outputs_;
  fastad::DeterministicProgram program_;
  bool recording_ = false;
};

}  // namespace aadc
