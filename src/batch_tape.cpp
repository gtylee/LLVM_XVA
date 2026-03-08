#include "batch_tape.hpp"

#include "dual_number.hpp"
#include "tape_bs.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <dlfcn.h>
#include <sstream>
#include <stdexcept>
#include <utility>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#endif

namespace bs {
BatchTapeProgram record_batch_program(
    const std::vector<aad::InputRef>& inputs,
    const std::vector<aad::OutputRef>& outputs) {
  if (outputs.empty()) {
    throw std::runtime_error("record_batch_program requires at least one output");
  }

  aad::Tape* tape = nullptr;
  for (const aad::InputRef& input : inputs) {
    if (input.tape == nullptr || input.index < 0) {
      throw std::runtime_error("record_batch_program received invalid input");
    }
    if (tape == nullptr) {
      tape = input.tape;
    } else if (tape != input.tape) {
      throw std::runtime_error("record_batch_program inputs must share one tape");
    }
    const aad::Node& node = tape->nodes()[static_cast<std::size_t>(input.index)];
    if (node.op != aad::Op::Input) {
      throw std::runtime_error("record_batch_program inputs must mark tape input nodes");
    }
  }
  for (const aad::OutputRef& output : outputs) {
    if (output.tape == nullptr || output.index < 0) {
      throw std::runtime_error("record_batch_program received invalid output");
    }
    if (tape == nullptr) {
      tape = output.tape;
    } else if (tape != output.tape) {
      throw std::runtime_error("record_batch_program outputs must share one tape");
    }
  }
  if (tape == nullptr || tape->nodes().empty()) {
    throw std::runtime_error("record_batch_program requires a recorded tape");
  }

  BatchTapeProgram program;
  program.nodes = tape->nodes();
  program.input_indices.reserve(inputs.size());
  program.input_names.reserve(inputs.size());
  for (const aad::InputRef& input : inputs) {
    program.input_indices.push_back(input.index);
    program.input_names.push_back(input.name);
  }
  program.output_indices.reserve(outputs.size());
  program.output_names.reserve(outputs.size());
  for (const aad::OutputRef& output : outputs) {
    program.output_indices.push_back(output.index);
    program.output_names.push_back(output.name);
  }
  return program;
}

BatchTapeProgram record_bs_call_program() {
  // Build one representative BS call tape with placeholder values.
  //
  // Important: The *topology* (which node depends on which) is what we keep.
  // For each runtime batch we only replace input node values and replay.
  //
  // This is the "record once" half of the two-step design:
  //   1. run the operator-overloaded BS formula once on an aad::Tape
  //   2. capture the resulting node list + the important node indices
  //   3. hand that frozen program either to:
  //        - the batch tape interpreter (`BatchTapeBSCall`) for forward/reverse
  //        - the ORC lowering path, which translates the same nodes into LLVM IR
  //
  // So this function does not produce results itself. It produces a reusable
  // graph/program description that later execution engines consume.
  aad::Tape tape;
  const aad::Var spot = aad::make_input(tape, 100.0);
  const aad::Var strike = aad::make_input(tape, 100.0);
  const aad::Var rate = aad::make_input(tape, 0.02);
  const aad::Var sigma = aad::make_input(tape, 0.2);
  const aad::Var maturity = aad::make_input(tape, 1.0);
  const aad::Var out = bs::taped_call_price(spot, strike, rate, sigma, maturity);

  // `tape.nodes()` is already topologically ordered because nodes were appended
  // as each operation was recorded. That makes later replay/lowering simple:
  // consumers can walk from node 0..N-1 and know dependencies are ready.
  return record_batch_program(
      {
          spot.mark_as_input("spot"),
          strike.mark_as_input("strike"),
          rate.mark_as_input("rate"),
          sigma.mark_as_input("sigma"),
          maturity.mark_as_input("maturity"),
      },
      {out.mark_as_output("price")});
}

std::string format_batch_tape_program_dot(const BatchTapeProgram& program) {
  auto op_name = [](aad::Op op) -> const char* {
    switch (op) {
      case aad::Op::Input:
        return "Input";
      case aad::Op::Constant:
        return "Constant";
      case aad::Op::Add:
        return "Add";
      case aad::Op::Sub:
        return "Sub";
      case aad::Op::Mul:
        return "Mul";
      case aad::Op::Div:
        return "Div";
      case aad::Op::Log:
        return "Log";
      case aad::Op::Exp:
        return "Exp";
      case aad::Op::Sin:
        return "Sin";
      case aad::Op::Sqrt:
        return "Sqrt";
      case aad::Op::Erf:
        return "Erf";
    }
    return "Unknown";
  };

  auto special_name = [&](int index) -> const std::string* {
    for (std::size_t i = 0; i < program.input_indices.size(); ++i) {
      if (program.input_indices[i] == index && i < program.input_names.size() && !program.input_names[i].empty()) {
        return &program.input_names[i];
      }
    }
    for (std::size_t i = 0; i < program.output_indices.size(); ++i) {
      if (program.output_indices[i] == index && i < program.output_names.size() && !program.output_names[i].empty()) {
        return &program.output_names[i];
      }
    }
    return nullptr;
  };

  auto is_output = [&](int index) -> bool {
    return std::find(program.output_indices.begin(), program.output_indices.end(), index) !=
           program.output_indices.end();
  };

  std::ostringstream out;
  out << "digraph bs_call_tape {\n";
  out << "  rankdir=LR;\n";
  out << "  graph [label=\"Recorded Black-Scholes call tape\", labelloc=t, fontsize=20];\n";
  out << "  node [shape=box, style=\"rounded,filled\", fillcolor=lightgoldenrod1, fontname=\"Menlo\"];\n";
  out << "  edge [fontname=\"Menlo\"];\n";

  for (std::size_t i = 0; i < program.nodes.size(); ++i) {
    const aad::Node& node = program.nodes[i];
    out << "  n" << i << " [label=\"" << i << ": " << op_name(node.op);
    if (const std::string* name = special_name(static_cast<int>(i)); name != nullptr) {
      out << "\\n" << *name;
    }
    if (node.op == aad::Op::Constant) {
      out << "\\nvalue=" << node.value;
    }
    out << "\"";
    if (is_output(static_cast<int>(i))) {
      out << ", fillcolor=lightblue";
    } else if (node.op == aad::Op::Input) {
      out << ", fillcolor=honeydew";
    }
    out << "];\n";
  }

  for (std::size_t i = 0; i < program.nodes.size(); ++i) {
    const aad::Node& node = program.nodes[i];
    if (node.lhs >= 0) {
      out << "  n" << node.lhs << " -> n" << i << " [label=\"lhs\"];\n";
    }
    if (node.rhs >= 0) {
      out << "  n" << node.rhs << " -> n" << i << " [label=\"rhs\"];\n";
    }
  }

  out << "}\n";
  return out.str();
}

namespace {

constexpr double kInvSqrt2 = 0.70710678118654752440;
constexpr double kSqrt2 = 1.41421356237309504880;

using VvNormCdfFn = void (*)(double*, const double*, const int*);

VvNormCdfFn get_vvnormcdf_fn() {
#if defined(__APPLE__)
  static VvNormCdfFn fn = reinterpret_cast<VvNormCdfFn>(dlsym(RTLD_DEFAULT, "vvnormcdf"));
  return fn;
#else
  return nullptr;
#endif
}

#if defined(__aarch64__) && defined(__ARM_NEON)
constexpr bool kCompiledWithNeon = true;
#else
constexpr bool kCompiledWithNeon = false;
#endif

void vector_log(double* dst, const double* src, std::size_t n) {
#if defined(__APPLE__)
  std::size_t offset = 0;
  while (offset < n) {
    const int count = static_cast<int>(
        std::min<std::size_t>(n - offset, static_cast<std::size_t>(INT_MAX)));
    vvlog(dst + offset, src + offset, &count);
    offset += static_cast<std::size_t>(count);
  }
#else
  for (std::size_t i = 0; i < n; ++i) {
    dst[i] = std::log(src[i]);
  }
#endif
}

void vector_exp(double* dst, const double* src, std::size_t n) {
#if defined(__APPLE__)
  std::size_t offset = 0;
  while (offset < n) {
    const int count = static_cast<int>(
        std::min<std::size_t>(n - offset, static_cast<std::size_t>(INT_MAX)));
    vvexp(dst + offset, src + offset, &count);
    offset += static_cast<std::size_t>(count);
  }
#else
  for (std::size_t i = 0; i < n; ++i) {
    dst[i] = std::exp(src[i]);
  }
#endif
}

void vector_sin(double* dst, const double* src, std::size_t n) {
#if defined(__APPLE__)
  std::size_t offset = 0;
  while (offset < n) {
    const int count = static_cast<int>(
        std::min<std::size_t>(n - offset, static_cast<std::size_t>(INT_MAX)));
    vvsin(dst + offset, src + offset, &count);
    offset += static_cast<std::size_t>(count);
  }
#else
  for (std::size_t i = 0; i < n; ++i) {
    dst[i] = std::sin(src[i]);
  }
#endif
}

void vector_cos(double* dst, const double* src, std::size_t n) {
#if defined(__APPLE__)
  std::size_t offset = 0;
  while (offset < n) {
    const int count = static_cast<int>(
        std::min<std::size_t>(n - offset, static_cast<std::size_t>(INT_MAX)));
    vvcos(dst + offset, src + offset, &count);
    offset += static_cast<std::size_t>(count);
  }
#else
  for (std::size_t i = 0; i < n; ++i) {
    dst[i] = std::cos(src[i]);
  }
#endif
}

void vector_sqrt(double* dst, const double* src, std::size_t n) {
#if defined(__APPLE__)
  std::size_t offset = 0;
  while (offset < n) {
    const int count = static_cast<int>(
        std::min<std::size_t>(n - offset, static_cast<std::size_t>(INT_MAX)));
    vvsqrt(dst + offset, src + offset, &count);
    offset += static_cast<std::size_t>(count);
  }
#else
  for (std::size_t i = 0; i < n; ++i) {
    dst[i] = std::sqrt(src[i]);
  }
#endif
}

void vector_normal_cdf(double* dst, const double* src, std::size_t n) {
#if defined(__APPLE__)
  const VvNormCdfFn vvnormcdf_fn = get_vvnormcdf_fn();
  if (vvnormcdf_fn != nullptr) {
    std::size_t offset = 0;
    while (offset < n) {
      const int count = static_cast<int>(
          std::min<std::size_t>(n - offset, static_cast<std::size_t>(INT_MAX)));
      vvnormcdf_fn(dst + offset, src + offset, &count);
      offset += static_cast<std::size_t>(count);
    }
    return;
  }
#endif
  for (std::size_t i = 0; i < n; ++i) {
    dst[i] = 0.5 * (1.0 + std::erf(src[i] * kInvSqrt2));
  }
}

void vector_erf(double* dst, const double* src, std::size_t n) {
#if defined(__APPLE__)
  if (get_vvnormcdf_fn() != nullptr) {
    std::vector<double> scaled(n);
    std::vector<double> cdf(n);
    for (std::size_t i = 0; i < n; ++i) {
      scaled[i] = src[i] * kSqrt2;
    }
    vector_normal_cdf(cdf.data(), scaled.data(), n);
    for (std::size_t i = 0; i < n; ++i) {
      dst[i] = 2.0 * cdf[i] - 1.0;
    }
    return;
  }
#endif
  for (std::size_t i = 0; i < n; ++i) {
    dst[i] = std::erf(src[i]);
  }
}

}  // namespace

BatchTapeWorkspace::BatchTapeWorkspace() {
}

BatchTapeWorkspace::BatchTapeWorkspace(BatchTapeProgram program) {
  load_program(std::move(program));
}

BatchTapeBSCall::BatchTapeBSCall() {
  load_program(record_bs_call_program());
}

BatchTapeBSCall::BatchTapeBSCall(BatchTapeProgram program) {
  load_program(std::move(program));
}

void BatchTapeWorkspace::load_program(BatchTapeProgram program) {
  if (program.nodes.empty() || program.output_indices.empty()) {
    throw std::runtime_error("invalid batch tape program");
  }

  for (int index : program.input_indices) {
    if (index < 0 || static_cast<std::size_t>(index) >= program.nodes.size()) {
      throw std::runtime_error("invalid batch tape input index");
    }
    if (program.nodes[static_cast<std::size_t>(index)].op != aad::Op::Input) {
      throw std::runtime_error("batch tape inputs must map to tape input nodes");
    }
  }
  for (int index : program.output_indices) {
    if (index < 0 || static_cast<std::size_t>(index) >= program.nodes.size()) {
      throw std::runtime_error("invalid batch tape output index");
    }
  }

  // This is the handoff from the "record once" API into the replay engine.
  // From this point on we no longer need operator overloading or an aad::Tape;
  // we just keep the frozen node array plus the indices of the input/output
  // nodes and execute it over many batch lanes.
  nodes_ = std::move(program.nodes);
  input_indices_ = std::move(program.input_indices);
  output_indices_ = std::move(program.output_indices);
  if (batch_size_ > 0) {
    values_.assign(nodes_.size() * batch_size_, 0.0);
    adjoints_.assign(nodes_.size() * batch_size_, 0.0);
    output_seeds_.assign(output_indices_.size() * batch_size_, 0.0);
  }
}

void BatchTapeWorkspace::set_batch_size(std::size_t batch_size) {
  // Allocate SoA storage:
  // values_[node * batch + lane]
  // adjoints_[node * batch + lane]
  batch_size_ = batch_size;
  values_.assign(nodes_.size() * batch_size_, 0.0);
  adjoints_.assign(nodes_.size() * batch_size_, 0.0);
  output_seeds_.assign(output_indices_.size() * batch_size_, 0.0);
}

void BatchTapeWorkspace::set_simd_mode(BatchTapeSimdMode mode) {
  simd_mode_ = mode;
}

BatchTapeSimdMode BatchTapeWorkspace::simd_mode() const {
  return simd_mode_;
}

std::size_t BatchTapeWorkspace::input_count() const {
  return input_indices_.size();
}

std::size_t BatchTapeWorkspace::output_count() const {
  return output_indices_.size();
}

std::size_t BatchTapeWorkspace::offset(std::size_t node_index, std::size_t batch_index) const {
  // Flatten 2D addressing (node, lane) -> 1D vector index.
  return node_index * batch_size_ + batch_index;
}

std::size_t BatchTapeWorkspace::seed_offset(std::size_t output_slot, std::size_t batch_index) const {
  return output_slot * batch_size_ + batch_index;
}

bool BatchTapeWorkspace::simd_available() const {
  return kCompiledWithNeon;
}

bool BatchTapeWorkspace::simd_enabled() const {
  // Auto/ForceOn both enable SIMD when available.
  // ForceOff disables even if instructions are available.
  if (!simd_available()) {
    return false;
  }
  if (simd_mode_ == BatchTapeSimdMode::ForceOff) {
    return false;
  }
  return true;
}

void BatchTapeWorkspace::set_input(std::size_t input_slot, const double* values) {
  if (batch_size_ == 0) {
    throw std::runtime_error("BatchTapeWorkspace requires batch_size > 0");
  }
  if (input_slot >= input_indices_.size()) {
    throw std::runtime_error("BatchTapeWorkspace input slot out of range");
  }
  double* dst = &values_[offset(static_cast<std::size_t>(input_indices_[input_slot]), 0)];
  std::copy(values, values + batch_size_, dst);
}

void BatchTapeWorkspace::set_input(std::size_t input_slot, double value) {
  if (batch_size_ == 0) {
    throw std::runtime_error("BatchTapeWorkspace requires batch_size > 0");
  }
  if (input_slot >= input_indices_.size()) {
    throw std::runtime_error("BatchTapeWorkspace input slot out of range");
  }
  double* dst = &values_[offset(static_cast<std::size_t>(input_indices_[input_slot]), 0)];
  std::fill(dst, dst + batch_size_, value);
}

void BatchTapeWorkspace::set_output_seed(std::size_t output_slot, const double* values) {
  if (batch_size_ == 0) {
    throw std::runtime_error("BatchTapeWorkspace requires batch_size > 0");
  }
  if (output_slot >= output_indices_.size()) {
    throw std::runtime_error("BatchTapeWorkspace output slot out of range");
  }
  double* dst = &output_seeds_[seed_offset(output_slot, 0)];
  std::copy(values, values + batch_size_, dst);
}

void BatchTapeWorkspace::set_output_seed(std::size_t output_slot, double value) {
  if (batch_size_ == 0) {
    throw std::runtime_error("BatchTapeWorkspace requires batch_size > 0");
  }
  if (output_slot >= output_indices_.size()) {
    throw std::runtime_error("BatchTapeWorkspace output slot out of range");
  }
  double* dst = &output_seeds_[seed_offset(output_slot, 0)];
  std::fill(dst, dst + batch_size_, value);
}

void BatchTapeWorkspace::clear_output_seeds() {
  std::fill(output_seeds_.begin(), output_seeds_.end(), 0.0);
}

void BatchTapeWorkspace::forward() {
  if (batch_size_ == 0) {
    throw std::runtime_error("BatchTapeWorkspace requires batch_size > 0");
  }
  forward_pass();
}

void BatchTapeWorkspace::reverse() {
  if (batch_size_ == 0) {
    throw std::runtime_error("BatchTapeWorkspace requires batch_size > 0");
  }
  reverse_pass();
}

const double* BatchTapeWorkspace::input_values(std::size_t input_slot) const {
  if (input_slot >= input_indices_.size()) {
    throw std::runtime_error("BatchTapeWorkspace input slot out of range");
  }
  return &values_[offset(static_cast<std::size_t>(input_indices_[input_slot]), 0)];
}

const double* BatchTapeWorkspace::output_values(std::size_t output_slot) const {
  if (output_slot >= output_indices_.size()) {
    throw std::runtime_error("BatchTapeWorkspace output slot out of range");
  }
  return &values_[offset(static_cast<std::size_t>(output_indices_[output_slot]), 0)];
}

const double* BatchTapeWorkspace::input_adjoints(std::size_t input_slot) const {
  if (input_slot >= input_indices_.size()) {
    throw std::runtime_error("BatchTapeWorkspace input slot out of range");
  }
  return &adjoints_[offset(static_cast<std::size_t>(input_indices_[input_slot]), 0)];
}

const double* BatchTapeWorkspace::output_adjoints(std::size_t output_slot) const {
  if (output_slot >= output_indices_.size()) {
    throw std::runtime_error("BatchTapeWorkspace output slot out of range");
  }
  return &adjoints_[offset(static_cast<std::size_t>(output_indices_[output_slot]), 0)];
}

void BatchTapeWorkspace::forward_pass() {
  // Forward replay computes primal values for every node and every lane.
  //
  // node order is topological because nodes were recorded in expression order.
  // That guarantees operands exist before consumers.
  const bool use_simd = simd_enabled();

  for (std::size_t node_index = 0; node_index < nodes_.size(); ++node_index) {
    const aad::Node& node = nodes_[node_index];
    if (node.op == aad::Op::Input) {
      // Input lane values were already written by price_and_greeks().
      continue;
    }
    if (node.op == aad::Op::Constant) {
      // Constant node broadcasts one scalar across the full batch.
      double* dst = &values_[offset(node_index, 0)];
      std::size_t i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
      if (use_simd) {
        const float64x2_t vv = vdupq_n_f64(node.value);
        for (; i + 1 < batch_size_; i += 2) {
          vst1q_f64(dst + i, vv);
        }
      }
#endif
      for (; i < batch_size_; ++i) {
        dst[i] = node.value;
      }
      continue;
    }

    double* dst = &values_[offset(node_index, 0)];
    const double* lhs = &values_[offset(static_cast<std::size_t>(node.lhs), 0)];
    const double* rhs = node.rhs >= 0 ? &values_[offset(static_cast<std::size_t>(node.rhs), 0)] : nullptr;

    if (node.op == aad::Op::Log) {
      vector_log(dst, lhs, batch_size_);
      continue;
    }
    if (node.op == aad::Op::Exp) {
      vector_exp(dst, lhs, batch_size_);
      continue;
    }
    if (node.op == aad::Op::Sin) {
      vector_sin(dst, lhs, batch_size_);
      continue;
    }
    if (node.op == aad::Op::Sqrt) {
      vector_sqrt(dst, lhs, batch_size_);
      continue;
    }
    if (node.op == aad::Op::Erf) {
      vector_erf(dst, lhs, batch_size_);
      continue;
    }

    std::size_t i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    if (use_simd) {
      // SIMD fast path for arithmetic ops only.
      // Transcendentals stay scalar because portable vector libm is not used.
      switch (node.op) {
        case aad::Op::Add:
          for (; i + 1 < batch_size_; i += 2) {
            vst1q_f64(dst + i, vaddq_f64(vld1q_f64(lhs + i), vld1q_f64(rhs + i)));
          }
          break;
        case aad::Op::Sub:
          for (; i + 1 < batch_size_; i += 2) {
            vst1q_f64(dst + i, vsubq_f64(vld1q_f64(lhs + i), vld1q_f64(rhs + i)));
          }
          break;
        case aad::Op::Mul:
          for (; i + 1 < batch_size_; i += 2) {
            vst1q_f64(dst + i, vmulq_f64(vld1q_f64(lhs + i), vld1q_f64(rhs + i)));
          }
          break;
        case aad::Op::Div:
          for (; i + 1 < batch_size_; i += 2) {
            vst1q_f64(dst + i, vdivq_f64(vld1q_f64(lhs + i), vld1q_f64(rhs + i)));
          }
          break;
        case aad::Op::Log:
        case aad::Op::Exp:
        case aad::Op::Sin:
        case aad::Op::Sqrt:
        case aad::Op::Erf:
        case aad::Op::Input:
        case aad::Op::Constant:
          break;
      }
    }
#endif
    for (; i < batch_size_; ++i) {
      // Scalar tail path handles:
      // - leftover lane when batch size is odd
      // - all transcendental operations
      switch (node.op) {
        case aad::Op::Add:
          dst[i] = lhs[i] + rhs[i];
          break;
        case aad::Op::Sub:
          dst[i] = lhs[i] - rhs[i];
          break;
        case aad::Op::Mul:
          dst[i] = lhs[i] * rhs[i];
          break;
        case aad::Op::Div:
          dst[i] = lhs[i] / rhs[i];
          break;
        case aad::Op::Log:
          dst[i] = std::log(lhs[i]);
          break;
        case aad::Op::Exp:
          dst[i] = std::exp(lhs[i]);
          break;
        case aad::Op::Sin:
          dst[i] = std::sin(lhs[i]);
          break;
        case aad::Op::Sqrt:
          dst[i] = std::sqrt(lhs[i]);
          break;
        case aad::Op::Erf:
          dst[i] = std::erf(lhs[i]);
          break;
        case aad::Op::Input:
        case aad::Op::Constant:
          break;
      }
    }
  }
}

void BatchTapeWorkspace::reverse_pass() {
  // Reverse replay computes adjoints (sensitivities) for each lane.
  //
  // Steps:
  // 1) zero all adjoints
  // 2) seed output node adjoints from the workspace output-seed buffers
  // 3) walk nodes backward and apply local derivative rules lane-wise
  const bool use_simd = simd_enabled();
  std::vector<double> erf_exp_arg;
  std::vector<double> erf_exp_val;
  std::vector<double> sin_cos_val;
  std::fill(adjoints_.begin(), adjoints_.end(), 0.0);
  for (std::size_t output_slot = 0; output_slot < output_indices_.size(); ++output_slot) {
    const int output_index = output_indices_[output_slot];
    const double* seeds = &output_seeds_[seed_offset(output_slot, 0)];
    double* adj_output = &adjoints_[offset(static_cast<std::size_t>(output_index), 0)];
    for (std::size_t i = 0; i < batch_size_; ++i) {
      adj_output[i] += seeds[i];
    }
  }

  for (int node_index = static_cast<int>(nodes_.size()) - 1; node_index >= 0; --node_index) {
    const aad::Node& node = nodes_[static_cast<std::size_t>(node_index)];
    if (node.op == aad::Op::Input || node.op == aad::Op::Constant) {
      continue;
    }

    double* adj_dst = &adjoints_[offset(static_cast<std::size_t>(node_index), 0)];
    double* adj_lhs = &adjoints_[offset(static_cast<std::size_t>(node.lhs), 0)];
    double* adj_rhs =
        node.rhs >= 0 ? &adjoints_[offset(static_cast<std::size_t>(node.rhs), 0)] : nullptr;
    const double* val_lhs = &values_[offset(static_cast<std::size_t>(node.lhs), 0)];
    const double* val_rhs =
        node.rhs >= 0 ? &values_[offset(static_cast<std::size_t>(node.rhs), 0)] : nullptr;
    const double* val_dst = &values_[offset(static_cast<std::size_t>(node_index), 0)];

    if (node.op == aad::Op::Erf) {
      // d/dx erf(x) = 2/sqrt(pi) * exp(-x^2). Batch the exp evaluation.
      erf_exp_arg.resize(batch_size_);
      erf_exp_val.resize(batch_size_);
      for (std::size_t i = 0; i < batch_size_; ++i) {
        erf_exp_arg[i] = -(val_lhs[i] * val_lhs[i]);
      }
      vector_exp(erf_exp_val.data(), erf_exp_arg.data(), batch_size_);
      for (std::size_t i = 0; i < batch_size_; ++i) {
        adj_lhs[i] += adj_dst[i] * 1.1283791670955126 * erf_exp_val[i];
      }
      continue;
    }

    if (node.op == aad::Op::Sin) {
      sin_cos_val.resize(batch_size_);
      vector_cos(sin_cos_val.data(), val_lhs, batch_size_);
      for (std::size_t i = 0; i < batch_size_; ++i) {
        adj_lhs[i] += adj_dst[i] * sin_cos_val[i];
      }
      continue;
    }

    std::size_t i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    if (use_simd) {
      // SIMD reverse kernels for arithmetic nodes.
      // These are the lane-parallel analogs of scalar chain-rule updates.
      switch (node.op) {
        case aad::Op::Add:
          for (; i + 1 < batch_size_; i += 2) {
            const float64x2_t v_adj = vld1q_f64(adj_dst + i);
            vst1q_f64(adj_lhs + i, vaddq_f64(vld1q_f64(adj_lhs + i), v_adj));
            vst1q_f64(adj_rhs + i, vaddq_f64(vld1q_f64(adj_rhs + i), v_adj));
          }
          break;
        case aad::Op::Sub:
          for (; i + 1 < batch_size_; i += 2) {
            const float64x2_t v_adj = vld1q_f64(adj_dst + i);
            vst1q_f64(adj_lhs + i, vaddq_f64(vld1q_f64(adj_lhs + i), v_adj));
            vst1q_f64(adj_rhs + i, vsubq_f64(vld1q_f64(adj_rhs + i), v_adj));
          }
          break;
        case aad::Op::Mul:
          for (; i + 1 < batch_size_; i += 2) {
            const float64x2_t v_adj = vld1q_f64(adj_dst + i);
            vst1q_f64(
                adj_lhs + i,
                vaddq_f64(vld1q_f64(adj_lhs + i), vmulq_f64(v_adj, vld1q_f64(val_rhs + i))));
            vst1q_f64(
                adj_rhs + i,
                vaddq_f64(vld1q_f64(adj_rhs + i), vmulq_f64(v_adj, vld1q_f64(val_lhs + i))));
          }
          break;
        case aad::Op::Div:
          for (; i + 1 < batch_size_; i += 2) {
            const float64x2_t v_adj = vld1q_f64(adj_dst + i);
            const float64x2_t v_lhs = vld1q_f64(val_lhs + i);
            const float64x2_t v_rhs = vld1q_f64(val_rhs + i);
            vst1q_f64(
                adj_lhs + i, vaddq_f64(vld1q_f64(adj_lhs + i), vdivq_f64(v_adj, v_rhs)));
            const float64x2_t rhs_sq = vmulq_f64(v_rhs, v_rhs);
            const float64x2_t rhs_term = vdivq_f64(vmulq_f64(v_adj, v_lhs), rhs_sq);
            vst1q_f64(adj_rhs + i, vsubq_f64(vld1q_f64(adj_rhs + i), rhs_term));
          }
          break;
        case aad::Op::Log:
        case aad::Op::Exp:
        case aad::Op::Sin:
        case aad::Op::Sqrt:
        case aad::Op::Erf:
        case aad::Op::Input:
        case aad::Op::Constant:
          break;
      }
    }
#endif
    for (; i < batch_size_; ++i) {
      const double adj = adj_dst[i];
      if (adj == 0.0) {
        // Sparse optimization: if this lane has no output sensitivity at this
        // node, there is no contribution to propagate.
        continue;
      }

      switch (node.op) {
        case aad::Op::Add:
          adj_lhs[i] += adj;
          adj_rhs[i] += adj;
          break;
        case aad::Op::Sub:
          adj_lhs[i] += adj;
          adj_rhs[i] -= adj;
          break;
        case aad::Op::Mul:
          adj_lhs[i] += adj * val_rhs[i];
          adj_rhs[i] += adj * val_lhs[i];
          break;
        case aad::Op::Div:
          adj_lhs[i] += adj / val_rhs[i];
          adj_rhs[i] -= adj * val_lhs[i] / (val_rhs[i] * val_rhs[i]);
          break;
        case aad::Op::Log:
          adj_lhs[i] += adj / val_lhs[i];
          break;
        case aad::Op::Exp:
          adj_lhs[i] += adj * val_dst[i];
          break;
        case aad::Op::Sin:
          adj_lhs[i] += adj * std::cos(val_lhs[i]);
          break;
        case aad::Op::Sqrt:
          adj_lhs[i] += adj * 0.5 / val_dst[i];
          break;
        case aad::Op::Erf:
          adj_lhs[i] += adj * 1.1283791670955126 * std::exp(-(val_lhs[i] * val_lhs[i]));
          break;
        case aad::Op::Input:
        case aad::Op::Constant:
          break;
      }
    }
  }
}

void BatchTapeBSCall::set_batch_size(std::size_t batch_size) {
  workspace_.set_batch_size(batch_size);
}

void BatchTapeBSCall::set_simd_mode(BatchTapeSimdMode mode) {
  workspace_.set_simd_mode(mode);
}

BatchTapeSimdMode BatchTapeBSCall::simd_mode() const {
  return workspace_.simd_mode();
}

void BatchTapeBSCall::load_program(BatchTapeProgram program) {
  if (program.input_indices.size() < 5 || program.output_indices.empty()) {
    throw std::runtime_error("BatchTapeBSCall requires a BS-style program");
  }
  workspace_.load_program(std::move(program));
}

void BatchTapeBSCall::price_and_greeks(
    const double* spot,
    const double* strike,
    const double* rate,
    const double* sigma,
    const double* maturity,
    double* out_price,
    double* out_delta,
    double* out_vega,
    double* out_rho) {
  workspace_.set_input(0, spot);
  workspace_.set_input(1, strike);
  workspace_.set_input(2, rate);
  workspace_.set_input(3, sigma);
  workspace_.set_input(4, maturity);
  workspace_.forward();
  workspace_.clear_output_seeds();
  workspace_.set_output_seed(0, 1.0);
  workspace_.reverse();

  const double* price = workspace_.output_values(0);
  const double* delta = workspace_.input_adjoints(0);
  const double* vega = workspace_.input_adjoints(3);
  const double* rho = workspace_.input_adjoints(2);
  const std::size_t n = workspace_.stats().batch_size;
  std::copy(price, price + n, out_price);
  std::copy(delta, delta + n, out_delta);
  std::copy(vega, vega + n, out_vega);
  std::copy(rho, rho + n, out_rho);
}

BatchTapeStats BatchTapeWorkspace::stats() const {
  // Approximate memory counts only values + adjoints buffers.
  // (Node metadata is comparatively tiny and batch-size independent.)
  const std::size_t values_count = values_.size();
  const std::size_t adjoints_count = adjoints_.size();
  return BatchTapeStats{
      nodes_.size(),
      batch_size_,
      values_count,
      adjoints_count,
      (values_count + adjoints_count + output_seeds_.size()) * sizeof(double),
      simd_available(),
      simd_enabled()};
}

BatchTapeStats BatchTapeBSCall::stats() const {
  return workspace_.stats();
}

}  // namespace bs
