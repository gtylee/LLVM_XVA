#include "llvm_codegen.hpp"

#include "batch_tape.hpp"
#include "bs_formula.hpp"
#include "monte_carlo.hpp"

#include <dlfcn.h>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <utility>

#if defined(BS_LLVM_AAD_HAS_REAL_LLVM)
#include <llvm/ExecutionEngine/JITSymbol.h>
#include <llvm/ExecutionEngine/Orc/Core.h>
#include <llvm/ExecutionEngine/Orc/ExecutionUtils.h>
#include <llvm/ExecutionEngine/Orc/LLJIT.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/Passes/PassBuilder.h>
#include <llvm/Support/DynamicLibrary.h>
#include <llvm/Support/Error.h>
#include <llvm/Support/TargetSelect.h>
#include <llvm/Support/raw_ostream.h>
#endif

namespace bs {
namespace {

namespace fs = std::filesystem;

struct ArtifactSet {
  fs::path src_path;
  fs::path ir_path;
  fs::path dylib_path;
  fs::path log_path;
};

std::string escape_shell_arg(const std::string& path) {
  std::string out;
  out.reserve(path.size() + 2);
  out.push_back('"');
  for (char c : path) {
    if (c == '"' || c == '\\') {
      out.push_back('\\');
    }
    out.push_back(c);
  }
  out.push_back('"');
  return out;
}

std::string make_unique_suffix() {
  const auto now = std::chrono::high_resolution_clock::now().time_since_epoch().count();
  std::ostringstream oss;
  oss << static_cast<unsigned long long>(now);
  return oss.str();
}

[[maybe_unused]] bool write_text_file(const fs::path& path, const std::string& text) {
  std::ofstream out(path);
  if (!out) {
    return false;
  }
  out << text;
  return true;
}

ArtifactSet make_artifacts(const fs::path& out_root, const std::string& stem, bool with_source) {
  const std::string suffix = make_unique_suffix();
  ArtifactSet a;
  if (with_source) {
    a.src_path = out_root / (stem + "_" + suffix + ".cpp");
  }
  a.ir_path = out_root / (stem + "_" + suffix + ".ll");
  a.dylib_path = out_root / (stem + "_" + suffix + ".dylib");
  a.log_path = out_root / (stem + "_" + suffix + ".log");
  return a;
}

std::string generated_source() {
  return R"(#include <cmath>
#include <cstddef>
#include <limits>

namespace {
inline double normal_cdf(double x) {
  return 0.5 * (1.0 + std::erf(x * 0.70710678118654752440));
}
}  // namespace

extern "C" void bs_call_batch_kernel(
    const double* spot,
    const double* strike,
    const double* rate,
    const double* sigma,
    const double* maturity,
    double* out,
    std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) {
    const double s = spot[i];
    const double k = strike[i];
    const double r = rate[i];
    const double v = sigma[i];
    const double t = maturity[i];

    if (!std::isfinite(s) || !std::isfinite(k) || !std::isfinite(r) ||
        !std::isfinite(v) || !std::isfinite(t) || s <= 0.0 || k <= 0.0) {
      out[i] = std::numeric_limits<double>::quiet_NaN();
      continue;
    }
    if (t <= 0.0) {
      out[i] = std::fmax(s - k, 0.0);
      continue;
    }
    if (v <= 0.0) {
      out[i] = std::fmax(s - k * std::exp(-r * t), 0.0);
      continue;
    }

    const double sqrt_t = std::sqrt(t);
    const double sigma_sqrt_t = v * sqrt_t;
    const double d1 = (std::log(s / k) + (r + 0.5 * v * v) * t) / sigma_sqrt_t;
    const double d2 = d1 - sigma_sqrt_t;
    out[i] = s * normal_cdf(d1) - k * std::exp(-r * t) * normal_cdf(d2);
  }
}
)";
}

std::string generated_mc_source() {
  return R"(#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#endif

namespace {
constexpr double kTwoPi = 6.283185307179586476925286766559;
constexpr double kInv2Pow64 = 5.4210108624275221700372640043497e-20;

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

inline std::uint64_t rotl(const std::uint64_t x, int k) {
  return (x << k) | (x >> (64 - k));
}

class SplitMix64 {
 public:
  explicit SplitMix64(std::uint64_t seed) : state_(seed) {}
  std::uint64_t next() {
    std::uint64_t z = (state_ += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
 private:
  std::uint64_t state_;
};

class Xoshiro256StarStar {
 public:
  explicit Xoshiro256StarStar(std::uint64_t seed) {
    SplitMix64 sm(seed);
    s0_ = sm.next();
    s1_ = sm.next();
    s2_ = sm.next();
    s3_ = sm.next();
  }
  std::uint64_t next_u64() {
    const std::uint64_t result = rotl(s1_ * 5ULL, 7) * 9ULL;
    const std::uint64_t t = s1_ << 17;
    s2_ ^= s0_;
    s3_ ^= s1_;
    s1_ ^= s2_;
    s0_ ^= s3_;
    s2_ ^= t;
    s3_ = rotl(s3_, 45);
    return result;
  }
  double next_uniform_open01() {
    return (static_cast<double>(next_u64()) + 0.5) * kInv2Pow64;
  }
 private:
  std::uint64_t s0_ = 0;
  std::uint64_t s1_ = 0;
  std::uint64_t s2_ = 0;
  std::uint64_t s3_ = 0;
};

class BoxMullerNormal {
 public:
  explicit BoxMullerNormal(Xoshiro256StarStar& rng) : rng_(rng) {}
  double next() {
    if (has_spare_) {
      has_spare_ = false;
      return spare_;
    }
    const double u1 = rng_.next_uniform_open01();
    const double u2 = rng_.next_uniform_open01();
    const double r = std::sqrt(-2.0 * std::log(u1));
    const double theta = kTwoPi * u2;
    spare_ = r * std::sin(theta);
    has_spare_ = true;
    return r * std::cos(theta);
  }
 private:
  Xoshiro256StarStar& rng_;
  bool has_spare_ = false;
  double spare_ = 0.0;
};
}  // namespace

extern "C" void bs_mc_call_batch_kernel(
    const double* spot,
    const double* strike,
    const double* rate,
    const double* sigma,
    const double* maturity,
    double* out,
    std::size_t n,
    std::size_t paths_per_option,
    unsigned long long seed) {
  Xoshiro256StarStar rng(seed);
  BoxMullerNormal normal(rng);
  std::vector<double> exp_args(paths_per_option);
  std::vector<double> exp_vals(paths_per_option);

  for (std::size_t i = 0; i < n; ++i) {
    const double s = spot[i];
    const double k = strike[i];
    const double r = rate[i];
    const double v = sigma[i];
    const double t = maturity[i];

    if (!std::isfinite(s) || !std::isfinite(k) || !std::isfinite(r) ||
        !std::isfinite(v) || !std::isfinite(t) || s <= 0.0 || k <= 0.0 || paths_per_option == 0) {
      out[i] = std::numeric_limits<double>::quiet_NaN();
      continue;
    }
    if (t <= 0.0) {
      out[i] = std::fmax(s - k, 0.0);
      continue;
    }
    if (v <= 0.0) {
      out[i] = std::fmax(s - k * std::exp(-r * t), 0.0);
      continue;
    }

    const double discount = std::exp(-r * t);
    const double drift = (r - 0.5 * v * v) * t;
    const double vol = v * std::sqrt(t);

    double sum_payoff = 0.0;
    const std::size_t pairs = paths_per_option / 2;
    for (std::size_t p = 0; p < pairs; ++p) {
      const double z = normal.next();
      exp_args[2 * p] = drift + vol * z;
      exp_args[2 * p + 1] = drift - vol * z;
    }
    if (paths_per_option % 2 != 0) {
      const double z = normal.next();
      exp_args[2 * pairs] = drift + vol * z;
    }

    vector_exp(exp_vals.data(), exp_args.data(), paths_per_option);

    for (std::size_t p = 0; p < pairs; ++p) {
      const double st_pos = s * exp_vals[2 * p];
      const double st_neg = s * exp_vals[2 * p + 1];
      sum_payoff += std::fmax(st_pos - k, 0.0);
      sum_payoff += std::fmax(st_neg - k, 0.0);
    }
    if (paths_per_option % 2 != 0) {
      const double st = s * exp_vals[2 * pairs];
      sum_payoff += std::fmax(st - k, 0.0);
    }

    out[i] = discount * (sum_payoff / static_cast<double>(paths_per_option));
  }
}
)";
}

extern "C" void bs_orc_mc_call_batch_host(
    const double* spot,
    const double* strike,
    const double* rate,
    const double* sigma,
    const double* maturity,
    double* out,
    std::size_t n,
    std::size_t paths_per_option,
    unsigned long long seed) {
  bs::mc_call_batch(spot, strike, rate, sigma, maturity, out, n, paths_per_option, seed);
}

#if defined(BS_LLVM_AAD_HAS_REAL_LLVM)

struct OrcBatchKernelState {
  std::unique_ptr<llvm::orc::LLJIT> jit;
};

struct OrcCallKernelState {
  std::unique_ptr<llvm::orc::LLJIT> jit;
};

struct OrcMcKernelState {
  std::unique_ptr<llvm::orc::LLJIT> jit;
};

void initialize_orc_runtime_once() {
  // ORC needs the native target + assembler pieces registered before LLJIT can
  // emit code for the current machine. Loading the current process also makes
  // libm / system symbols (e.g. log/exp/erf) visible for symbol resolution.
  static const bool initialized = []() {
    llvm::InitializeNativeTarget();
    llvm::InitializeNativeTargetAsmPrinter();
    llvm::InitializeNativeTargetAsmParser();
    llvm::sys::DynamicLibrary::LoadLibraryPermanently(nullptr);
    return true;
  }();
  (void)initialized;
}

void optimize_module(llvm::Module& module) {
  llvm::LoopAnalysisManager lam;
  llvm::FunctionAnalysisManager fam;
  llvm::CGSCCAnalysisManager cgam;
  llvm::ModuleAnalysisManager mam;
  llvm::PassBuilder pb;
  pb.registerModuleAnalyses(mam);
  pb.registerCGSCCAnalyses(cgam);
  pb.registerFunctionAnalyses(fam);
  pb.registerLoopAnalyses(lam);
  pb.crossRegisterProxies(lam, fam, cgam, mam);
  llvm::ModulePassManager mpm = pb.buildPerModuleDefaultPipeline(llvm::OptimizationLevel::O3);
  mpm.run(module, mam);
}

llvm::FunctionCallee get_unary_libm_decl(llvm::Module& module, const char* name, llvm::Type* double_ty) {
  return module.getOrInsertFunction(
      name, llvm::FunctionType::get(double_ty, {double_ty}, false));
}

std::vector<llvm::Value*> lower_recorded_program_values(
    llvm::Module& module,
    llvm::IRBuilder<>& b,
    const BatchTapeProgram& program,
    const std::vector<llvm::Value*>& inputs) {
  // This is the key "tape -> LLVM" bridge for recorded programs.
  //
  // A BatchTapeProgram gives us a frozen tape-like program:
  //   - a topologically ordered list of nodes
  //   - an op code for each node
  //   - lhs/rhs input indices
  //   - one or more input slots and output slots
  //
  // Here we replay that recorded program, but instead of computing doubles we
  // compute LLVM IR Values. You can think of `values[node_index]` as the IR
  // equivalent of "the value produced by this tape node".
  llvm::Type* double_ty = llvm::Type::getDoubleTy(module.getContext());
  const llvm::FunctionCallee log_fn = get_unary_libm_decl(module, "log", double_ty);
  const llvm::FunctionCallee exp_fn = get_unary_libm_decl(module, "exp", double_ty);
  const llvm::FunctionCallee sin_fn = get_unary_libm_decl(module, "sin", double_ty);
  const llvm::FunctionCallee sqrt_fn = get_unary_libm_decl(module, "sqrt", double_ty);
  const llvm::FunctionCallee erf_fn = get_unary_libm_decl(module, "erf", double_ty);

  // One IR Value* slot per recorded node.
  std::vector<llvm::Value*> values(program.nodes.size(), nullptr);

  if (inputs.size() != program.input_indices.size()) {
    throw std::runtime_error("input count does not match recorded program");
  }
  for (std::size_t input_slot = 0; input_slot < inputs.size(); ++input_slot) {
    values[static_cast<std::size_t>(program.input_indices[input_slot])] = inputs[input_slot];
  }

  // Replay every recorded node in order and build the corresponding LLVM IR.
  //
  // Because the tape/program is topologically ordered, when we reach a node its
  // operand nodes have already been lowered and stored in `values[...]`.
  for (std::size_t node_index = 0; node_index < program.nodes.size(); ++node_index) {
    if (values[node_index] != nullptr) {
      continue;
    }

    const aad::Node& node = program.nodes[node_index];
    switch (node.op) {
      case aad::Op::Input:
        break;
      case aad::Op::Constant:
        values[node_index] = llvm::ConstantFP::get(double_ty, node.value);
        break;
      case aad::Op::Add:
        values[node_index] = b.CreateFAdd(
            values[static_cast<std::size_t>(node.lhs)],
            values[static_cast<std::size_t>(node.rhs)]);
        break;
      case aad::Op::Sub:
        values[node_index] = b.CreateFSub(
            values[static_cast<std::size_t>(node.lhs)],
            values[static_cast<std::size_t>(node.rhs)]);
        break;
      case aad::Op::Mul:
        values[node_index] = b.CreateFMul(
            values[static_cast<std::size_t>(node.lhs)],
            values[static_cast<std::size_t>(node.rhs)]);
        break;
      case aad::Op::Div:
        values[node_index] = b.CreateFDiv(
            values[static_cast<std::size_t>(node.lhs)],
            values[static_cast<std::size_t>(node.rhs)]);
        break;
      case aad::Op::Log:
        values[node_index] = b.CreateCall(log_fn, {values[static_cast<std::size_t>(node.lhs)]});
        break;
      case aad::Op::Exp:
        values[node_index] = b.CreateCall(exp_fn, {values[static_cast<std::size_t>(node.lhs)]});
        break;
      case aad::Op::Sin:
        values[node_index] = b.CreateCall(sin_fn, {values[static_cast<std::size_t>(node.lhs)]});
        break;
      case aad::Op::Sqrt:
        values[node_index] = b.CreateCall(sqrt_fn, {values[static_cast<std::size_t>(node.lhs)]});
        break;
      case aad::Op::Erf:
        values[node_index] = b.CreateCall(erf_fn, {values[static_cast<std::size_t>(node.lhs)]});
        break;
    }
  }

  return values;
}

llvm::Value* lower_recorded_bs_value(
    llvm::Module& module,
    llvm::IRBuilder<>& b,
    const BatchTapeProgram& program,
    llvm::Value* spot,
    llvm::Value* strike,
    llvm::Value* rate,
    llvm::Value* sigma,
    llvm::Value* maturity) {
  const std::vector<llvm::Value*> values =
      lower_recorded_program_values(module, b, program, {spot, strike, rate, sigma, maturity});
  return values[static_cast<std::size_t>(program.output_indices.front())];
}

std::unique_ptr<llvm::Module> build_bs_orc_module(llvm::LLVMContext& ctx, const llvm::DataLayout& dl) {
  // Build one LLVM module containing a single exported batch function:
  //
  //   extern "C" void bs_call_batch_kernel(..., std::size_t n)
  //
  // The body is:
  //   for i in [0, n):
  //     load one option's inputs from the SoA arrays
  //     lower/replay the recorded BS program for that option
  //     store the final price
  auto module = std::make_unique<llvm::Module>("bs_call_batch_orc", ctx);
  module->setDataLayout(dl);

  llvm::IRBuilder<> b(ctx);
  llvm::Type* void_ty = llvm::Type::getVoidTy(ctx);
  llvm::Type* double_ty = llvm::Type::getDoubleTy(ctx);
  llvm::Type* double_ptr_ty = llvm::PointerType::getUnqual(double_ty);
  llvm::Type* size_ty = llvm::Type::getInt64Ty(ctx);

  // Step 1: record the closed-form BS expression into the same small program
  // representation used by the batch tape path.
  const BatchTapeProgram program = record_bs_call_program();

  llvm::FunctionType* fn_ty = llvm::FunctionType::get(
      void_ty,
      {double_ptr_ty, double_ptr_ty, double_ptr_ty, double_ptr_ty, double_ptr_ty, double_ptr_ty, size_ty},
      false);
  llvm::Function* fn =
      llvm::Function::Create(fn_ty, llvm::GlobalValue::ExternalLinkage, "bs_call_batch_kernel", module.get());

  // Step 2: bind the exported function's raw arguments to named SSA values.
  auto arg_it = fn->arg_begin();
  llvm::Value* spot = arg_it++;
  spot->setName("spot");
  llvm::Value* strike = arg_it++;
  strike->setName("strike");
  llvm::Value* rate = arg_it++;
  rate->setName("rate");
  llvm::Value* sigma = arg_it++;
  sigma->setName("sigma");
  llvm::Value* maturity = arg_it++;
  maturity->setName("maturity");
  llvm::Value* out = arg_it++;
  out->setName("out");
  llvm::Value* n = arg_it++;
  n->setName("n");

  llvm::BasicBlock* entry_bb = llvm::BasicBlock::Create(ctx, "entry", fn);
  llvm::BasicBlock* loop_cond_bb = llvm::BasicBlock::Create(ctx, "loop.cond", fn);
  llvm::BasicBlock* loop_body_bb = llvm::BasicBlock::Create(ctx, "loop.body", fn);
  llvm::BasicBlock* loop_inc_bb = llvm::BasicBlock::Create(ctx, "loop.inc", fn);
  llvm::BasicBlock* exit_bb = llvm::BasicBlock::Create(ctx, "exit", fn);

  // Step 3: create a plain scalar loop over the batch.
  b.SetInsertPoint(entry_bb);
  b.CreateBr(loop_cond_bb);

  b.SetInsertPoint(loop_cond_bb);
  llvm::PHINode* i = b.CreatePHI(size_ty, 2, "i");
  i->addIncoming(llvm::ConstantInt::get(size_ty, 0), entry_bb);
  llvm::Value* keep_going = b.CreateICmpULT(i, n);
  b.CreateCondBr(keep_going, loop_body_bb, exit_bb);

  b.SetInsertPoint(loop_body_bb);
  llvm::Value* s_ptr = b.CreateInBoundsGEP(double_ty, spot, i);
  llvm::Value* k_ptr = b.CreateInBoundsGEP(double_ty, strike, i);
  llvm::Value* r_ptr = b.CreateInBoundsGEP(double_ty, rate, i);
  llvm::Value* v_ptr = b.CreateInBoundsGEP(double_ty, sigma, i);
  llvm::Value* t_ptr = b.CreateInBoundsGEP(double_ty, maturity, i);
  llvm::Value* out_ptr = b.CreateInBoundsGEP(double_ty, out, i);

  llvm::Value* s = b.CreateLoad(double_ty, s_ptr);
  llvm::Value* k = b.CreateLoad(double_ty, k_ptr);
  llvm::Value* r = b.CreateLoad(double_ty, r_ptr);
  llvm::Value* v = b.CreateLoad(double_ty, v_ptr);
  llvm::Value* t = b.CreateLoad(double_ty, t_ptr);

  // Step 4: this is where the recorded tape program becomes LLVM IR for one
  // option. The helper above walks the recorded nodes and emits the arithmetic /
  // libm calls directly into this loop body.
  llvm::Value* price = lower_recorded_bs_value(*module, b, program, s, k, r, v, t);
  b.CreateStore(price, out_ptr);
  b.CreateBr(loop_inc_bb);

  b.SetInsertPoint(loop_inc_bb);
  llvm::Value* next_i = b.CreateAdd(i, llvm::ConstantInt::get(size_ty, 1));
  b.CreateBr(loop_cond_bb);
  i->addIncoming(next_i, loop_inc_bb);

  b.SetInsertPoint(exit_bb);
  b.CreateRetVoid();

  return module;
}

std::unique_ptr<llvm::Module> build_batch_orc_module(
    llvm::LLVMContext& ctx, const llvm::DataLayout& dl, const BatchTapeProgram& program) {
  auto module = std::make_unique<llvm::Module>("batch_tape_forward_orc", ctx);
  module->setDataLayout(dl);

  llvm::IRBuilder<> b(ctx);
  llvm::Type* void_ty = llvm::Type::getVoidTy(ctx);
  llvm::Type* double_ty = llvm::Type::getDoubleTy(ctx);
  llvm::Type* double_ptr_ty = llvm::PointerType::getUnqual(double_ty);
  llvm::Type* double_ptr_ptr_ty = llvm::PointerType::getUnqual(double_ptr_ty);
  llvm::Type* size_ty = llvm::Type::getInt64Ty(ctx);

  llvm::FunctionType* fn_ty = llvm::FunctionType::get(
      void_ty, {double_ptr_ptr_ty, double_ptr_ptr_ty, size_ty}, false);
  llvm::Function* fn = llvm::Function::Create(
      fn_ty, llvm::GlobalValue::ExternalLinkage, "batch_tape_forward_kernel", module.get());

  auto arg_it = fn->arg_begin();
  llvm::Value* inputs = arg_it++;
  inputs->setName("inputs");
  llvm::Value* outputs = arg_it++;
  outputs->setName("outputs");
  llvm::Value* n = arg_it++;
  n->setName("n");

  llvm::BasicBlock* entry_bb = llvm::BasicBlock::Create(ctx, "entry", fn);
  llvm::BasicBlock* loop_cond_bb = llvm::BasicBlock::Create(ctx, "loop.cond", fn);
  llvm::BasicBlock* loop_body_bb = llvm::BasicBlock::Create(ctx, "loop.body", fn);
  llvm::BasicBlock* loop_inc_bb = llvm::BasicBlock::Create(ctx, "loop.inc", fn);
  llvm::BasicBlock* exit_bb = llvm::BasicBlock::Create(ctx, "exit", fn);

  b.SetInsertPoint(entry_bb);
  b.CreateBr(loop_cond_bb);

  b.SetInsertPoint(loop_cond_bb);
  llvm::PHINode* i = b.CreatePHI(size_ty, 2, "i");
  i->addIncoming(llvm::ConstantInt::get(size_ty, 0), entry_bb);
  llvm::Value* keep_going = b.CreateICmpULT(i, n);
  b.CreateCondBr(keep_going, loop_body_bb, exit_bb);

  b.SetInsertPoint(loop_body_bb);
  std::vector<llvm::Value*> input_values;
  input_values.reserve(program.input_indices.size());
  for (std::size_t input_slot = 0; input_slot < program.input_indices.size(); ++input_slot) {
    llvm::Value* input_slot_index = llvm::ConstantInt::get(size_ty, input_slot);
    llvm::Value* input_array_ptr_ptr = b.CreateInBoundsGEP(double_ptr_ty, inputs, input_slot_index);
    llvm::Value* input_array_ptr = b.CreateLoad(double_ptr_ty, input_array_ptr_ptr);
    llvm::Value* input_value_ptr = b.CreateInBoundsGEP(double_ty, input_array_ptr, i);
    input_values.push_back(b.CreateLoad(double_ty, input_value_ptr));
  }

  const std::vector<llvm::Value*> values = lower_recorded_program_values(*module, b, program, input_values);
  for (std::size_t output_slot = 0; output_slot < program.output_indices.size(); ++output_slot) {
    llvm::Value* output_slot_index = llvm::ConstantInt::get(size_ty, output_slot);
    llvm::Value* output_array_ptr_ptr = b.CreateInBoundsGEP(double_ptr_ty, outputs, output_slot_index);
    llvm::Value* output_array_ptr = b.CreateLoad(double_ptr_ty, output_array_ptr_ptr);
    llvm::Value* output_value_ptr = b.CreateInBoundsGEP(double_ty, output_array_ptr, i);
    b.CreateStore(values[static_cast<std::size_t>(program.output_indices[output_slot])], output_value_ptr);
  }
  b.CreateBr(loop_inc_bb);

  b.SetInsertPoint(loop_inc_bb);
  llvm::Value* next_i = b.CreateAdd(i, llvm::ConstantInt::get(size_ty, 1));
  b.CreateBr(loop_cond_bb);
  i->addIncoming(next_i, loop_inc_bb);

  b.SetInsertPoint(exit_bb);
  b.CreateRetVoid();

  return module;
}

std::unique_ptr<llvm::Module> build_mc_orc_module(llvm::LLVMContext& ctx, const llvm::DataLayout& dl) {
  auto module = std::make_unique<llvm::Module>("bs_mc_call_batch_orc", ctx);
  module->setDataLayout(dl);

  llvm::IRBuilder<> b(ctx);
  llvm::Type* void_ty = llvm::Type::getVoidTy(ctx);
  llvm::Type* double_ty = llvm::Type::getDoubleTy(ctx);
  llvm::Type* double_ptr_ty = llvm::PointerType::getUnqual(double_ty);
  llvm::Type* size_ty = llvm::Type::getInt64Ty(ctx);
  llvm::Type* seed_ty = llvm::Type::getInt64Ty(ctx);

  llvm::FunctionType* host_ty = llvm::FunctionType::get(
      void_ty,
      {double_ptr_ty, double_ptr_ty, double_ptr_ty, double_ptr_ty, double_ptr_ty, double_ptr_ty, size_ty, size_ty, seed_ty},
      false);
  llvm::FunctionCallee host = module->getOrInsertFunction("bs_orc_mc_call_batch_host", host_ty);

  llvm::FunctionType* fn_ty = llvm::FunctionType::get(
      void_ty,
      {double_ptr_ty, double_ptr_ty, double_ptr_ty, double_ptr_ty, double_ptr_ty, double_ptr_ty, size_ty, size_ty, seed_ty},
      false);
  llvm::Function* fn = llvm::Function::Create(
      fn_ty, llvm::GlobalValue::ExternalLinkage, "bs_mc_call_batch_kernel", module.get());

  auto arg_it = fn->arg_begin();
  llvm::Value* spot = arg_it++;
  spot->setName("spot");
  llvm::Value* strike = arg_it++;
  strike->setName("strike");
  llvm::Value* rate = arg_it++;
  rate->setName("rate");
  llvm::Value* sigma = arg_it++;
  sigma->setName("sigma");
  llvm::Value* maturity = arg_it++;
  maturity->setName("maturity");
  llvm::Value* out = arg_it++;
  out->setName("out");
  llvm::Value* n = arg_it++;
  n->setName("n");
  llvm::Value* paths = arg_it++;
  paths->setName("paths_per_option");
  llvm::Value* seed = arg_it++;
  seed->setName("seed");

  llvm::BasicBlock* entry_bb = llvm::BasicBlock::Create(ctx, "entry", fn);
  b.SetInsertPoint(entry_bb);
  b.CreateCall(host, {spot, strike, rate, sigma, maturity, out, n, paths, seed});
  b.CreateRetVoid();

  return module;
}

#endif

}  // namespace

JitCallBatchKernel build_clang_fallback_bs_call_batch_kernel(const std::string& output_dir) {
  JitCallBatchKernel kernel;

  const fs::path out_root =
      output_dir.empty() ? fs::temp_directory_path() / "LLVM_XVA_jit" : fs::path(output_dir);
  std::error_code ec;
  fs::create_directories(out_root, ec);
  if (ec) {
    kernel.error_message_ = "Failed to create output directory: " + out_root.string();
    return kernel;
  }

  const ArtifactSet art = make_artifacts(out_root, "jit_bs_kernel", true);
  {
    std::ofstream src(art.src_path);
    src << generated_source();
  }

  const std::string src_q = escape_shell_arg(art.src_path.string());
  const std::string ir_q = escape_shell_arg(art.ir_path.string());
  const std::string dylib_q = escape_shell_arg(art.dylib_path.string());
  const std::string log_q = escape_shell_arg(art.log_path.string());

  const std::string build_ir_cmd =
      "clang++ -O3 -std=c++20 -S -emit-llvm " + src_q + " -o " + ir_q + " > " + log_q + " 2>&1";
  if (std::system(build_ir_cmd.c_str()) != 0) {
    kernel.error_message_ = "Failed to emit LLVM IR. See log: " + art.log_path.string();
    kernel.build_log_path_ = art.log_path.string();
    return kernel;
  }

#if defined(__APPLE__)
  const std::string apple_link_flags = " -framework Accelerate";
#else
  const std::string apple_link_flags;
#endif
  const std::string build_dylib_cmd = "clang++ -O3 -std=c++20 -dynamiclib " + src_q +
                                      apple_link_flags + " -o " + dylib_q + " >> " + log_q + " 2>&1";
  if (std::system(build_dylib_cmd.c_str()) != 0) {
    kernel.error_message_ = "Failed to build JIT dynamic library. See log: " + art.log_path.string();
    kernel.build_log_path_ = art.log_path.string();
    return kernel;
  }

  void* handle = dlopen(art.dylib_path.string().c_str(), RTLD_NOW);
  if (handle == nullptr) {
    kernel.error_message_ = "dlopen failed for " + art.dylib_path.string() + ": " + dlerror();
    kernel.build_log_path_ = art.log_path.string();
    return kernel;
  }

  void* symbol = dlsym(handle, "bs_call_batch_kernel");
  if (symbol == nullptr) {
    kernel.error_message_ = "dlsym failed for bs_call_batch_kernel";
    kernel.build_log_path_ = art.log_path.string();
    dlclose(handle);
    return kernel;
  }

  kernel.backend_state_ = handle;
  kernel.fn_ = reinterpret_cast<JitCallBatchKernel::FnType>(symbol);
  kernel.backend_kind_ = JitCallBatchKernel::BackendKind::ClangFallback;
  kernel.backend_name_ = "clang-fallback";
  kernel.ir_path_ = art.ir_path.string();
  kernel.dylib_path_ = art.dylib_path.string();
  kernel.build_log_path_ = art.log_path.string();
  return kernel;
}

JitMcCallBatchKernel build_clang_fallback_mc_call_batch_kernel(const std::string& output_dir) {
  JitMcCallBatchKernel kernel;

  const fs::path out_root =
      output_dir.empty() ? fs::temp_directory_path() / "LLVM_XVA_jit" : fs::path(output_dir);
  std::error_code ec;
  fs::create_directories(out_root, ec);
  if (ec) {
    kernel.error_message_ = "Failed to create output directory: " + out_root.string();
    return kernel;
  }

  const ArtifactSet art = make_artifacts(out_root, "jit_bs_mc_kernel", true);
  {
    std::ofstream src(art.src_path);
    src << generated_mc_source();
  }

  const std::string src_q = escape_shell_arg(art.src_path.string());
  const std::string ir_q = escape_shell_arg(art.ir_path.string());
  const std::string dylib_q = escape_shell_arg(art.dylib_path.string());
  const std::string log_q = escape_shell_arg(art.log_path.string());

  const std::string build_ir_cmd =
      "clang++ -O3 -std=c++20 -S -emit-llvm " + src_q + " -o " + ir_q + " > " + log_q + " 2>&1";
  if (std::system(build_ir_cmd.c_str()) != 0) {
    kernel.error_message_ = "Failed to emit LLVM IR. See log: " + art.log_path.string();
    kernel.build_log_path_ = art.log_path.string();
    return kernel;
  }

#if defined(__APPLE__)
  const std::string apple_link_flags = " -framework Accelerate";
#else
  const std::string apple_link_flags;
#endif
  const std::string build_dylib_cmd = "clang++ -O3 -std=c++20 -dynamiclib " + src_q +
                                      apple_link_flags + " -o " + dylib_q + " >> " + log_q + " 2>&1";
  if (std::system(build_dylib_cmd.c_str()) != 0) {
    kernel.error_message_ = "Failed to build JIT dynamic library. See log: " + art.log_path.string();
    kernel.build_log_path_ = art.log_path.string();
    return kernel;
  }

  void* handle = dlopen(art.dylib_path.string().c_str(), RTLD_NOW);
  if (handle == nullptr) {
    kernel.error_message_ = "dlopen failed for " + art.dylib_path.string() + ": " + dlerror();
    kernel.build_log_path_ = art.log_path.string();
    return kernel;
  }

  void* symbol = dlsym(handle, "bs_mc_call_batch_kernel");
  if (symbol == nullptr) {
    kernel.error_message_ = "dlsym failed for bs_mc_call_batch_kernel";
    kernel.build_log_path_ = art.log_path.string();
    dlclose(handle);
    return kernel;
  }

  kernel.backend_state_ = handle;
  kernel.fn_ = reinterpret_cast<JitMcCallBatchKernel::FnType>(symbol);
  kernel.backend_kind_ = JitMcCallBatchKernel::BackendKind::ClangFallback;
  kernel.backend_name_ = "clang-fallback";
  kernel.ir_path_ = art.ir_path.string();
  kernel.dylib_path_ = art.dylib_path.string();
  kernel.build_log_path_ = art.log_path.string();
  return kernel;
}

JitBatchKernel build_jit_batch_kernel(const BatchTapeProgram& program, const std::string& output_dir) {
#if defined(BS_LLVM_AAD_HAS_REAL_LLVM)
  JitBatchKernel kernel;
  initialize_orc_runtime_once();

  const fs::path out_root =
      output_dir.empty() ? fs::temp_directory_path() / "LLVM_XVA_jit" : fs::path(output_dir);
  std::error_code ec;
  fs::create_directories(out_root, ec);
  if (ec) {
    kernel.error_message_ = "Failed to create output directory: " + out_root.string();
    return kernel;
  }

  const ArtifactSet art = make_artifacts(out_root, "jit_batch_orc_kernel", false);

  auto jit_expected = llvm::orc::LLJITBuilder().create();
  if (!jit_expected) {
    kernel.error_message_ = "ORC LLJITBuilder().create() failed: " + llvm::toString(jit_expected.takeError());
    return kernel;
  }

  auto state = std::make_unique<OrcBatchKernelState>();
  state->jit = std::move(*jit_expected);

  auto& jd = state->jit->getMainJITDylib();
  jd.addGenerator(llvm::cantFail(
      llvm::orc::DynamicLibrarySearchGenerator::GetForCurrentProcess(state->jit->getDataLayout().getGlobalPrefix())));

  auto ctx = std::make_unique<llvm::LLVMContext>();
  auto module = build_batch_orc_module(*ctx, state->jit->getDataLayout(), program);
  optimize_module(*module);

  std::string ir_text;
  llvm::raw_string_ostream ir_stream(ir_text);
  module->print(ir_stream, nullptr);
  ir_stream.flush();
  write_text_file(art.ir_path, ir_text);
  write_text_file(
      art.log_path,
      "backend=orc\nnote=in-process ORC JIT enabled\nnote=generic forward kernel is lowered from the recorded batch tape program into scalar-per-lane LLVM IR\n");

  if (auto err = state->jit->addIRModule(llvm::orc::ThreadSafeModule(std::move(module), std::move(ctx)))) {
    kernel.error_message_ = "ORC addIRModule failed: " + llvm::toString(std::move(err));
    return kernel;
  }

  auto symbol = state->jit->lookup("batch_tape_forward_kernel");
  if (!symbol) {
    kernel.error_message_ =
        "ORC lookup(batch_tape_forward_kernel) failed: " + llvm::toString(symbol.takeError());
    return kernel;
  }

  kernel.backend_state_ = state.release();
  kernel.fn_ = symbol->toPtr<JitBatchKernel::FnType>();
  kernel.backend_kind_ = JitBatchKernel::BackendKind::Orc;
  kernel.backend_name_ = "orc";
  kernel.ir_path_ = art.ir_path.string();
  kernel.build_log_path_ = art.log_path.string();
  return kernel;
#else
  (void)program;
  (void)output_dir;
  JitBatchKernel kernel;
  kernel.error_message_ = "Generic batch JIT requires a real LLVM ORC backend";
  return kernel;
#endif
}

JitCallBatchKernel build_jit_bs_call_batch_kernel(const std::string& output_dir) {
#if defined(BS_LLVM_AAD_HAS_REAL_LLVM)
  JitCallBatchKernel kernel;

  // High-level closed-form ORC flow:
  //   1. initialize LLVM's native target support
  //   2. create an LLJIT instance
  //   3. build an LLVM module from the recorded BS tape program
  //   4. run LLVM optimization passes on that module
  //   5. hand the module to ORC
  //   6. lookup the exported symbol and turn it into a callable function ptr
  initialize_orc_runtime_once();

  const fs::path out_root =
      output_dir.empty() ? fs::temp_directory_path() / "LLVM_XVA_jit" : fs::path(output_dir);
  std::error_code ec;
  fs::create_directories(out_root, ec);
  if (ec) {
    kernel.error_message_ = "Failed to create output directory: " + out_root.string();
    return kernel;
  }

  const ArtifactSet art = make_artifacts(out_root, "jit_bs_orc_kernel", false);

  auto jit_expected = llvm::orc::LLJITBuilder().create();
  if (!jit_expected) {
    JitCallBatchKernel fallback = build_clang_fallback_bs_call_batch_kernel(output_dir);
    fallback.error_message_ = "ORC LLJITBuilder().create() failed; using fallback: " +
                              llvm::toString(jit_expected.takeError());
    return fallback;
  }

  auto state = std::make_unique<OrcCallKernelState>();
  state->jit = std::move(*jit_expected);

  auto& jd = state->jit->getMainJITDylib();
  // Allow generated IR to resolve external symbols from the current process.
  // In practice this is how the lowered libm calls (`log`, `exp`, `sqrt`,
  // `erf`) get resolved for the in-process JIT.
  jd.addGenerator(llvm::cantFail(
      llvm::orc::DynamicLibrarySearchGenerator::GetForCurrentProcess(state->jit->getDataLayout().getGlobalPrefix())));

  // Build IR from the recorded program, then optimize it before handing it to
  // ORC. The `.ll` artifact that we write below is exactly the module ORC sees.
  auto ctx = std::make_unique<llvm::LLVMContext>();
  auto module = build_bs_orc_module(*ctx, state->jit->getDataLayout());
  optimize_module(*module);

  std::string ir_text;
  llvm::raw_string_ostream ir_stream(ir_text);
  module->print(ir_stream, nullptr);
  ir_stream.flush();
  write_text_file(art.ir_path, ir_text);
  write_text_file(
      art.log_path,
      "backend=orc\nnote=in-process ORC JIT enabled\nnote=closed-form kernel is lowered from the recorded BS tape program into scalar-per-lane LLVM IR\n");

  if (auto err = state->jit->addIRModule(llvm::orc::ThreadSafeModule(std::move(module), std::move(ctx)))) {
    JitCallBatchKernel fallback = build_clang_fallback_bs_call_batch_kernel(output_dir);
    fallback.error_message_ = "ORC addIRModule failed; using fallback: " + llvm::toString(std::move(err));
    return fallback;
  }

  auto symbol = state->jit->lookup("bs_call_batch_kernel");
  if (!symbol) {
    JitCallBatchKernel fallback = build_clang_fallback_bs_call_batch_kernel(output_dir);
    fallback.error_message_ = "ORC lookup(bs_call_batch_kernel) failed; using fallback: " +
                              llvm::toString(symbol.takeError());
    return fallback;
  }

  // Keep the LLJIT instance alive inside the wrapper, and cache the resolved
  // function pointer so `run(...)` can call it directly like any other kernel.
  kernel.backend_state_ = state.release();
  kernel.fn_ = symbol->toPtr<JitCallBatchKernel::FnType>();
  kernel.backend_kind_ = JitCallBatchKernel::BackendKind::Orc;
  kernel.backend_name_ = "orc";
  kernel.ir_path_ = art.ir_path.string();
  kernel.build_log_path_ = art.log_path.string();
  return kernel;
#else
  return build_clang_fallback_bs_call_batch_kernel(output_dir);
#endif
}

JitMcCallBatchKernel build_jit_mc_call_batch_kernel(const std::string& output_dir) {
#if defined(BS_LLVM_AAD_HAS_REAL_LLVM)
  JitMcCallBatchKernel kernel;
  initialize_orc_runtime_once();

  const fs::path out_root =
      output_dir.empty() ? fs::temp_directory_path() / "LLVM_XVA_jit" : fs::path(output_dir);
  std::error_code ec;
  fs::create_directories(out_root, ec);
  if (ec) {
    kernel.error_message_ = "Failed to create output directory: " + out_root.string();
    return kernel;
  }

  const ArtifactSet art = make_artifacts(out_root, "jit_bs_mc_orc_kernel", false);

  auto jit_expected = llvm::orc::LLJITBuilder().create();
  if (!jit_expected) {
    JitMcCallBatchKernel fallback = build_clang_fallback_mc_call_batch_kernel(output_dir);
    fallback.error_message_ = "ORC LLJITBuilder().create() failed; using fallback: " +
                              llvm::toString(jit_expected.takeError());
    return fallback;
  }

  auto state = std::make_unique<OrcMcKernelState>();
  state->jit = std::move(*jit_expected);

  auto& jd = state->jit->getMainJITDylib();
  jd.addGenerator(llvm::cantFail(
      llvm::orc::DynamicLibrarySearchGenerator::GetForCurrentProcess(state->jit->getDataLayout().getGlobalPrefix())));

  llvm::orc::MangleAndInterner mangle(state->jit->getExecutionSession(), state->jit->getDataLayout());
  llvm::orc::SymbolMap helpers;
  helpers[mangle("bs_orc_mc_call_batch_host")] = llvm::orc::ExecutorSymbolDef::fromPtr(
      &bs_orc_mc_call_batch_host, llvm::JITSymbolFlags::Exported);
  if (auto err = jd.define(llvm::orc::absoluteSymbols(helpers))) {
    JitMcCallBatchKernel fallback = build_clang_fallback_mc_call_batch_kernel(output_dir);
    fallback.error_message_ = "ORC define(abs symbols) failed; using fallback: " +
                              llvm::toString(std::move(err));
    return fallback;
  }

  auto ctx = std::make_unique<llvm::LLVMContext>();
  auto module = build_mc_orc_module(*ctx, state->jit->getDataLayout());
  optimize_module(*module);

  std::string ir_text;
  llvm::raw_string_ostream ir_stream(ir_text);
  module->print(ir_stream, nullptr);
  ir_stream.flush();
  write_text_file(art.ir_path, ir_text);
  write_text_file(
      art.log_path,
      "backend=orc\nnote=in-process ORC JIT enabled\nnote=mc kernel currently preserves exact batch RNG behavior by JIT-compiling a wrapper that resolves the host batch MC helper in-process\n");

  if (auto err = state->jit->addIRModule(llvm::orc::ThreadSafeModule(std::move(module), std::move(ctx)))) {
    JitMcCallBatchKernel fallback = build_clang_fallback_mc_call_batch_kernel(output_dir);
    fallback.error_message_ = "ORC addIRModule failed; using fallback: " + llvm::toString(std::move(err));
    return fallback;
  }

  auto symbol = state->jit->lookup("bs_mc_call_batch_kernel");
  if (!symbol) {
    JitMcCallBatchKernel fallback = build_clang_fallback_mc_call_batch_kernel(output_dir);
    fallback.error_message_ = "ORC lookup(bs_mc_call_batch_kernel) failed; using fallback: " +
                              llvm::toString(symbol.takeError());
    return fallback;
  }

  kernel.backend_state_ = state.release();
  kernel.fn_ = symbol->toPtr<JitMcCallBatchKernel::FnType>();
  kernel.backend_kind_ = JitMcCallBatchKernel::BackendKind::Orc;
  kernel.backend_name_ = "orc";
  kernel.ir_path_ = art.ir_path.string();
  kernel.build_log_path_ = art.log_path.string();
  return kernel;
#else
  return build_clang_fallback_mc_call_batch_kernel(output_dir);
#endif
}

JitBatchKernel::~JitBatchKernel() {
  if (backend_state_ == nullptr) {
    return;
  }
#if defined(BS_LLVM_AAD_HAS_REAL_LLVM)
  if (backend_kind_ == BackendKind::Orc) {
    delete reinterpret_cast<OrcBatchKernelState*>(backend_state_);
  }
#endif
  backend_state_ = nullptr;
}

JitBatchKernel::JitBatchKernel(JitBatchKernel&& other) noexcept {
  *this = std::move(other);
}

JitBatchKernel& JitBatchKernel::operator=(JitBatchKernel&& other) noexcept {
  if (this == &other) {
    return *this;
  }

  if (backend_state_ != nullptr) {
#if defined(BS_LLVM_AAD_HAS_REAL_LLVM)
    if (backend_kind_ == BackendKind::Orc) {
      delete reinterpret_cast<OrcBatchKernelState*>(backend_state_);
    }
#endif
  }

  backend_state_ = other.backend_state_;
  fn_ = other.fn_;
  backend_kind_ = other.backend_kind_;
  backend_name_ = std::move(other.backend_name_);
  ir_path_ = std::move(other.ir_path_);
  dylib_path_ = std::move(other.dylib_path_);
  build_log_path_ = std::move(other.build_log_path_);
  error_message_ = std::move(other.error_message_);

  other.backend_state_ = nullptr;
  other.fn_ = nullptr;
  other.backend_kind_ = BackendKind::None;
  other.backend_name_ = "none";
  return *this;
}

bool JitBatchKernel::valid() const {
  return fn_ != nullptr;
}

const std::string& JitBatchKernel::backend_name() const {
  return backend_name_;
}

const std::string& JitBatchKernel::ir_path() const {
  return ir_path_;
}

const std::string& JitBatchKernel::dylib_path() const {
  return dylib_path_;
}

const std::string& JitBatchKernel::build_log_path() const {
  return build_log_path_;
}

const std::string& JitBatchKernel::error_message() const {
  return error_message_;
}

bool JitBatchKernel::run(const double* const* inputs, double* const* outputs, std::size_t n) const {
  if (!valid()) {
    return false;
  }
  fn_(inputs, outputs, n);
  return true;
}

JitCallBatchKernel::~JitCallBatchKernel() {
  if (backend_state_ == nullptr) {
    return;
  }
  if (backend_kind_ == BackendKind::ClangFallback) {
    dlclose(backend_state_);
  }
#if defined(BS_LLVM_AAD_HAS_REAL_LLVM)
  if (backend_kind_ == BackendKind::Orc) {
    delete reinterpret_cast<OrcCallKernelState*>(backend_state_);
  }
#endif
  backend_state_ = nullptr;
}

JitCallBatchKernel::JitCallBatchKernel(JitCallBatchKernel&& other) noexcept {
  *this = std::move(other);
}

JitCallBatchKernel& JitCallBatchKernel::operator=(JitCallBatchKernel&& other) noexcept {
  if (this == &other) {
    return *this;
  }

  if (backend_state_ != nullptr) {
    if (backend_kind_ == BackendKind::ClangFallback) {
      dlclose(backend_state_);
    }
#if defined(BS_LLVM_AAD_HAS_REAL_LLVM)
    if (backend_kind_ == BackendKind::Orc) {
      delete reinterpret_cast<OrcCallKernelState*>(backend_state_);
    }
#endif
  }

  backend_state_ = other.backend_state_;
  fn_ = other.fn_;
  backend_kind_ = other.backend_kind_;
  backend_name_ = std::move(other.backend_name_);
  ir_path_ = std::move(other.ir_path_);
  dylib_path_ = std::move(other.dylib_path_);
  build_log_path_ = std::move(other.build_log_path_);
  error_message_ = std::move(other.error_message_);

  other.backend_state_ = nullptr;
  other.fn_ = nullptr;
  other.backend_kind_ = BackendKind::None;
  other.backend_name_ = "none";
  return *this;
}

bool JitCallBatchKernel::valid() const {
  return fn_ != nullptr;
}

const std::string& JitCallBatchKernel::backend_name() const {
  return backend_name_;
}

const std::string& JitCallBatchKernel::ir_path() const {
  return ir_path_;
}

const std::string& JitCallBatchKernel::dylib_path() const {
  return dylib_path_;
}

const std::string& JitCallBatchKernel::build_log_path() const {
  return build_log_path_;
}

const std::string& JitCallBatchKernel::error_message() const {
  return error_message_;
}

bool JitCallBatchKernel::run(
    const double* spot,
    const double* strike,
    const double* rate,
    const double* sigma,
    const double* maturity,
    double* out,
    std::size_t n) const {
  if (!valid()) {
    return false;
  }
  fn_(spot, strike, rate, sigma, maturity, out, n);
  return true;
}

JitMcCallBatchKernel::~JitMcCallBatchKernel() {
  if (backend_state_ == nullptr) {
    return;
  }
  if (backend_kind_ == BackendKind::ClangFallback) {
    dlclose(backend_state_);
  }
#if defined(BS_LLVM_AAD_HAS_REAL_LLVM)
  if (backend_kind_ == BackendKind::Orc) {
    delete reinterpret_cast<OrcMcKernelState*>(backend_state_);
  }
#endif
  backend_state_ = nullptr;
}

JitMcCallBatchKernel::JitMcCallBatchKernel(JitMcCallBatchKernel&& other) noexcept {
  *this = std::move(other);
}

JitMcCallBatchKernel& JitMcCallBatchKernel::operator=(JitMcCallBatchKernel&& other) noexcept {
  if (this == &other) {
    return *this;
  }

  if (backend_state_ != nullptr) {
    if (backend_kind_ == BackendKind::ClangFallback) {
      dlclose(backend_state_);
    }
#if defined(BS_LLVM_AAD_HAS_REAL_LLVM)
    if (backend_kind_ == BackendKind::Orc) {
      delete reinterpret_cast<OrcMcKernelState*>(backend_state_);
    }
#endif
  }

  backend_state_ = other.backend_state_;
  fn_ = other.fn_;
  backend_kind_ = other.backend_kind_;
  backend_name_ = std::move(other.backend_name_);
  ir_path_ = std::move(other.ir_path_);
  dylib_path_ = std::move(other.dylib_path_);
  build_log_path_ = std::move(other.build_log_path_);
  error_message_ = std::move(other.error_message_);

  other.backend_state_ = nullptr;
  other.fn_ = nullptr;
  other.backend_kind_ = BackendKind::None;
  other.backend_name_ = "none";
  return *this;
}

bool JitMcCallBatchKernel::valid() const {
  return fn_ != nullptr;
}

const std::string& JitMcCallBatchKernel::backend_name() const {
  return backend_name_;
}

const std::string& JitMcCallBatchKernel::ir_path() const {
  return ir_path_;
}

const std::string& JitMcCallBatchKernel::dylib_path() const {
  return dylib_path_;
}

const std::string& JitMcCallBatchKernel::build_log_path() const {
  return build_log_path_;
}

const std::string& JitMcCallBatchKernel::error_message() const {
  return error_message_;
}

bool JitMcCallBatchKernel::run(
    const double* spot,
    const double* strike,
    const double* rate,
    const double* sigma,
    const double* maturity,
    double* out,
    std::size_t n,
    std::size_t paths_per_option,
    unsigned long long seed) const {
  if (!valid()) {
    return false;
  }
  fn_(spot, strike, rate, sigma, maturity, out, n, paths_per_option, seed);
  return true;
}

}  // namespace bs
