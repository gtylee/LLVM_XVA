#pragma once

#include "batch_tape.hpp"

#include <cstddef>
#include <string>

namespace bs {

class JitBatchKernel {
 public:
  JitBatchKernel() = default;
  ~JitBatchKernel();

  JitBatchKernel(const JitBatchKernel&) = delete;
  JitBatchKernel& operator=(const JitBatchKernel&) = delete;

  JitBatchKernel(JitBatchKernel&& other) noexcept;
  JitBatchKernel& operator=(JitBatchKernel&& other) noexcept;

  bool valid() const;
  const std::string& backend_name() const;
  const std::string& ir_path() const;
  const std::string& dylib_path() const;
  const std::string& build_log_path() const;
  const std::string& error_message() const;

  bool run(const double* const* inputs, double* const* outputs, std::size_t n) const;

 private:
  friend JitBatchKernel build_jit_batch_kernel(
      const BatchTapeProgram& program, const std::string& output_dir);

  enum class BackendKind {
    None,
    Orc,
  };

  using FnType = void (*)(const double* const*, double* const*, std::size_t);

  void* backend_state_ = nullptr;
  FnType fn_ = nullptr;
  BackendKind backend_kind_ = BackendKind::None;
  std::string backend_name_ = "none";
  std::string ir_path_;
  std::string dylib_path_;
  std::string build_log_path_;
  std::string error_message_;
};

JitBatchKernel build_jit_batch_kernel(const BatchTapeProgram& program, const std::string& output_dir);

class JitCallBatchKernel {
 public:
  JitCallBatchKernel() = default;
  ~JitCallBatchKernel();

  JitCallBatchKernel(const JitCallBatchKernel&) = delete;
  JitCallBatchKernel& operator=(const JitCallBatchKernel&) = delete;

  JitCallBatchKernel(JitCallBatchKernel&& other) noexcept;
  JitCallBatchKernel& operator=(JitCallBatchKernel&& other) noexcept;

  bool valid() const;
  const std::string& backend_name() const;
  const std::string& ir_path() const;
  const std::string& dylib_path() const;
  const std::string& build_log_path() const;
  const std::string& error_message() const;

  bool run(
      const double* spot,
      const double* strike,
      const double* rate,
      const double* sigma,
      const double* maturity,
      double* out,
      std::size_t n) const;

 private:
  friend JitCallBatchKernel build_jit_bs_call_batch_kernel(const std::string& output_dir);
  friend JitCallBatchKernel build_clang_fallback_bs_call_batch_kernel(const std::string& output_dir);

  enum class BackendKind {
    None,
    ClangFallback,
    Orc,
  };

  using FnType = void (*)(
      const double*,
      const double*,
      const double*,
      const double*,
      const double*,
      double*,
      std::size_t);

  void* backend_state_ = nullptr;
  FnType fn_ = nullptr;
  BackendKind backend_kind_ = BackendKind::None;
  std::string backend_name_ = "none";
  std::string ir_path_;
  std::string dylib_path_;
  std::string build_log_path_;
  std::string error_message_;
};

JitCallBatchKernel build_jit_bs_call_batch_kernel(const std::string& output_dir);

class JitMcCallBatchKernel {
 public:
  JitMcCallBatchKernel() = default;
  ~JitMcCallBatchKernel();

  JitMcCallBatchKernel(const JitMcCallBatchKernel&) = delete;
  JitMcCallBatchKernel& operator=(const JitMcCallBatchKernel&) = delete;

  JitMcCallBatchKernel(JitMcCallBatchKernel&& other) noexcept;
  JitMcCallBatchKernel& operator=(JitMcCallBatchKernel&& other) noexcept;

  bool valid() const;
  const std::string& backend_name() const;
  const std::string& ir_path() const;
  const std::string& dylib_path() const;
  const std::string& build_log_path() const;
  const std::string& error_message() const;

  bool run(
      const double* spot,
      const double* strike,
      const double* rate,
      const double* sigma,
      const double* maturity,
      double* out,
      std::size_t n,
      std::size_t paths_per_option,
      unsigned long long seed) const;

 private:
  friend JitMcCallBatchKernel build_jit_mc_call_batch_kernel(const std::string& output_dir);
  friend JitMcCallBatchKernel build_clang_fallback_mc_call_batch_kernel(const std::string& output_dir);

  enum class BackendKind {
    None,
    ClangFallback,
    Orc,
  };

  using FnType = void (*)(
      const double*,
      const double*,
      const double*,
      const double*,
      const double*,
      double*,
      std::size_t,
      std::size_t,
      unsigned long long);

  void* backend_state_ = nullptr;
  FnType fn_ = nullptr;
  BackendKind backend_kind_ = BackendKind::None;
  std::string backend_name_ = "none";
  std::string ir_path_;
  std::string dylib_path_;
  std::string build_log_path_;
  std::string error_message_;
};

JitMcCallBatchKernel build_jit_mc_call_batch_kernel(const std::string& output_dir);

}  // namespace bs
