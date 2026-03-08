#include "llvm_codegen.hpp"

#include "batch_tape.hpp"
#include "bs_formula.hpp"
#include "monte_carlo.hpp"
#include "simd_kernel.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;

struct TestContext {
  int failures = 0;
};

void expect_true(TestContext& ctx, const std::string& label, bool condition) {
  std::cout << (condition ? "[PASS] " : "[FAIL] ") << label << '\n';
  if (!condition) {
    ++ctx.failures;
  }
}

void expect_close(
    TestContext& ctx, const std::string& label, double actual, double expected, double tolerance) {
  const double diff = std::fabs(actual - expected);
  const bool pass = diff <= tolerance;
  std::cout << (pass ? "[PASS] " : "[FAIL] ") << label << " actual=" << actual
            << " expected=" << expected << " diff=" << diff << '\n';
  if (!pass) {
    ++ctx.failures;
  }
}

double median(std::vector<double> times) {
  std::sort(times.begin(), times.end());
  return times[times.size() / 2];
}

void test_generic_jit_forward(TestContext& ctx) {
  aad::Tape tape;
  const aad::Var x = aad::make_input(tape, 1.0);
  const aad::Var y = aad::make_input(tape, 2.0);
  const aad::Var z = aad::make_input(tape, 0.1);
  const aad::Var f = aad::exp(x / y + aad::sin(z));

  const bs::BatchTapeProgram program = bs::record_batch_program(
      {x.mark_as_input("x"), y.mark_as_input("y"), z.mark_as_input("z")},
      {f.mark_as_output("f")});
  const bs::JitBatchKernel kernel = bs::build_jit_batch_kernel(program, "out/jit");
  if (!kernel.valid()) {
    std::cout << "Skipping generic JIT test: " << kernel.error_message() << '\n';
    return;
  }

  std::vector<double> x_values = {1.0, 2.0, 3.0, 4.0};
  std::vector<double> y_values = {2.0, 2.5, 3.0, 3.5};
  std::vector<double> z_values = {0.1, 0.2, 0.3, 0.4};
  std::vector<double> out_values(4, 0.0);

  const double* inputs[] = {x_values.data(), y_values.data(), z_values.data()};
  double* outputs[] = {out_values.data()};
  expect_true(ctx, "Generic JIT run succeeds", kernel.run(inputs, outputs, out_values.size()));

  for (std::size_t i = 0; i < out_values.size(); ++i) {
    const double expected = std::exp(x_values[i] / y_values[i] + std::sin(z_values[i]));
    expect_close(ctx, "Generic JIT forward value", out_values[i], expected, 1e-10);
  }
}

void test_jit_codegen_and_correctness(TestContext& ctx) {
  const bs::BatchTapeProgram program = bs::record_bs_call_program();
  const std::string graph_dot = bs::format_batch_tape_program_dot(program);
  const fs::path graph_path = fs::path("out") / "jit" / "bs_call_tape_graph.dot";
  std::error_code ec;
  fs::create_directories(graph_path.parent_path(), ec);
  std::ofstream graph_out(graph_path);
  if (graph_out) {
    graph_out << graph_dot;
    std::cout << "Recorded BS tape graph saved to: " << graph_path.string() << '\n';
  } else {
    std::cout << "Warning: failed to write tape graph to: " << graph_path.string() << '\n';
  }
  std::cout << "Recorded BS tape graph (Graphviz DOT):\n";
  std::cout << graph_dot << '\n';

  const bs::JitCallBatchKernel kernel = bs::build_jit_bs_call_batch_kernel("out/jit");
  expect_true(ctx, "JIT kernel built", kernel.valid());
  if (!kernel.valid()) {
    std::cout << "JIT build error: " << kernel.error_message() << '\n';
    return;
  }

  std::cout << "JIT backend:       " << kernel.backend_name() << '\n';
  if (!kernel.error_message().empty()) {
    std::cout << "JIT backend note:  " << kernel.error_message() << '\n';
  }
  std::cout << "Generated LLVM IR: " << kernel.ir_path() << '\n';
  if (!kernel.dylib_path().empty()) {
    std::cout << "Generated dylib:   " << kernel.dylib_path() << '\n';
  }
  if (!kernel.build_log_path().empty()) {
    std::cout << "Build log path:    " << kernel.build_log_path() << '\n';
  }

  const std::size_t n = 200000;
  std::mt19937_64 rng(777ULL);
  std::uniform_real_distribution<double> s_dist(60.0, 140.0);
  std::uniform_real_distribution<double> k_dist(60.0, 140.0);
  std::uniform_real_distribution<double> r_dist(-0.01, 0.08);
  std::uniform_real_distribution<double> sigma_dist(0.05, 0.80);
  std::uniform_real_distribution<double> t_dist(0.05, 5.0);

  std::vector<double> s(n), k(n), r(n), sigma(n), t(n), out_jit(n), out_cpp(n);
  for (std::size_t i = 0; i < n; ++i) {
    s[i] = s_dist(rng);
    k[i] = k_dist(rng);
    r[i] = r_dist(rng);
    sigma[i] = sigma_dist(rng);
    t[i] = t_dist(rng);
  }

  expect_true(
      ctx,
      "JIT run succeeds",
      kernel.run(s.data(), k.data(), r.data(), sigma.data(), t.data(), out_jit.data(), n));

  bs::bs_call_batch(s.data(), k.data(), r.data(), sigma.data(), t.data(), out_cpp.data(), n);

  const std::size_t sample_count = 64;
  const std::size_t step = n / sample_count;
  for (std::size_t i = 0; i < n; i += step) {
    expect_close(ctx, "JIT vs C++ batch", out_jit[i], out_cpp[i], 1e-10);
    const double scalar = bs::call_price(s[i], k[i], r[i], sigma[i], t[i]);
    expect_close(ctx, "JIT vs scalar", out_jit[i], scalar, 1e-10);
  }

  std::vector<double> t_jit;
  std::vector<double> t_cpp;
  std::vector<double> t_cpp_heavy;
  t_jit.reserve(3);
  t_cpp.reserve(3);
  t_cpp_heavy.reserve(3);

  for (int run = 0; run < 3; ++run) {
    auto start = std::chrono::steady_clock::now();
    kernel.run(s.data(), k.data(), r.data(), sigma.data(), t.data(), out_jit.data(), n);
    auto end = std::chrono::steady_clock::now();
    t_jit.push_back(std::chrono::duration<double>(end - start).count());
  }

  for (int run = 0; run < 3; ++run) {
    auto start = std::chrono::steady_clock::now();
    bs::bs_call_batch(s.data(), k.data(), r.data(), sigma.data(), t.data(), out_cpp.data(), n);
    auto end = std::chrono::steady_clock::now();
    t_cpp.push_back(std::chrono::duration<double>(end - start).count());
  }

  const double med_jit = median(t_jit);
  const double med_cpp = median(t_cpp);
  std::cout << "JIT median seconds: " << med_jit
            << " options/sec: " << static_cast<double>(n) / med_jit << '\n';
  std::cout << "C++ median seconds: " << med_cpp
            << " options/sec: " << static_cast<double>(n) / med_cpp << '\n';
}

void test_jit_mc_codegen_and_correctness(TestContext& ctx) {
  const bs::JitMcCallBatchKernel kernel = bs::build_jit_mc_call_batch_kernel("out/jit");
  expect_true(ctx, "JIT MC kernel built", kernel.valid());
  if (!kernel.valid()) {
    std::cout << "JIT MC build error: " << kernel.error_message() << '\n';
    return;
  }

  std::cout << "JIT MC backend:    " << kernel.backend_name() << '\n';
  if (!kernel.error_message().empty()) {
    std::cout << "JIT MC note:       " << kernel.error_message() << '\n';
  }
  std::cout << "Generated MC LLVM IR: " << kernel.ir_path() << '\n';
  if (!kernel.dylib_path().empty()) {
    std::cout << "Generated MC dylib:   " << kernel.dylib_path() << '\n';
  }
  if (!kernel.build_log_path().empty()) {
    std::cout << "MC build log path:    " << kernel.build_log_path() << '\n';
  }

  const std::size_t n = 20000;
  const std::size_t paths_per_option = 1024;
  const unsigned long long seed = 987654ULL;

  std::mt19937_64 rng(333ULL);
  std::uniform_real_distribution<double> s_dist(60.0, 140.0);
  std::uniform_real_distribution<double> k_dist(60.0, 140.0);
  std::uniform_real_distribution<double> r_dist(-0.01, 0.08);
  std::uniform_real_distribution<double> sigma_dist(0.05, 0.80);
  std::uniform_real_distribution<double> t_dist(0.05, 5.0);

  std::vector<double> s(n), k(n), r(n), sigma(n), t(n), out_jit(n), out_cpp(n);
  for (std::size_t i = 0; i < n; ++i) {
    s[i] = s_dist(rng);
    k[i] = k_dist(rng);
    r[i] = r_dist(rng);
    sigma[i] = sigma_dist(rng);
    t[i] = t_dist(rng);
  }

  expect_true(
      ctx,
      "JIT MC run succeeds",
      kernel.run(
          s.data(),
          k.data(),
          r.data(),
          sigma.data(),
          t.data(),
          out_jit.data(),
          n,
          paths_per_option,
          seed));

  bs::mc_call_batch(
      s.data(), k.data(), r.data(), sigma.data(), t.data(), out_cpp.data(), n, paths_per_option, seed);

  const std::size_t sample_count = 32;
  const std::size_t step = n / sample_count;
  for (std::size_t i = 0; i < n; i += step) {
    expect_close(ctx, "JIT MC vs C++ MC", out_jit[i], out_cpp[i], 1e-10);
  }

  std::vector<double> t_jit;
  std::vector<double> t_cpp;
  std::vector<double> t_cpp_heavy;
  t_jit.reserve(3);
  t_cpp.reserve(3);
  t_cpp_heavy.reserve(3);

  for (int run = 0; run < 3; ++run) {
    auto start = std::chrono::steady_clock::now();
    kernel.run(
        s.data(), k.data(), r.data(), sigma.data(), t.data(), out_jit.data(), n, paths_per_option, seed);
    auto end = std::chrono::steady_clock::now();
    t_jit.push_back(std::chrono::duration<double>(end - start).count());
  }

  for (int run = 0; run < 3; ++run) {
    auto start = std::chrono::steady_clock::now();
    bs::mc_call_batch(
        s.data(), k.data(), r.data(), sigma.data(), t.data(), out_cpp.data(), n, paths_per_option, seed);
    auto end = std::chrono::steady_clock::now();
    t_cpp.push_back(std::chrono::duration<double>(end - start).count());
  }

  for (int run = 0; run < 3; ++run) {
    auto start = std::chrono::steady_clock::now();
    bs::mc_call_batch_abstraction_heavy(
        s.data(), k.data(), r.data(), sigma.data(), t.data(), out_cpp.data(), n, paths_per_option, seed);
    auto end = std::chrono::steady_clock::now();
    t_cpp_heavy.push_back(std::chrono::duration<double>(end - start).count());
  }

  const double med_jit = median(t_jit);
  const double med_cpp = median(t_cpp);
  const double med_cpp_heavy = median(t_cpp_heavy);
  const double total_paths = static_cast<double>(n) * static_cast<double>(paths_per_option);
  std::cout << "JIT MC median seconds: " << med_jit
            << " paths/sec: " << total_paths / med_jit << '\n';
  std::cout << "C++ MC median seconds: " << med_cpp
            << " paths/sec: " << total_paths / med_cpp << '\n';
  std::cout << "C++ MC abstraction-heavy median seconds: " << med_cpp_heavy
            << " paths/sec: " << total_paths / med_cpp_heavy << '\n';
  std::cout << "JIT MC speedup vs abstraction-heavy C++: " << (med_cpp_heavy / med_jit) << "x\n";
}

}  // namespace

int main() {
  TestContext ctx;
  std::cout << "Running Stage 6 tests: LLVM IR emission + runtime compiled kernel\n";

  test_generic_jit_forward(ctx);
  test_jit_codegen_and_correctness(ctx);
  test_jit_mc_codegen_and_correctness(ctx);

  if (ctx.failures == 0) {
    std::cout << "All Stage 6 tests passed.\n";
    return 0;
  }

  std::cout << "Stage 6 tests failed: " << ctx.failures << " failure(s).\n";
  return 1;
}
