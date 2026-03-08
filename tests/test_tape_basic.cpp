#include "dual_number.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

struct TestContext {
  int failures = 0;
};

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

void expect_true(TestContext& ctx, const std::string& label, bool condition) {
  std::cout << (condition ? "[PASS] " : "[FAIL] ") << label << '\n';
  if (!condition) {
    ++ctx.failures;
  }
}

void test_square(TestContext& ctx) {
  aad::Tape tape;
  const aad::Var x = aad::make_input(tape, 3.0);
  const aad::Var f = x * x;
  tape.reverse(f.index);

  expect_close(ctx, "f(x)=x*x value", f.value(), 9.0, 1e-12);
  expect_close(ctx, "f(x)=x*x df/dx", x.grad(), 6.0, 1e-12);
}

void test_bilinear_plus_linear(TestContext& ctx) {
  aad::Tape tape;
  const aad::Var x = aad::make_input(tape, 2.0);
  const aad::Var y = aad::make_input(tape, -4.0);
  const aad::Var f = x * y + x;
  tape.reverse(f.index);

  expect_close(ctx, "f(x,y)=x*y+x value", f.value(), -6.0, 1e-12);
  expect_close(ctx, "f(x,y)=x*y+x df/dx", x.grad(), -3.0, 1e-12);
  expect_close(ctx, "f(x,y)=x*y+x df/dy", y.grad(), 2.0, 1e-12);
}

void test_log(TestContext& ctx) {
  aad::Tape tape;
  const aad::Var x = aad::make_input(tape, 1.7);
  const aad::Var f = aad::log(x);
  tape.reverse(f.index);

  expect_close(ctx, "f(x)=log(x) value", f.value(), std::log(1.7), 1e-12);
  expect_close(ctx, "f(x)=log(x) df/dx", x.grad(), 1.0 / 1.7, 1e-12);
}

void test_exp(TestContext& ctx) {
  aad::Tape tape;
  const aad::Var x = aad::make_input(tape, -0.3);
  const aad::Var f = aad::exp(x);
  tape.reverse(f.index);

  expect_close(ctx, "f(x)=exp(x) value", f.value(), std::exp(-0.3), 1e-12);
  expect_close(ctx, "f(x)=exp(x) df/dx", x.grad(), std::exp(-0.3), 1e-12);
}

void test_sin(TestContext& ctx) {
  aad::Tape tape;
  const aad::Var x = aad::make_input(tape, 0.7);
  const aad::Var f = aad::sin(x);
  tape.reverse(f.index);

  expect_close(ctx, "f(x)=sin(x) value", f.value(), std::sin(0.7), 1e-12);
  expect_close(ctx, "f(x)=sin(x) df/dx", x.grad(), std::cos(0.7), 1e-12);
}

void test_sqrt(TestContext& ctx) {
  aad::Tape tape;
  const aad::Var x = aad::make_input(tape, 5.0);
  const aad::Var f = aad::sqrt(x);
  tape.reverse(f.index);

  expect_close(ctx, "f(x)=sqrt(x) value", f.value(), std::sqrt(5.0), 1e-12);
  expect_close(ctx, "f(x)=sqrt(x) df/dx", x.grad(), 0.5 / std::sqrt(5.0), 1e-12);
}

void test_cross_tape_rejected(TestContext& ctx) {
  aad::Tape lhs_tape;
  aad::Tape rhs_tape;
  const aad::Var x = aad::make_input(lhs_tape, 1.0);
  const aad::Var y = aad::make_input(rhs_tape, 2.0);
  bool threw = false;
  try {
    const aad::Var unused = x + y;
    (void)unused;
  } catch (const std::runtime_error&) {
    threw = true;
  }
  expect_true(ctx, "cross-tape operations are rejected", threw);
}

}  // namespace

int main() {
  TestContext ctx;
  std::cout << "Running Stage 2 tests: minimal tape system\n";

  test_square(ctx);
  test_bilinear_plus_linear(ctx);
  test_log(ctx);
  test_exp(ctx);
  test_sin(ctx);
  test_sqrt(ctx);
  test_cross_tape_rejected(ctx);

  if (ctx.failures == 0) {
    std::cout << "All Stage 2 tests passed.\n";
    return 0;
  }

  std::cout << "Stage 2 tests failed: " << ctx.failures << " failure(s).\n";
  return 1;
}
