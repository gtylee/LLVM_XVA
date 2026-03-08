#include "bs_formula.hpp"
#include "tape_bs.hpp"

#include <cmath>
#include <iostream>
#include <string>
#include <vector>

namespace {

struct Params {
  double s;
  double k;
  double r;
  double sigma;
  double t;
};

struct TestContext {
  int failures = 0;
};

double analytic_d1(const Params& p) {
  const double num = std::log(p.s / p.k) + (p.r + 0.5 * p.sigma * p.sigma) * p.t;
  const double den = p.sigma * std::sqrt(p.t);
  return num / den;
}

double analytic_d2(const Params& p) {
  return analytic_d1(p) - p.sigma * std::sqrt(p.t);
}

double call_delta(const Params& p) {
  return bs::normal_cdf(analytic_d1(p));
}

double call_vega(const Params& p) {
  return p.s * bs::normal_pdf(analytic_d1(p)) * std::sqrt(p.t);
}

double call_rho(const Params& p) {
  return p.k * p.t * std::exp(-p.r * p.t) * bs::normal_cdf(analytic_d2(p));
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

void run_case(TestContext& ctx, const Params& p) {
  aad::Tape tape;
  const aad::Var s = aad::make_input(tape, p.s);
  const aad::Var k = aad::make_input(tape, p.k);
  const aad::Var r = aad::make_input(tape, p.r);
  const aad::Var sigma = aad::make_input(tape, p.sigma);
  const aad::Var t = aad::make_input(tape, p.t);

  const aad::Var taped_call = bs::taped_call_price(s, k, r, sigma, t);
  const aad::Var taped_put = bs::taped_put_price(s, k, r, sigma, t);
  tape.reverse(taped_call.index);

  const double scalar_call = bs::call_price(p.s, p.k, p.r, p.sigma, p.t);
  const double scalar_put = bs::put_price(p.s, p.k, p.r, p.sigma, p.t);

  std::cout << "Case S=" << p.s << " K=" << p.k << " r=" << p.r << " sigma=" << p.sigma
            << " T=" << p.t << '\n';

  expect_close(ctx, "taped call vs scalar call", taped_call.value(), scalar_call, 1e-10);
  expect_close(ctx, "taped put vs scalar put", taped_put.value(), scalar_put, 1e-10);
  expect_close(ctx, "delta dCall/dS", s.grad(), call_delta(p), 1e-10);
  expect_close(ctx, "vega dCall/dSigma", sigma.grad(), call_vega(p), 1e-9);
  expect_close(ctx, "rho dCall/dr", r.grad(), call_rho(p), 1e-9);
}

}  // namespace

int main() {
  TestContext ctx;
  std::cout << "Running Stage 3 tests: taped Black-Scholes and Greeks\n";

  const std::vector<Params> cases = {
      {100.0, 100.0, 0.05, 0.20, 1.0},
      {120.0, 100.0, 0.01, 0.35, 2.0},
      {80.0, 90.0, 0.03, 0.15, 0.5},
  };

  for (const Params& p : cases) {
    run_case(ctx, p);
  }

  if (ctx.failures == 0) {
    std::cout << "All Stage 3 tests passed.\n";
    return 0;
  }

  std::cout << "Stage 3 tests failed: " << ctx.failures << " failure(s).\n";
  return 1;
}
