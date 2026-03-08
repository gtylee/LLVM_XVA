#pragma once

#include <cstddef>
#include <cstdint>

namespace bs {

double mc_call_price(
    double spot,
    double strike,
    double rate,
    double sigma,
    double maturity,
    std::size_t paths,
    std::uint64_t seed = 42ULL);

double mc_put_price(
    double spot,
    double strike,
    double rate,
    double sigma,
    double maturity,
    std::size_t paths,
    std::uint64_t seed = 42ULL);

void mc_call_batch(
    const double* spot,
    const double* strike,
    const double* rate,
    const double* sigma,
    const double* maturity,
    double* out,
    std::size_t n,
    std::size_t paths_per_option,
    std::uint64_t seed = 42ULL);

void mc_put_batch(
    const double* spot,
    const double* strike,
    const double* rate,
    const double* sigma,
    const double* maturity,
    double* out,
    std::size_t n,
    std::size_t paths_per_option,
    std::uint64_t seed = 42ULL);

// Intentionally abstraction-heavy and allocation-heavy Monte Carlo baseline.
// This exists as a "what hurts optimizer/JIT" reference implementation.
void mc_call_batch_abstraction_heavy(
    const double* spot,
    const double* strike,
    const double* rate,
    const double* sigma,
    const double* maturity,
    double* out,
    std::size_t n,
    std::size_t paths_per_option,
    std::uint64_t seed = 42ULL);

}  // namespace bs
