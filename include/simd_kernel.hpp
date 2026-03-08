#pragma once

#include <cstddef>

namespace bs {

void bs_call_batch(
    const double* spot,
    const double* strike,
    const double* rate,
    const double* sigma,
    const double* maturity,
    double* out,
    std::size_t n);

void bs_put_batch(
    const double* spot,
    const double* strike,
    const double* rate,
    const double* sigma,
    const double* maturity,
    double* out,
    std::size_t n);

}  // namespace bs
