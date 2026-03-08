#pragma once

#include "dual_number.hpp"

namespace bs {

aad::Var taped_normal_cdf(const aad::Var& x);
aad::Var taped_call_price(
    const aad::Var& spot,
    const aad::Var& strike,
    const aad::Var& rate,
    const aad::Var& sigma,
    const aad::Var& maturity);
aad::Var taped_put_price(
    const aad::Var& spot,
    const aad::Var& strike,
    const aad::Var& rate,
    const aad::Var& sigma,
    const aad::Var& maturity);

}  // namespace bs
