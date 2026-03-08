#pragma once

#include "rates/xva_netting.hpp"

#include <memory>
#include <vector>

namespace rates {

Date mixed_swap_portfolio_start_date();
Date mixed_swap_portfolio_maturity_date();

VanillaSwap make_swap_from_dates(
    SwapType type,
    double nominal,
    double fixed_rate,
    const Date& start_date,
    const Date& end_date,
    const std::shared_ptr<IborIndex>& index);

std::vector<NettingTrade> make_mixed_swap_portfolio(
    const std::shared_ptr<IborIndex>& index,
    double par_rate,
    const Date& start_date = Date(2026, 1, 2));

double total_notional(const std::vector<NettingTrade>& trades);

}  // namespace rates
