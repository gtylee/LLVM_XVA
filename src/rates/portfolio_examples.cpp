#include "rates/portfolio_examples.hpp"

namespace rates {

Date mixed_swap_portfolio_start_date() {
  return Date(2026, 1, 2);
}

Date mixed_swap_portfolio_maturity_date() {
  return Date(2035, 1, 2);
}

VanillaSwap make_swap_from_dates(
    SwapType type,
    double nominal,
    double fixed_rate,
    const Date& start_date,
    const Date& end_date,
    const std::shared_ptr<IborIndex>& index) {
  const auto calendar = std::make_shared<WeekendOnlyCalendar>();
  const Schedule schedule(
      start_date,
      end_date,
      Period{1, TimeUnit::Years},
      *calendar,
      BusinessDayConvention::ModifiedFollowing,
      BusinessDayConvention::ModifiedFollowing);
  return VanillaSwap(type, nominal, schedule, schedule, fixed_rate, DayCountConvention::Actual365Fixed, index);
}

std::vector<NettingTrade> make_mixed_swap_portfolio(
    const std::shared_ptr<IborIndex>& index, double par_rate, const Date& start_date) {
  struct SwapSpec {
    const char* id;
    SwapType type;
    double nominal;
    double coupon_spread;
    int maturity_year;
  };

  const std::vector<SwapSpec> specs = {
      {"swap_01", SwapType::Payer, 1'000'000.0, -0.0040, 2028},
      {"swap_02", SwapType::Receiver, 900'000.0, -0.0025, 2029},
      {"swap_03", SwapType::Payer, 1'250'000.0, -0.0010, 2030},
      {"swap_04", SwapType::Receiver, 800'000.0, 0.0005, 2031},
      {"swap_05", SwapType::Payer, 1'100'000.0, 0.0015, 2032},
      {"swap_06", SwapType::Receiver, 950'000.0, 0.0030, 2033},
      {"swap_07", SwapType::Payer, 1'300'000.0, -0.0030, 2034},
      {"swap_08", SwapType::Receiver, 700'000.0, 0.0020, 2035},
      {"swap_09", SwapType::Payer, 850'000.0, 0.0045, 2031},
      {"swap_10", SwapType::Receiver, 1'050'000.0, -0.0015, 2034},
  };

  std::vector<NettingTrade> trades;
  trades.reserve(specs.size());
  for (const SwapSpec& spec : specs) {
    trades.push_back(NettingTrade{
        spec.id,
        make_swap_from_dates(
            spec.type,
            spec.nominal,
            par_rate + spec.coupon_spread,
            start_date,
            Date(spec.maturity_year, 1, 2),
            index),
    });
  }
  return trades;
}

double total_notional(const std::vector<NettingTrade>& trades) {
  double total = 0.0;
  for (const NettingTrade& trade : trades) {
    total += trade.swap.nominal();
  }
  return total;
}

}  // namespace rates
