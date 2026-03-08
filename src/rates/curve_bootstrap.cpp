#include "rates/curve_bootstrap.hpp"

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace rates {
namespace {

double discount_at_or_before(
    const Date& date,
    const std::vector<Date>& dates,
    Date reference_date,
    DayCountConvention day_count,
    const std::vector<double>& discounts) {
  for (std::size_t i = 0; i < dates.size(); ++i) {
    if (dates[i] == date) {
      return discounts[i];
    }
  }
  if (dates.empty()) {
    throw std::runtime_error("Bootstrap requires at least one prior discount factor");
  }
  const LogLinearDiscountCurve curve(reference_date, dates, discounts, day_count);
  const YieldTermStructure& yts = curve;
  return yts.discount(date);
}

double bootstrap_deposit_discount(
    Date reference_date, const RateInstrumentQuote& instrument, DayCountConvention day_count) {
  const double accrual = year_fraction(reference_date, instrument.maturity, day_count);
  if (accrual <= 0.0) {
    throw std::runtime_error("Deposit instrument requires positive accrual");
  }
  return 1.0 / (1.0 + instrument.quote * accrual);
}

double bootstrap_swap_discount(
    Date reference_date,
    const RateInstrumentQuote& instrument,
    DayCountConvention day_count,
    const Calendar& calendar,
    BusinessDayConvention convention,
    const std::vector<Date>& dates,
    const std::vector<double>& discounts) {
  const Schedule schedule(
      reference_date,
      instrument.maturity,
      Period{1, TimeUnit::Years},
      calendar,
      convention,
      convention);
  if (schedule.size() < 2) {
    throw std::runtime_error("Swap instrument requires at least one payment date");
  }

  double fixed_leg_pv_known = 0.0;
  for (std::size_t i = 1; i + 1 < schedule.size(); ++i) {
    const double accrual = year_fraction(schedule[i - 1], schedule[i], day_count);
    fixed_leg_pv_known += instrument.quote * accrual *
                          discount_at_or_before(schedule[i], dates, reference_date, day_count, discounts);
  }

  const double last_accrual =
      year_fraction(schedule[schedule.size() - 2], schedule[schedule.size() - 1], day_count);
  const double numerator = 1.0 - fixed_leg_pv_known;
  const double denominator = 1.0 + instrument.quote * last_accrual;
  if (denominator <= 0.0) {
    throw std::runtime_error("Invalid swap quote leads to non-positive bootstrap denominator");
  }
  return numerator / denominator;
}

}  // namespace

std::shared_ptr<const LogLinearDiscountCurve> bootstrap_log_linear_discount_curve(
    Date reference_date,
    const std::vector<RateInstrumentQuote>& instruments,
    DayCountConvention day_count,
    const Calendar& calendar,
    BusinessDayConvention convention) {
  if (instruments.empty()) {
    throw std::runtime_error("bootstrap_log_linear_discount_curve requires instruments");
  }

  std::vector<RateInstrumentQuote> sorted_instruments = instruments;
  for (RateInstrumentQuote& instrument : sorted_instruments) {
    instrument.maturity = calendar.adjust(instrument.maturity, convention);
  }
  std::sort(
      sorted_instruments.begin(),
      sorted_instruments.end(),
      [](const RateInstrumentQuote& lhs, const RateInstrumentQuote& rhs) {
        return lhs.maturity < rhs.maturity;
      });

  std::vector<Date> dates;
  std::vector<double> discounts;
  dates.reserve(sorted_instruments.size());
  discounts.reserve(sorted_instruments.size());

  for (const RateInstrumentQuote& instrument : sorted_instruments) {
    if (!dates.empty() && instrument.maturity <= dates.back()) {
      throw std::runtime_error("Curve instruments must have strictly increasing maturities");
    }

    double discount = 0.0;
    if (instrument.type == RateInstrumentType::Deposit) {
      discount = bootstrap_deposit_discount(reference_date, instrument, day_count);
    } else {
      discount = bootstrap_swap_discount(
          reference_date,
          instrument,
          day_count,
          calendar,
          convention,
          dates,
          discounts);
    }

    if (!(discount > 0.0)) {
      throw std::runtime_error("Bootstrapped discount factor must be positive");
    }
    dates.push_back(instrument.maturity);
    discounts.push_back(discount);
  }

  return std::make_shared<LogLinearDiscountCurve>(
      reference_date, std::move(dates), std::move(discounts), day_count);
}

}  // namespace rates
