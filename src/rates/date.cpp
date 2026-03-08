#include "rates/date.hpp"

#include <algorithm>
#include <sstream>
#include <stdexcept>

namespace rates {
namespace {

std::chrono::year_month_day make_ymd(int year, unsigned month, unsigned day) {
  const std::chrono::year_month_day ymd{
      std::chrono::year(year), std::chrono::month(month), std::chrono::day(day)};
  if (!ymd.ok()) {
    throw std::runtime_error("Invalid Date");
  }
  return ymd;
}

unsigned last_day_of_month(const std::chrono::year_month& ym) {
  return static_cast<unsigned>(std::chrono::year_month_day_last(ym / std::chrono::last).day());
}

}  // namespace

Date::Date(int year, unsigned month, unsigned day) : days_(std::chrono::sys_days(make_ymd(year, month, day))) {}

Date::Date(std::chrono::sys_days days) : days_(days) {}

int Date::year() const {
  return static_cast<int>(std::chrono::year_month_day(days_).year());
}

unsigned Date::month() const {
  return static_cast<unsigned>(std::chrono::year_month_day(days_).month());
}

unsigned Date::day() const {
  return static_cast<unsigned>(std::chrono::year_month_day(days_).day());
}

std::int64_t Date::serial() const {
  return days_.time_since_epoch().count();
}

int Date::weekday() const {
  const unsigned value = std::chrono::weekday(days_).c_encoding();
  return static_cast<int>(value);
}

std::string Date::iso_string() const {
  std::ostringstream out;
  out << year() << '-';
  if (month() < 10U) {
    out << '0';
  }
  out << month() << '-';
  if (day() < 10U) {
    out << '0';
  }
  out << day();
  return out.str();
}

Date Date::add_days(int days) const {
  return Date(days_ + std::chrono::days(days));
}

Date Date::add_months(int months, bool preserve_eom) const {
  const std::chrono::year_month_day ymd(days_);
  const std::chrono::year_month current_year = ymd.year() / ymd.month();
  const std::chrono::year_month target_year = current_year + std::chrono::months(months);
  const unsigned source_day = static_cast<unsigned>(ymd.day());
  const unsigned target_last_day = last_day_of_month(target_year);
  const unsigned day_value =
      preserve_eom && is_end_of_month(*this) ? target_last_day : std::min(source_day, target_last_day);
  return Date(std::chrono::sys_days(target_year / std::chrono::day(day_value)));
}

Period period_from_frequency(Frequency frequency) {
  switch (frequency) {
    case Frequency::Annual:
      return Period{1, TimeUnit::Years};
    case Frequency::Semiannual:
      return Period{6, TimeUnit::Months};
    case Frequency::Quarterly:
      return Period{3, TimeUnit::Months};
    case Frequency::Monthly:
      return Period{1, TimeUnit::Months};
    case Frequency::NoFrequency:
      break;
  }
  return Period{};
}

bool is_end_of_month(const Date& date) {
  const std::chrono::year_month_day ymd(std::chrono::sys_days{std::chrono::days(date.serial())});
  const std::chrono::year_month ym = ymd.year() / ymd.month();
  return static_cast<unsigned>(ymd.day()) == last_day_of_month(ym);
}

Date end_of_month(const Date& date) {
  const std::chrono::year_month_day ymd(std::chrono::sys_days{std::chrono::days(date.serial())});
  const std::chrono::year_month_day_last eom = (ymd.year() / ymd.month() / std::chrono::last);
  return Date(std::chrono::sys_days(eom));
}

Date Calendar::adjust(const Date& date, BusinessDayConvention convention) const {
  if (convention == BusinessDayConvention::Unadjusted || is_business_day(date)) {
    return date;
  }

  if (convention == BusinessDayConvention::Following || convention == BusinessDayConvention::ModifiedFollowing) {
    Date adjusted = date;
    while (!is_business_day(adjusted)) {
      adjusted = adjusted.add_days(1);
    }
    if (convention == BusinessDayConvention::ModifiedFollowing && adjusted.month() != date.month()) {
      return adjust(date, BusinessDayConvention::Preceding);
    }
    return adjusted;
  }

  Date adjusted = date;
  while (!is_business_day(adjusted)) {
    adjusted = adjusted.add_days(-1);
  }
  return adjusted;
}

Date Calendar::advance(
    const Date& date,
    const Period& period,
    BusinessDayConvention convention,
    bool preserve_eom) const {
  Date unadjusted = date;
  switch (period.unit) {
    case TimeUnit::Days:
      unadjusted = date.add_days(period.length);
      break;
    case TimeUnit::Months:
      unadjusted = date.add_months(period.length, preserve_eom);
      break;
    case TimeUnit::Years:
      unadjusted = date.add_months(12 * period.length, preserve_eom);
      break;
  }
  return adjust(unadjusted, convention);
}

bool WeekendOnlyCalendar::is_business_day(const Date& date) const {
  const int weekday = date.weekday();
  return weekday != 0 && weekday != 6;
}

}  // namespace rates
