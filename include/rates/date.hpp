#pragma once

#include <chrono>
#include <compare>
#include <cstdint>
#include <string>

namespace rates {

enum class BusinessDayConvention {
  Unadjusted,
  Following,
  ModifiedFollowing,
  Preceding,
};

enum class TimeUnit {
  Days,
  Months,
  Years,
};

enum class Frequency {
  NoFrequency = 0,
  Annual = 1,
  Semiannual = 2,
  Quarterly = 4,
  Monthly = 12,
};

struct Period {
  int length = 0;
  TimeUnit unit = TimeUnit::Days;
};

class Date {
 public:
  Date() = default;
  Date(int year, unsigned month, unsigned day);
  explicit Date(std::chrono::sys_days days);

  int year() const;
  unsigned month() const;
  unsigned day() const;

  std::int64_t serial() const;
  int weekday() const;
  std::string iso_string() const;

  Date add_days(int days) const;
  Date add_months(int months, bool end_of_month = false) const;

  friend bool operator==(const Date& lhs, const Date& rhs) = default;
  friend auto operator<=>(const Date& lhs, const Date& rhs) = default;

  std::chrono::sys_days days_{};
};

Period period_from_frequency(Frequency frequency);
bool is_end_of_month(const Date& date);
Date end_of_month(const Date& date);

class Calendar {
 public:
  virtual ~Calendar() = default;

  virtual bool is_business_day(const Date& date) const = 0;

  Date adjust(const Date& date, BusinessDayConvention convention) const;
  Date advance(
      const Date& date,
      const Period& period,
      BusinessDayConvention convention,
      bool end_of_month = false) const;
};

class WeekendOnlyCalendar final : public Calendar {
 public:
  bool is_business_day(const Date& date) const override;
};

}  // namespace rates
