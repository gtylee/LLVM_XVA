#include "rates/schedule.hpp"

#include <iostream>
#include <string>

namespace {

struct TestContext {
  int failures = 0;
};

void expect_true(TestContext& ctx, const std::string& label, bool condition) {
  std::cout << (condition ? "[PASS] " : "[FAIL] ") << label << '\n';
  if (!condition) {
    ++ctx.failures;
  }
}

void test_end_of_month_schedule(TestContext& ctx) {
  using namespace rates;
  WeekendOnlyCalendar calendar;
  const Schedule schedule(
      Date(2024, 1, 31),
      Date(2024, 4, 30),
      Period{1, TimeUnit::Months},
      calendar,
      BusinessDayConvention::Following,
      BusinessDayConvention::Following,
      DateGenerationRule::Forward,
      true);

  expect_true(ctx, "schedule has four dates", schedule.size() == 4);
  expect_true(ctx, "february stays end of month", schedule[1] == Date(2024, 2, 29));
  expect_true(ctx, "march weekend adjusts following", schedule[2] == Date(2024, 4, 1));
  expect_true(ctx, "termination date kept", schedule[3] == Date(2024, 4, 30));
}

}  // namespace

int main() {
  TestContext ctx;
  std::cout << "Running rates schedule tests\n";
  test_end_of_month_schedule(ctx);
  if (ctx.failures == 0) {
    std::cout << "All rates schedule tests passed.\n";
    return 0;
  }
  std::cout << "Rates schedule tests failed: " << ctx.failures << " failure(s).\n";
  return 1;
}
