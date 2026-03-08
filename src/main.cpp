#include "bs_formula.hpp"

#include <iomanip>
#include <iostream>

int main() {
  const double spot = 100.0;
  const double strike = 100.0;
  const double rate = 0.05;
  const double sigma = 0.2;
  const double maturity = 1.0;

  const double call = bs::call_price(spot, strike, rate, sigma, maturity);
  const double put = bs::put_price(spot, strike, rate, sigma, maturity);

  std::cout << std::fixed << std::setprecision(6);
  std::cout << "Call: " << call << '\n';
  std::cout << "Put : " << put << '\n';
  return 0;
}
