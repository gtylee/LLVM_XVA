#pragma once

namespace bs {

double normal_pdf(double x);
double normal_cdf(double x);

double call_price(double spot, double strike, double rate, double sigma, double maturity);
double put_price(double spot, double strike, double rate, double sigma, double maturity);

}  // namespace bs
