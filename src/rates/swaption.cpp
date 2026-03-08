#include "rates/swaption.hpp"

#include <stdexcept>

namespace rates {

Swaption::Swaption(VanillaSwap underlying, EuropeanExercise exercise, SettlementType settlement)
    : underlying_(std::move(underlying)), exercise_(exercise), settlement_(settlement) {}

void Swaption::set_pricing_engine(std::shared_ptr<const SwaptionEngine> engine) {
  pricing_engine_ = std::move(engine);
}

const VanillaSwap& Swaption::underlying_swap() const {
  return underlying_;
}

const EuropeanExercise& Swaption::exercise() const {
  return exercise_;
}

SettlementType Swaption::settlement() const {
  return settlement_;
}

SwaptionResults Swaption::results() const {
  if (pricing_engine_ == nullptr) {
    throw std::runtime_error("Swaption pricing engine not set");
  }
  return pricing_engine_->calculate(*this);
}

double Swaption::NPV() const {
  return results().npv;
}

double Swaption::standard_error() const {
  return results().standard_error;
}

}  // namespace rates
