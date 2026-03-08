#include "rates/xva_netting.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace rates {

NettingSet::NettingSet(
    std::string id,
    std::vector<NettingTrade> trades,
    Counterparty counterparty,
    Counterparty own_party,
    std::optional<CsaTerms> csa_terms)
    : id_(std::move(id)),
      trades_(std::move(trades)),
      counterparty_(std::move(counterparty)),
      own_party_(std::move(own_party)),
      csa_terms_(std::move(csa_terms)) {
  if (id_.empty()) {
    throw std::runtime_error("NettingSet requires an id");
  }
  if (trades_.empty()) {
    throw std::runtime_error("NettingSet requires at least one trade");
  }
  for (const NettingTrade& trade : trades_) {
    if (trade.id.empty()) {
      throw std::runtime_error("NettingSet trades require ids");
    }
  }
  if (csa_terms_.has_value()) {
    if (csa_terms_->call_frequency_steps == 0) {
      throw std::runtime_error("CSA call frequency must be at least one step");
    }
    if (csa_terms_->counterparty_threshold < 0.0 || csa_terms_->own_threshold < 0.0 ||
        csa_terms_->minimum_transfer_amount < 0.0) {
      throw std::runtime_error("CSA thresholds and MTA must be non-negative");
    }
  }
}

const std::string& NettingSet::id() const {
  return id_;
}

const std::vector<NettingTrade>& NettingSet::trades() const {
  return trades_;
}

const Counterparty& NettingSet::counterparty() const {
  return counterparty_;
}

const Counterparty& NettingSet::own_party() const {
  return own_party_;
}

const std::optional<CsaTerms>& NettingSet::csa_terms() const {
  return csa_terms_;
}

double target_collateral(double unsecured_exposure, const CsaTerms& terms) {
  double target = terms.independent_amount;
  if (unsecured_exposure > terms.counterparty_threshold) {
    target += unsecured_exposure - terms.counterparty_threshold;
  } else if (unsecured_exposure < -terms.own_threshold) {
    target += unsecured_exposure + terms.own_threshold;
  }
  return target;
}

CollateralState update_collateral_state(
    const CollateralState& current, double unsecured_exposure, const CsaTerms& terms) {
  if (!terms.enabled) {
    return current;
  }
  const double target = target_collateral(unsecured_exposure, terms);
  if (std::fabs(target - current.balance) < terms.minimum_transfer_amount) {
    return current;
  }
  return CollateralState{target};
}

double collateralized_exposure(double portfolio_npv, const CollateralState& collateral) {
  return portfolio_npv - collateral.balance;
}

}  // namespace rates
