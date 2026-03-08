#pragma once

#include "rates/vanilla_swap.hpp"
#include "rates/xva_credit.hpp"

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace rates {

struct CsaTerms {
  bool enabled = true;
  double counterparty_threshold = 0.0;
  double own_threshold = 0.0;
  double independent_amount = 0.0;
  double minimum_transfer_amount = 0.0;
  std::size_t call_frequency_steps = 1;
  std::size_t margin_lag_steps = 0;
};

struct CollateralState {
  double balance = 0.0;
};

struct NettingTrade {
  std::string id;
  VanillaSwap swap;
};

class NettingSet {
 public:
  NettingSet(
      std::string id,
      std::vector<NettingTrade> trades,
      Counterparty counterparty,
      Counterparty own_party,
      std::optional<CsaTerms> csa_terms = std::nullopt);

  const std::string& id() const;
  const std::vector<NettingTrade>& trades() const;
  const Counterparty& counterparty() const;
  const Counterparty& own_party() const;
  const std::optional<CsaTerms>& csa_terms() const;

 private:
  std::string id_;
  std::vector<NettingTrade> trades_;
  Counterparty counterparty_;
  Counterparty own_party_;
  std::optional<CsaTerms> csa_terms_;
};

double target_collateral(double unsecured_exposure, const CsaTerms& terms);
CollateralState update_collateral_state(
    const CollateralState& current, double unsecured_exposure, const CsaTerms& terms);
double collateralized_exposure(double portfolio_npv, const CollateralState& collateral);

}  // namespace rates
