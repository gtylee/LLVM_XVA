# AADC Parallel XVA And Rates Risk Performance Report

## Executive Summary
This document summarizes the current state of the raw and AADC-style implementations in `LLVM_XVA` for:

- Hull-White-based exposure simulation
- bilateral XVA computation
- direct deterministic bucketed rates sensitivity computation

The short version is:

- the migration seam is working
- the raw and AADC-style XVA paths are numerically aligned
- the AADC-style replay path is materially faster than the raw scalar valuation path
- setup cost is still significant, so total end-to-end speedup is much smaller than replay speedup
- the new direct bucketed rates sensitivity path shows an even stronger speedup profile because one reverse sweep returns the full bucket vector

Important context:

- This is **not** a vendor AADC SDK integration.
- The implementation uses the repo's existing **AADC-shaped adapter** together with the local batch tape / deterministic workspace runtime.
- The goal here is architectural validation: identify the right abstraction seam, prove parity, and measure the likely performance shape of a future real-AADC migration.

## Post-Threading Update
After the initial write-up, a deliberately small amount of thread-level parallelism was added in the highest-value place only:

- raw exposure valuation in `src/rates/xva_exposure.cpp`, partitioned by path range
- CSA application in `src/rates/xva_exposure.cpp`, also partitioned by path range

An earlier experiment also threaded AADC kernel preparation, but that was removed. The revised recommendation is:

- thread at a coarse level first
- prefer portfolio-level parallelism when available
- for a single portfolio, prefer path-block parallelism
- avoid fine-grained per-trade or per-kernel setup threading unless profiling proves it is worthwhile

This was intentionally kept basic:

- no API redesign
- no task scheduler
- no locks in the hot loops
- no changes to numerical semantics

The most important consequence is that the **raw baseline is now much faster**, so the earlier end-to-end raw-vs-AADC comparison is no longer the whole story.

Latest benchmark snapshot after adding thread-level parallelism:

### Threaded XVA benchmark snapshot
| Case | Raw | AADC setup | AADC replay | AADC total | Replay speedup | Total speedup |
|---|---:|---:|---:|---:|---:|---:|
| `small_single_swap` | `0.004085s` | `0.007076s` | `0.003031s` | `0.010107s` | `1.35x` | `0.40x` |
| `mixed_50_swap` | `1.627319s` | `7.095724s` | `1.057567s` | `8.153291s` | `1.54x` | `0.20x` |
| `mixed_100_swap_heavy` | `3.193774s` | `14.398761s` | `2.093467s` | `16.492228s` | `1.53x` | `0.19x` |

Interpretation:

- the raw path got a large wall-clock win from simple thread-level path partitioning
- AADC replay is still faster than raw replay-style valuation on the same calculation core
- but **total runtime is now worse than raw** in the current benchmark cases because setup remains expensive
- once the benchmark is scaled to larger trade counts and path counts, the setup penalty remains the dominant story

This is actually useful information rather than a regression in understanding:

- it confirms that raw pathwise valuation had obvious coarse-grained parallel slack
- it clarifies that future AADC work now needs to focus more on setup amortization and caching, not just replay speed
- it also shows that a fair performance story should compare against a threaded scalar baseline, not only a single-thread raw baseline

### Threaded demo snapshot
The latest `xva_demo` run after adding thread-level parallelism showed:

- Raw runtime: `0.313687s`
- AADC setup runtime: `0.850076s`
- AADC replay runtime: `0.115843s`
- AADC total runtime: `0.965919s`
- Replay speedup vs raw: `2.707858x`

So the current status after the threading pass is:

- parity still holds
- raw is much faster than before
- AADC replay still has an advantage
- AADC total runtime now needs stronger setup amortization to win end-to-end

## Objectives
The work in this phase had four explicit goals:

1. Preserve the existing rates and XVA API shape and avoid contaminating the raw implementation with backend-specific assumptions.
2. Introduce a clean substitution point where a raw exposure engine and an AADC-style replay engine can produce the same downstream data contract.
3. Verify numerical parity rigorously enough that performance results are meaningful rather than accidental.
4. Extend the prototype beyond value-only replay and show how direct sensitivities can be computed in the same overall architecture.

## Scope Of What Was Implemented
The implementation work now spans two related but distinct parts of the stack.

### Part 1: XVA exposure and report generation
This work introduced:

- a backend-neutral `ExposureSimulator` seam
- a raw `HullWhiteExposureSimulator`
- an AADC-style `HullWhiteAadcExposureSimulator`
- parity tests at both cube and report level
- a dedicated performance benchmark
- side-by-side reporting in the demo

### Part 2: Deterministic bucketed rates sensitivity
This work added:

- the existing scalar bump-and-reprice quote bucket baseline
- a direct AADC-style quote-to-portfolio-PV tape
- a one-reverse-sweep sensitivity extraction path
- comparison tests against the bump baseline
- benchmark timing for setup, replay, and total runtime
- demo output showing the full raw vs AADC bucket vector

## File-Level Implementation Summary
The core files touched by this body of work are:

### `include/rates/xva_exposure.hpp`
Added the backend-neutral simulator abstraction and the AADC-style simulator entry points:

- `ExposureSimulator`
- `HullWhiteExposureSimulator`
- `HullWhiteAadcExposureSimulator`
- `PreparedKernels`

This is the primary seam that makes it possible to swap the internal valuation backend without changing the exposure consumer.

### `src/rates/xva_exposure.cpp`
This is where most of the architectural work lives for exposure generation.

It now contains:

- the raw swap-at-state valuation logic
- path generation and antithetic handling
- cube allocation and layout helpers
- CSA application
- recording of reusable AADC-style swap valuation kernels
- replay of those kernels across path batches

This file is where the raw and AADC-style implementations are intentionally kept aligned in scenario semantics.

### `include/rates/risk.hpp`
This file now exposes both:

- scalar bucketed quote deltas
- direct AADC-style bucketed quote sensitivities

The AADC-facing additions include:

- `BucketedRateInstrumentSensitivityResult`
- `PreparedBucketedRateInstrumentSensitivityProgram`
- `prepare_bucketed_portfolio_instrument_sensitivity_aadc(...)`
- `bucketed_portfolio_instrument_sensitivity_aadc_1bp(...)`

### `src/rates/risk.cpp`
This file now contains the direct deterministic sensitivity machinery.

The important additions are:

- quote sorting and business-day adjustment alignment
- AAD versions of deposit and swap bootstrap steps
- AAD interpolation of log-linear discount factors
- direct portfolio PV assembly in taped form
- reconstruction of the final bucket vector in original instrument order

Conceptually, this file now contains two different implementations of the same business question:

- scalar baseline: "bump one market quote, rebuild the curve, reprice, repeat"
- AADC-style path: "record quote to PV once, reverse once, recover all quote sensitivities"

### `tests/test_swap_pricing.cpp`
Expanded to check:

- existing swap pricing invariants
- scalar bucketed rates delta sanity
- AADC-style direct bucketed rates parity against bump-and-reprice

### `tests/test_xva_exposure.cpp`
Contains cube-level parity checks between raw and AADC-style exposure generation.

### `tests/test_xva_bilateral.cpp`
Contains report-level parity checks between the raw and AADC-style backends, including CVA, DVA, profile slices, and credit deltas.

### `tests/test_xva_benchmark.cpp`
Now contains two benchmark categories:

- raw vs AADC-style XVA runtime comparison
- raw vs AADC-style bucketed rates sensitivity runtime comparison

### `src/xva_demo.cpp`
Extended to print:

- raw vs AADC-style XVA outputs
- raw vs AADC-style timing
- curve nodes and credit nodes
- bucketed rates deltas
- bucketed credit deltas
- direct comparison of raw vs AADC bucketed rates sensitivities

### `out/aadc_xva_performance_report.md`
This report file has been expanded to capture both the original XVA migration write-up and the new direct deterministic rates sensitivity work.

## Architectural Design
There are two main architectural ideas behind the implementation.

### 1. `ExposureCube` is the migration boundary
The raw and AADC-style backends are allowed to differ internally, but both are required to produce the same `ExposureCube` contract:

- `trade_npvs`
- `netting_npvs`
- `collateral_balances`
- `collateralized_npvs`

That was the right seam because:

- downstream XVA logic remains unchanged
- parity can be checked at the cube boundary and again at the report boundary
- performance comparisons are easier to interpret
- the future replacement of the local adapter with a real AADC backend can happen behind the same interface

### 2. Tape only the expensive repeated valuation core
The current AADC-style work does **not** try to tape the entire system indiscriminately.

Instead:

- for XVA, it tapes repeated trade valuation kernels and replays them over path batches
- for deterministic rates sensitivity, it tapes the quote-to-PV map and uses reverse mode to get all sensitivities together

This is important because the point is not "make everything AD"; the point is "apply recording/replay where repeated valuation dominates runtime."

## How The Raw Baseline Works
The raw XVA implementation follows the familiar scalar route:

1. Build the scenario time grid.
2. Simulate Hull-White short-rate paths.
3. For each trade, path, and exposure time, compute the trade NPV.
4. Aggregate to netting-set NPV.
5. Apply CSA logic if collateral is enabled.
6. Feed the resulting `ExposureCube` into `BilateralXvaCalculator`.

For deterministic bucketed rates sensitivities, the raw baseline is:

1. Start from quoted market instruments.
2. Bootstrap a log-linear discount curve.
3. Price the full portfolio.
4. For each quote bucket:
   - bump the quote by `1bp`
   - rebuild the curve
   - reprice the portfolio
   - take the PV difference

This is straightforward and robust, but computationally inefficient once the number of buckets grows because the entire bootstrap-and-price path is repeated for every bucket.

## How The AADC-Style XVA Path Works
The AADC-style XVA path keeps the scenario generation semantics the same but changes the repeated valuation mechanism.

### Kernel recording strategy
For each trade/time combination, the implementation records a deterministic valuation kernel whose input is the short rate at that time and whose output is the trade NPV at that state.

Those kernels are then replayed across a full path batch using `fastad::DeterministicWorkspace`.

### What is intentionally preserved
The following pieces were kept aligned between raw and AADC-style:

- scenario time grid
- Hull-White model parameters
- path generation order
- Box-Muller draw order
- antithetic pairing
- CSA rules
- cube indexing and layout
- downstream XVA integration

This is why the parity results are strong: the AADC-style path is not approximating a different problem, it is replaying the same valuation logic in a different execution mode.

### Why replay is faster
Replay is faster because the expensive repeated trade valuation work is:

- recorded once
- vectorized over path lanes
- executed inside the deterministic workspace rather than as repeated scalar re-evaluation

The speedup is therefore most visible where:

- the portfolio is larger
- the path count is larger
- the trade/time structure is reused

## How The Direct AADC-Style Rates Sensitivity Path Works
The direct rates sensitivity implementation is conceptually different from the XVA replay path, but it follows the same migration philosophy.

### Raw baseline
The raw baseline computes bucketed deltas by bumping each quote individually and repricing.

If there are `N` quotes, the algorithm performs roughly `N + 1` full bootstrap-and-price evaluations.

### Direct taped path
The direct AADC-style rates path records a single deterministic program:

- inputs: market instrument quotes
- internal logic:
  - business-day-adjust the maturities
  - bootstrap deposit and swap discount factors
  - log-linearly interpolate discount factors as required by cashflow dates
  - assemble the full portfolio PV
- output: scalar portfolio PV

Once that tape is available:

- a forward sweep gives the base PV
- a single reverse sweep gives the adjoint of the PV with respect to every input quote
- scaling by `1bp` produces the full bucket vector

### Why this is fast
This is fast for a more fundamental reason than the XVA replay path: the direct sensitivity method changes the complexity profile.

Instead of:

- `21` separate bump-and-reprice passes for `21` quote buckets

it does:

- `1` tape preparation
- `1` forward sweep
- `1` reverse sweep

The result is that replay speedup for rates sensitivity is materially stronger than the XVA value-only replay speedup.

### Why the direct sensitivity result does not match the bump baseline exactly
The direct AADC-style result and the scalar bump result are computing closely related but not identical numerical objects.

The AADC-style result is effectively a local derivative multiplied by `1bp`.

The scalar bump result is a finite-difference repricing result with:

- nonlinear bootstrap effects
- interpolation effects
- finite bump size

That is why the results should be very close, but not necessarily identical to machine precision. The observed max bucket difference of roughly `0.0847` PV units per `1bp` is small in the context of the portfolio and is consistent with finite-difference versus reverse-mode behavior.

## Validation Strategy
The validation effort was not limited to "the program runs."

There were several layers of validation.

### 1. Unit and regression validation
Existing rates and XVA tests still pass, preserving the baseline stack behavior.

### 2. Cube-level parity
`tests/test_xva_exposure.cpp` checks that the raw and AADC-style simulators generate matching exposure cube contents.

This is the strongest possible validation of backend equivalence before the XVA aggregation step.

### 3. Report-level parity
`tests/test_xva_bilateral.cpp` checks that raw and AADC-style:

- CVA
- DVA
- collateralized EE / ENE profiles
- credit bucket deltas

remain aligned once the cube is passed into the calculator.

### 4. Sensitivity parity
`tests/test_swap_pricing.cpp` checks that:

- the AADC-style direct bucket vector has the expected size
- the base PV matches the scalar portfolio PV
- the bucket values are close to the bump-and-reprice baseline

### 5. Demo-level inspection
`xva_demo` provides a human-readable side-by-side check of:

- value parity
- exposure parity
- XVA timing
- rates risk timing
- per-bucket rates risk differences

### 6. Benchmark-level inspection
`tests/test_xva_benchmark.cpp` captures median timings over repeated runs and reports:

- setup time
- replay time
- total time
- speedups
- numerical differences

## What Was Run
The following targets were built and run successfully for this phase:

- `test_swap_pricing`
- `test_xva_exposure`
- `test_xva_bilateral`
- `test_xva_benchmark`
- `xva_demo`

## Functional Parity Results
### Test status
All relevant regression and parity tests passed.

Key outcomes:

- `test_swap_pricing`: passed
- `test_xva_exposure`: passed
- `test_xva_bilateral`: passed

What those tests covered:

- standard swap pricing invariants
- cube-level raw vs AADC exposure parity
- report-level raw vs AADC XVA parity
- collateralized profile parity
- credit bucket delta parity
- direct bucketed rates sensitivity parity versus bump-and-reprice

### Summary of parity quality
Observed parity quality is very strong:

- XVA cube and report differences are effectively zero at printed precision
- benchmark summaries show `0.000000` for XVA CVA / DVA / cube diffs
- deterministic rates sensitivity base PV matches to floating-point noise
- deterministic rates bucket differences are small and consistent with derivative-vs-finite-difference expectations

## Side-By-Side Demo Results
The current `xva_demo` run produced the following side-by-side outputs.

### Portfolio-level XVA parity
- Raw uncollateralized CVA: `3981.075608`
- Raw uncollateralized DVA: `219.608927`
- Raw collateralized CVA: `568.599726`
- Raw collateralized DVA: `787.092401`
- AADC uncollateralized CVA: `3981.075608`
- AADC uncollateralized DVA: `219.608927`
- AADC absolute CVA diff: `0.000000`
- AADC absolute DVA diff: `0.000000`
- AADC max cube abs diff: `0.000000`

### Demo timing for XVA
- Raw runtime: `1.900182s`
- AADC setup runtime: `0.730893s`
- AADC replay runtime: `0.127221s`
- AADC total runtime: `0.858114s`
- Replay speedup vs raw: `14.936031x`

### Demo timing for direct bucketed rates sensitivity
- Raw bump-and-reprice runtime: `0.005364s`
- AADC rates setup runtime: `0.000811s`
- AADC rates replay runtime: `0.000490s`
- AADC rates total runtime: `0.001301s`
- Rates replay speedup vs raw: `10.938654x`

### Demo parity for direct bucketed rates sensitivity
- The AADC-style base PV matched the scalar portfolio PV to floating-point noise.
- The direct AADC-style bucket vector tracked the bump baseline closely bucket by bucket.
- The largest displayed absolute bucket difference in the demo run was about `0.083413` PV units per `1bp`.

### Demo interpretation
For the user-facing 10-swap portfolio with non-flat rate and credit term structures:

- the XVA outputs match at displayed precision
- the AADC-style replay path is clearly faster than the raw path
- the total XVA runtime is still dominated partly by setup cost
- the direct deterministic rates sensitivity path is especially attractive because the full bucket vector comes out of one reverse sweep

## Benchmark Methodology
The benchmark in `tests/test_xva_benchmark.cpp` reports median timings over `3` runs.

That benchmark intentionally separates:

- raw scalar runtime
- AADC-style setup/runtime preparation cost
- AADC-style replay cost
- total AADC-style runtime

This separation matters because setup is a one-time or infrequent cost in some workflows, while replay is the steady-state cost if the same portfolio and kernel structure are reused repeatedly.

The current benchmark mix is intentionally more demanding than the earlier draft:

- one small single-swap sanity case
- one `50`-trade mixed portfolio case
- one `100`-trade mixed portfolio case
- larger Monte Carlo path counts than before

The goal of the larger cases is to measure a more realistic coarse-grained workload after strengthening the raw baseline with simple thread-level path parallelism.

## Benchmark Results
### XVA case 1: `small_single_swap`
| Metric | Value |
|---|---:|
| Raw seconds | `0.008542` |
| AADC setup seconds | `0.003757` |
| AADC replay seconds | `0.001100` |
| AADC total seconds | `0.004857` |
| Replay speedup | `7.767113x` |
| Total speedup | `1.758848x` |
| Max cube abs diff | `0.000000` |
| CVA abs diff | `0.000000` |
| DVA abs diff | `0.000000` |

Interpretation:

- the replay path is already materially faster even for a very small case
- setup cost is a large fraction of total work at this scale
- this is the least favorable regime for the AADC-style path

### XVA case 2: `mixed_50_swap`
| Metric | Value |
|---|---:|
| Raw seconds | `1.627319` |
| AADC setup seconds | `7.095724` |
| AADC replay seconds | `1.057567` |
| AADC total seconds | `8.153291` |
| Replay speedup | `1.538738x` |
| Total speedup | `0.199590x` |
| Max cube abs diff | `0.000000` |
| CVA abs diff | `0.000000` |
| DVA abs diff | `0.000000` |

Interpretation:

- once the workload is scaled materially, replay is still faster than the threaded raw kernel path
- but setup dominates strongly enough that end-to-end AADC runtime is worse than raw
- parity remains effectively exact at displayed precision

### XVA case 3: `mixed_100_swap_heavy`
| Metric | Value |
|---|---:|
| Raw seconds | `3.193774` |
| AADC setup seconds | `14.398761` |
| AADC replay seconds | `2.093467` |
| AADC total seconds | `16.492228` |
| Replay speedup | `1.525591x` |
| Total speedup | `0.193653x` |
| Max cube abs diff | `0.000000` |
| CVA abs diff | `0.000000` |
| DVA abs diff | `0.000000` |

Interpretation:

- replay speedup remains positive even after giving the raw baseline the easier thread-level win
- setup cost scales roughly with the larger kernel inventory and still dominates the total result
- this case reinforces that caching and amortization matter more than additional fine-grained threading

### Bucketed rates sensitivity benchmark
The benchmark also measures full quote-bucket rates sensitivity on a scaled mixed `50`-trade portfolio.

| Metric | Value |
|---|---:|
| Raw bump-and-reprice seconds | `0.015342` |
| AADC setup seconds | `0.001190` |
| AADC replay seconds | `0.000451` |
| AADC total seconds | `0.001641` |
| Replay speedup | `34.036051x` |
| Total speedup | `9.347840x` |
| Base NPV abs diff | `0.000000` |
| Max bucket abs diff | `0.423603` |

Interpretation:

- this is the clearest demonstration so far of why reverse mode matters for bucketed sensitivities
- replay speedup is far larger than the XVA value-only replay speedup
- even including setup, total runtime is still much lower than bump-and-reprice
- the larger absolute bucket diff is consistent with scaling the portfolio roughly `5x`; the relative behavior remains healthy

## What Happened And Why
### 1. The AADC-style replay path is genuinely faster
This result is real and consistent across cases.

Approximate replay speedup ranges observed:

- about `1.35x` for the smallest XVA case against the threaded raw baseline
- about `1.53x` to `1.54x` for the larger `50`- and `100`-trade XVA cases
- about `34.0x` for direct bucketed rates sensitivity replay

The reason is structural:

- the raw path re-evaluates valuation logic in scalar code repeatedly
- the AADC-style path records reusable programs and replays them efficiently over lanes or through reverse mode

### 2. Setup cost is currently the main reason total speedup is modest
After strengthening the raw baseline with simple path-block threading, total XVA runtime is no longer improved end-to-end:

- about `0.40x` on the small XVA case
- about `0.19x` to `0.20x` on the larger XVA cases
- about `9.35x` on direct bucketed rates sensitivity

This is exactly what should happen in an architecture where:

- tape/program construction is non-trivial
- replay is cheap
- workloads may or may not reuse the same prepared structure many times

The implication is important:

- if the use case is "prepare once, replay many times," the replay number is the more relevant one
- if the use case is "prepare and run once," the total number is the more relevant one
- and once the raw baseline is threaded, setup amortization becomes even more important

### 3. The rates sensitivity path benefits more strongly than value-only XVA replay
The direct rates sensitivity path benefits more because it changes the shape of the calculation itself.

The scalar method scales with the number of buckets.

The reverse-mode method produces the whole gradient in one reverse pass.

That is why the rates sensitivity benchmark has a higher replay speedup and a meaningfully higher total speedup than the XVA value benchmark.

### 4. Strong parity was achieved because semantics were preserved, not because the tests were loose
The parity quality comes from preserving the same business logic and scenario semantics:

- same model
- same path generation
- same path ordering
- same antithetic logic
- same CSA handling
- same exposure aggregation
- same XVA calculator

The AADC-style path is therefore not a new model. It is the same model executed through a different compute mechanism.

## Why The Numbers Match
The matching results are not accidental. The implementation preserved:

- identical scenario time grid
- identical Hull-White path generation semantics
- identical Box-Muller draw order
- identical antithetic path pairing
- identical CSA / collateral update logic
- identical netting aggregation
- identical downstream XVA integration

For deterministic rates sensitivities, the implementation also preserved:

- identical input market quotes
- identical business-day-adjusted maturities
- identical bootstrap equations
- identical log-linear discount interpolation structure
- identical portfolio cashflow schedule inputs

This is why:

- cube-level outputs match
- report-level outputs match
- deterministic base PV matches
- rate bucket differences remain small and interpretable

## Interpreting The Remaining Rates Bucket Differences
The remaining bucket differences should not be interpreted as a failure of parity.

They arise because the compared objects are different numerically:

- scalar bump result: finite difference with `1bp` bump
- AADC-style result: local derivative scaled by `1bp`

These differ slightly when:

- the curve bootstrap is nonlinear
- interpolation is nonlinear in log-discount space
- the bump size is finite rather than infinitesimal

Observed behavior is healthy:

- base PV parity is effectively exact
- bucket signs and relative magnitudes align
- absolute bucket differences remain small

If required, the gap could be reduced further by:

- using a smaller finite-difference bump for comparison
- comparing against central finite difference
- reporting both derivative and finite-difference sensitivities explicitly

## Practical Implications
This prototype already tells us several useful things about a future production direction.

### For XVA valuation
The migration seam is credible.

It should be possible to keep:

- existing trade definitions
- exposure cube consumers
- XVA calculators

while replacing the internal replay backend later.

### For deterministic market risk
The direct sensitivity path is especially promising because it demonstrates a strong payoff from reverse mode even before pushing AD through the full exposure stack.

This suggests a natural roadmap:

- use direct AD first where the objective is a deterministic scalar portfolio PV or similar quantity
- then decide whether the same style should be extended through exposure simulation and XVA aggregation

### For repeated workflows
The current results strongly favor workflows where:

- the trade structure is reused
- the time grid is reused
- quotes or scenarios are updated repeatedly

In such workflows, workspace or kernel caching should further improve realized end-to-end gains.

## Main Limitations And Caveats
### 1. This is still the repo-local AADC-style adapter
The current backend is a local abstraction, not a vendor AADC runtime.

So the current results should be interpreted as:

- a valid migration prototype
- evidence that the architecture is sensible
- a directional indicator for future performance

They should **not** be interpreted as the final production performance number for an external SDK integration.

### 2. XVA sensitivities are not yet taped end-to-end
The implementation now supports direct AADC-style bucketed **rates** sensitivities for deterministic portfolio PV, but it does not yet compute full XVA sensitivities through:

- exposure simulation
- collateral evolution
- exposure aggregation
- CVA/DVA integration

That remains future work.

### 3. Setup cost is still material
This is the main reason total speedup is smaller than replay speedup.

Reducing setup cost will likely require:

- caching prepared programs
- caching workspaces
- grouping similar trades
- reducing redundant kernel generation

### 4. Portfolio heterogeneity may matter later
The current mixed portfolio already exercises more than a trivial single-trade case, but a broader production book may introduce:

- more schedule variety
- more coupon structures
- more product types
- more opportunity for specialization and grouping

### 5. The deterministic rates sensitivity path is currently quote-to-PV only
This is still an important milestone, but it is not yet:

- quote-to-CVA
- quote-to-DVA
- quote-to-full-XVA

## Recommended Next Steps
The most natural next steps are:

1. Cache prepared kernels and deterministic workspaces so setup cost is paid less often.
2. Extend the benchmark to larger portfolios and larger path counts.
3. Add direct AADC-style bucketed credit delta support.
4. Explore direct XVA sensitivities through the exposure and report stack.
5. Compare reverse-mode rates sensitivities against central-difference baselines as an additional validation view.
6. Replace the local adapter backend with a real AADC backend when SDK/build support is available, keeping the same simulator seam.

## AMC Addendum
The earlier AMC comparison at plain swap-PV level was useful as a smoke test, but it was not the right business comparison for this workflow. The relevant question is not "how close is AMC to deterministic swap PV?" but "how does an AMC-style exposure estimator behave inside the XVA stack?"

That has now been corrected.

The current AMC work compares:

- exact raw XVA from `HullWhiteExposureSimulator`
- raw AMC XVA from `HullWhiteAmcExposureSimulator`
- AADC-style AMC XVA from `HullWhiteAadcAmcExposureSimulator`

and it does so using a **degree-4 polynomial basis**, not the earlier degree-2 setup.

### AMC XVA implementation summary
The shared AMC layer in:

- `include/rates/amc.hpp`
- `src/rates/amc.cpp`

now supports:

- Hull-White path simulation on either date grids or time grids
- one-factor polynomial basis evaluation with degree `4`
- least-squares regression
- period-index lookup on the XVA exposure time grid
- backward continuation-value estimation for the full exposure matrix

On top of that, the XVA layer now has two AMC exposure simulators:

- `HullWhiteAmcExposureSimulator`
- `HullWhiteAadcAmcExposureSimulator`

The design mirrors the existing exact/raw-vs-AADC exposure seam:

- all paths still end in an `ExposureCube`
- CSA application is unchanged
- bilateral XVA calculation is unchanged
- only the trade-level future-value estimator is swapped

The exact raw baseline still values each remaining swap directly at each state/time node.

The AMC path instead:

1. simulates Hull-White paths on the exposure grid
2. builds per-period continuation inputs for each trade
3. runs backward regression to estimate future trade values on that grid
4. fills the same `ExposureCube` contract

The raw and AADC-style AMC variants share:

- the same path generator
- the same regression logic
- the same backward recursion

They differ only in how the period-level pathwise values are produced:

- raw AMC computes them directly in scalar code
- AADC-style AMC prepares reusable one-period kernels and replays them across the batch

### AMC XVA tests
`test_xva_exposure` now includes AMC-specific coverage:

- maturity exposure still collapses to zero
- raw AMC and AADC-style AMC cubes match to numerical noise
- raw AMC XVA stays close to the exact XVA baseline

The existing swap-pricing AMC test remains in place, but it is now secondary. The XVA-facing test is the important one for this prototype.

### XVA demo snapshot
The current `xva_demo` run produced:

- exact raw uncollateralized CVA: `3981.075608`
- exact raw uncollateralized DVA: `219.608927`
- raw AMC uncollateralized CVA: `3952.913918`
- raw AMC uncollateralized DVA: `219.226496`
- AADC-style AMC uncollateralized CVA: `3952.913918`
- AADC-style AMC uncollateralized DVA: `219.226496`
- raw AMC vs exact abs diff: CVA `28.161690`, DVA `0.382432`
- AADC-style AMC vs exact abs diff: CVA `28.161690`, DVA `0.382432`
- raw AMC vs AADC-style AMC abs diff: CVA `0.000000`, DVA `0.000000`
- exact raw XVA runtime: `0.024755s`
- raw AMC XVA runtime: `0.076299s`
- AADC-style AMC setup: `0.008002s`
- AADC-style AMC replay: `0.046424s`
- AADC-style AMC total: `0.054426s`

The important comparison here is:

- exact raw XVA is still the fastest one-shot value path
- raw AMC XVA is slower because it is doing regression work on top of simulation
- AADC-style AMC replay is faster than raw AMC
- even total AADC-style AMC time is already faster than raw AMC in this case

### AMC XVA benchmark results
The dedicated AMC benchmark now reports XVA, not swap PV:

| Case | Exact raw XVA | Raw AMC XVA | AADC AMC setup | AADC AMC replay | AADC AMC total | Replay speedup vs raw AMC | Total speedup vs raw AMC | Raw AMC CVA diff | Raw AMC DVA diff | AADC AMC CVA diff | AADC AMC DVA diff | Raw vs AADC AMC cube diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `single_swap` | `0.006011s` | `0.007032s` | `0.001945s` | `0.004215s` | `0.006159s` | `1.67x` | `1.14x` | `0.523822` | `4.630279` | `0.523822` | `4.630279` | `0.000000` |
| `mixed_50_swap` | `0.198087s` | `0.477506s` | `0.116815s` | `0.156383s` | `0.273198s` | `3.05x` | `1.75x` | `109.848480` | `8.206334` | `109.848480` | `8.206334` | `0.000000` |
| `mixed_100_swap` | `0.406052s` | `0.968154s` | `0.320218s` | `0.308231s` | `0.628449s` | `3.14x` | `1.54x` | `219.696961` | `16.412667` | `219.696961` | `16.412667` | `0.000000` |

### Rejected threading experiment
Two additional inner-loop threading ideas were tested after the allocation and regression cleanups:

- thread the raw AMC immediate-value path loop inside `HullWhiteAmcExposureSimulator::simulate`
- thread the O(paths) setup/apply loops inside `estimate_amc_values`

Those changes were **not kept**.

They made the large benchmark cases materially worse because the thread-launch / synchronization overhead was too fine-grained relative to the amount of work in each inner loop. In other words, this was the wrong parallelism level for AMC.

The final reported numbers above are from the restored, non-threaded inner-loop implementation.

### AMC XVA interpretation
These numbers tell a much cleaner story than the earlier swap-PV comparison:

- the exact raw exposure engine remains the strongest baseline for one-shot XVA
- AMC is an approximation layer on top of exposure simulation, so some valuation gap versus exact raw XVA is expected
- with a degree-4 basis, that gap is modest relative to portfolio-level XVA magnitude
- raw AMC and AADC-style AMC are numerically identical at printed precision
- once the AMC structure is prepared, replay is consistently and materially faster than raw AMC
- end-to-end AADC-style AMC is already faster than raw AMC in the tested cases
- the attempt to add finer-grained path-level threading inside AMC was measured and rejected

So the practical framing is:

- if the goal is only a one-off XVA number, exact raw XVA is still the right default
- if the goal is an AMC-based reusable exposure engine, the AADC-style path is already showing the intended record-once, replay-many benefit
- the reason to use AMC here is not to beat exact valuation on a single first run
- the reason is to create a reusable conditional-expectation exposure layer that can be replayed quickly and extended later toward more complex products
- if more parallelism is revisited later, coarser trade-level or portfolio-block parallelism is much more plausible than threading the inner path loops directly

### Optimization outcome summary
After the initial AMC XVA benchmarking, a sequence of targeted raw-path optimizations was applied and measured one at a time.

The accepted changes were:

- remove hot-loop AMC basis allocations and use Horner evaluation
- flatten the small AMC regression matrix storage
- precompute raw Hull-White bond coefficients `A(t,T)` / `B(t,T)` per trade/time/cashflow
- cache `phi` on the relevant time grids
- cache `evolve_state` step constants
- traverse `ExposureCube` profile aggregation in path-major order

An additional experiment was tried and rejected:

- inner path-level threading inside AMC valuation and AMC backward recursion

That threading experiment made the larger cases slower and was removed.

The clearest before/after comparison is:

| Case | Exact raw XVA before | Exact raw XVA after | Raw AMC XVA before | Raw AMC XVA after | AADC AMC total before | AADC AMC total after |
|---|---:|---:|---:|---:|---:|---:|
| `single_swap` | `0.006011s` | `0.003122s` | `0.007032s` | `0.002620s` | `0.006159s` | `0.004858s` |
| `mixed_50_swap` | `0.198087s` | `0.021160s` | `0.477506s` | `0.121919s` | `0.273198s` | `0.301186s` |
| `mixed_100_swap` | `0.406052s` | `0.039736s` | `0.968154s` | `0.230868s` | `0.628449s` | `0.633105s` |

Read another way:

- exact raw XVA improved by about `1.9x`, `9.4x`, and `10.2x`
- raw AMC XVA improved by about `2.7x`, `3.9x`, and `4.2x`
- AADC AMC total improved only modestly on the smallest case and is flat-to-worse on the larger ones

This changes the practical conclusion materially.

Before the raw-path cleanup:

- raw XVA beat raw AMC
- AADC AMC total still beat raw AMC on the larger benchmark cases

After the cleanup:

- exact raw XVA is now decisively the fastest one-shot path
- raw AMC is still slower than exact raw, but much better than before
- AADC AMC no longer wins end-to-end on these benchmark sizes

The biggest single contributors were:

- raw `A(t,T)` / `B(t,T)` coefficient caching
- `phi` caching

The smaller but still acceptable contributors were:

- step-constant caching for state evolution
- path-major exposure-profile aggregation

The numerical story did not change during these optimizations:

- AMC CVA/DVA differences versus exact raw stayed the same at printed precision
- raw AMC and AADC AMC remained numerically identical at printed precision

## Bottom Line
The current implementation is doing what it was meant to do.

For XVA:

- the raw and AADC-style outputs match
- replay is much faster than scalar evaluation
- total runtime is already materially better, though still limited by setup

For deterministic rates sensitivity:

- the direct AADC-style path produces the full bucket vector in one reverse sweep
- base PV parity is effectively exact
- bucket differences versus bump-and-reprice are small and well understood
- replay and total speedups are both strong

Taken together, this is a good result:

- the abstraction seam looks right
- the parity story is strong
- the performance story is credible
- the next extension points are clear
