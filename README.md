# LLVM_XVA

Experimental C++/LLVM project for AAD, rates/XVA analytics, and staged optimization.

## Current Status

Implemented:
- **Stage 1**: plain scalar Black-Scholes pricing + tests
- **Stage 2**: minimal reverse-mode tape + active variable type + analytic-gradient tests
- **Stage 3**: taped Black-Scholes call/put + Greek validation tests
- **Stage 4**: large-batch SoA pricing kernel + benchmark and scalar cross-checks
- **Stage 5**: array-level batch tape (record-once graph, batched forward/reverse sweeps)
- **Stage 6**: dual-backend LLVM integration: preferred in-process ORC JIT when LLVM libs are available, plus retained `clang + dlopen` fallback for portability
- **Stage 7**: SIMD tape execution path (NEON arithmetic nodes) + vectorization inspection tooling
- **Stage 8**: benchmark report consolidation with measured throughput and bottlenecks
- **Extra**: Monte Carlo Black-Scholes (single + batch) with correctness and benchmark checks

### Stage 3 note on normal CDF on tape

The taped implementation models normal CDF with:

\[
\Phi(x) = \frac{1}{2}\left(1 + \mathrm{erf}\left(\frac{x}{\sqrt{2}}\right)\right)
\]

To preserve smooth gradients, the tape includes an explicit `erf` operation node with reverse derivative:

\[
\frac{d}{dx}\mathrm{erf}(x) = \frac{2}{\sqrt{\pi}}e^{-x^2}
\]

## Project Notes

The full target tree includes `llvm_codegen.*` files and extra tests for later stages. They are intentionally not created yet to keep stage progression strict and testable.

### Stage 5 tape design

Implemented **Option B (array-level tape)** in `batch_tape.*`:
- record Black-Scholes call graph topology once
- keep operation metadata fixed
- store values and adjoints as SoA arrays sized `node_count * batch_size`
- run one batched forward replay and one batched reverse sweep

Tradeoff:
- better memory locality and fewer dynamic allocations than "one tape per option"
- still scalar math per lane; this stage prioritizes correctness and clear mechanics over peak speed

### Stage 6 LLVM path used

Stage 6 now has two backends behind the same public API:
- `orc`: preferred path when LLVM C++ libraries are found at build time
- `clang-fallback`: portability path when LLVM dev libraries are unavailable

The `orc` backend is a true in-process JIT:
- build IR with the LLVM C++ API
- optimize it with the new pass manager
- resolve symbols with ORC `LLJIT`
- write inspectable `.ll` artifacts to disk without invoking `clang` at runtime

The fallback backend preserves the earlier behavior:
- generate a C++ kernel source at runtime
- emit LLVM IR with `clang++ -S -emit-llvm`
- build a runtime dynamic library with `clang++ -dynamiclib`
- load symbols with `dlopen`/`dlsym`

On this machine, LLVM is now installed via Homebrew and the ORC path is active when the project is configured against `LLVM_DIR=/usr/local/opt/llvm/lib/cmake/llvm` with `BS_USE_REAL_LLVM=ON`. The fallback path still remains available for portability or environments without usable LLVM dev libraries.

Stage 6 now includes:
- `bs_call_batch_kernel` (closed-form call batch)
- `bs_mc_call_batch_kernel` (Monte Carlo call batch)
- backend reporting in tests (`orc` vs `clang-fallback`)

### Stage 7 SIMD + inspection

`batch_tape.*` now has a SIMD-aware execution mode:
- `BatchTapeSimdMode::Auto` (default)
- `BatchTapeSimdMode::ForceOff`
- `BatchTapeSimdMode::ForceOn` (falls back to scalar if SIMD is unavailable)

On Apple Silicon builds, NEON intrinsics are used for arithmetic tape nodes (`add`, `sub`, `mul`, `div`) in both forward replay and reverse sweep. Transcendental nodes (`log`, `exp`, `sqrt`, `erf`) remain scalar.

Inspection tooling:
- script: `scripts/inspect_vectorization.sh`
- output folder: `out/vectorization/`
- generated artifacts:
  - `simd_kernel.ll`, `simd_kernel.s`
  - `batch_tape.ll`, `batch_tape.s`
  - optimization records (`*.opt.yaml`)
  - marker summary (`summary.txt`)

Example:

```bash
./scripts/inspect_vectorization.sh
```

With CMake:

```bash
cmake --build build --target stage7_dump_ir
cmake --build build --target stage7_dump_asm
```

## Stage 8 Benchmark Report

### Machine + toolchain

- CPU: Apple M2 Ultra (`arm64`)
- Memory: 128 GB
- OS kernel: Darwin 25.2.0
- Compiler: Apple clang 16.0.0 (`clang-1600.0.26.6`)
- LLVM API note: the codebase now prefers a real ORC JIT when LLVM libs are present. On this machine, a `Release` CMake build against Homebrew LLVM (`/usr/local/opt/llvm`) now runs the ORC backend successfully; the `clang++ -S -emit-llvm` -> `clang++ -dynamiclib` -> `dlopen`/`dlsym` route remains as the fallback path.

### Compiler flags

- Core: `-O3 -std=c++20 -Wall -Wextra -Wpedantic`
- Apple linkage: `-framework Accelerate`
- Vectorization-inspection builds also use `-Rpass=loop-vectorize -Rpass-missed=loop-vectorize`

### Benchmark design: why the old numbers were not comparable

Earlier benchmark runs used different `n` for every method (scalar=1M, batch=100K/1M/10M, tape=200K, MC=20K/3K, greeks=100K), different paths counts for fast vs heavy MC, and no common cost unit. Ratios between methods were confounded by problem size, not just algorithmic cost.

The benchmark in `tests/test_benchmark.cpp` was redesigned with these principles:

- One canonical `n = 200,000` for all price-only and price+Greeks methods.
- One canonical `(n=10,000, paths=1,024)` for both MC variants.
- Group A and Group B share the same input arrays — overhead ratios across groups are exact.
- Group C fast and heavy use the same inputs and same seed — MC variance is not a confound.
- All methods report `ns/option` as the primary cost unit.
- Greeks methods report `calls_equiv` — how many `bs_call_batch` calls their total cost equals — measured empirically for AAD, exact for bump methods.
- 5 timing runs per method, median reported.

### Fair benchmark results (measured)

```
================================================================
  FAIR BENCHMARK SUMMARY
  Canonical n = 200000  |  MC n = 10000  paths = 1024  |  runs = 5
================================================================

Group A: Price only  (n=200000)
  What each option produces: 1 price
  Reference for overhead: batch_closed_form = 1.00x

  method                ns/opt      opts/sec      overhead    ok
  ----------------------------------------------------------------
  scalar_loop           52.4        19.1M         1.60x       PASS
  batch_closed_form     32.8        30.5M         1.00x       PASS

Group B: Price + 3 Greeks  (n=200000)
  What each option produces: price + delta + vega + rho
  Reference: batch_closed_form = 1.00x (from Group A)
  calls_equiv: measured cost in units of one bs_call_batch call
    AAD: empirical ratio (tape_seconds / batch_seconds)
    Bump one-sided: exactly 4 batch calls
    Bump central:   exactly 7 batch calls

  method                ns/opt      opts/sec      overhead_vs_A calls_equiv   ok
  --------------------------------------------------------------------------------
  aad_tape_replay       57.7        17.3M         1.76x         1.76x         PASS
  bump_one_sided        130.9       7.6M          3.99x         4.00x         PASS
  bump_central          229.1       4.4M          6.98x         7.00x         PASS

  AAD speedup vs bump_one_sided : 2.27x
  AAD speedup vs bump_central   : 3.97x

Group C: Monte Carlo price only  (n=10000  paths=1024  same seed)
  What each option produces: 1 MC price
  mc_fast: Xoshiro256** + batched vvexp
  mc_heavy: virtual dispatch + std::function + per-path alloc

  method                ns/opt      opts/sec      paths/sec       mean_abs_err  ok
  --------------------------------------------------------------------------------
  mc_fast               6793.3      147204        150.7M          1.1892        PASS
  mc_heavy              34150.7     29282         30.0M           2.4560        PASS

  mc_fast speedup vs mc_heavy : 5.03x
================================================================
```

### How to read the results

**Group A** is the pricing baseline. `scalar_loop` runs one option at a time through the scalar formula; `batch_closed_form` uses SoA layout plus Accelerate-vectorized `log/exp/sqrt`. The batch path is `1.60x` faster than scalar because of better memory access patterns and vectorized transcendentals. Both report one price per option.

**Group B** compares three ways to compute price plus three Greeks for the same batch. The `overhead_vs_A` column answers: "how many times more expensive than pricing alone is this method?" The `calls_equiv` column answers: "conceptually, how many pricing calls does this cost?"

- `aad_tape_replay` costs `1.76x` a single batch pricing call. It records the BS computational graph once, then replays forward + reverse on each batch. The entire overhead is the reverse sweep for three Greeks; there is no repeated pricing.
- `bump_one_sided` costs exactly `4.0x` a batch call — one base price and three bumped re-pricings. Measured overhead matches expected.
- `bump_central` costs `7.0x` — one base and six bumped calls (two per Greek for central difference). Measured overhead confirms this exactly.

AAD is `2.27x` faster than one-sided bump and `3.97x` faster than central bump for getting the same three Greeks. This is the core AAD value proposition: the cost of getting all Greeks does not scale with the number of Greeks.

**Group C** isolates the cost of abstraction in numeric kernels. `mc_fast` and `mc_heavy` receive identical inputs and run identical path counts with the same random seed, so the only difference is implementation style. The `5.03x` gap is entirely due to virtual dispatch, `std::function` indirection, and per-path heap allocations in the heavy variant — none of which are mathematically necessary.

The `mc_fast` path reports a `mean_abs_error` of `1.19` against closed-form BS with 1,024 paths. This is expected statistical MC error, not a correctness problem.

### LLVM JIT snapshot

- Preferred backend when available: `orc`
- Measured backend on this machine: `orc` in a `Release` CMake build
- JIT closed-form (`n=2e5`): `1.17e+07` options/sec
- C++ closed-form (`n=2e5`): `1.88e+07` options/sec
- JIT MC (`n=2e4`, `paths=1024`): `9.12e+07` paths/sec
- C++ MC (`n=2e4`, `paths=1024`): `9.15e+07` paths/sec
- C++ MC abstraction-heavy (`n=2e4`, `paths=1024`): `2.48e+07` paths/sec
- JIT MC speedup vs abstraction-heavy: `3.68x`

With a proper `Release` build, the ORC backend is now genuinely live on this machine. The closed-form ORC kernel is still slower than the native batch path because it lowers scalar-per-lane IR from the recorded BS program and relies on runtime libm calls (`log`, `exp`, `sqrt`, `erf`) rather than a more specialized vector math path. For MC, ORC is essentially at parity with the fast native implementation and still meaningfully ahead of the abstraction-heavy version.

Important limitation for this first ORC pass:
- the closed-form ORC kernel now lowers the recorded BS tape program into scalar-per-lane LLVM IR inside the batch loop
- the MC ORC kernel currently JIT-compiles a thin in-process wrapper that forwards to the host batch MC routine so RNG behavior stays exactly aligned with the validated native implementation
- the fallback path still emits source, `.ll`, `.dylib`, and logs; the ORC path emits `.ll` plus a small backend log

So the main immediate win is still architectural rather than throughput: no runtime shell-out to `clang` when LLVM libraries are available, lower startup overhead potential, and a clean place to evolve toward deeper specialization later. The closed-form path has now taken the first small step toward that future by using the recorded BS program as the source for LLVM lowering rather than bouncing through a host scalar helper.

### Root-cause analysis: transcendental wall

The dominant remaining cost is transcendental math, not basic arithmetic.

Observed bottleneck structure before the transcendental optimization pass:
- `bs_call_batch`: two scalar `erf` calls per option (one for `N(d1)`, one for `N(d2)`)
- batch tape forward: `Op::Erf` node evaluated scalar per lane
- batch tape reverse: `d/dx erf(x) = (2/sqrt(pi)) * exp(-x^2)` — a scalar `exp` per lane
- MC inner loop: `exp(drift + vol*z)` and `exp(drift - vol*z)` called scalar per path

Optimizations applied in response:
1. Vector normal-CDF path: `simd_kernel.cpp` probes `vvnormcdf` at runtime via `dlsym`, falls back to `erf`-based CDF. Avoids the manual intermediate staging of `erf(x/sqrt(2))` and lets the runtime decide on the best implementation.
2. Tape `Erf` reverse: reverse pass now batches the `exp(-x^2)` arguments and calls `vector_exp` once per node instead of one scalar `exp` per lane.
3. MC exp batching: per-option loop now writes all `drift +/- vol*z` values into a temp buffer and calls `vector_exp` once, then reads back into the payoff accumulation loop.

Most visible measured effect: MC fast path went from `~8.3e+07` paths/sec to `~1.51e+08` paths/sec, approximately `1.82x` gain.

### Vectorization evidence

- `out/vectorization/` contains IR and assembly for `simd_kernel.cpp` and `batch_tape.cpp`.
- `<2 x double>` packed operations and `fadd.2d / fmul.2d / fdiv.2d` NEON instructions are visible in the assembly for arithmetic tape nodes.
- SIMD is active, but double-precision NEON is 2-wide. On Apple Silicon the theoretical arithmetic-only speedup cap from vectorization is `2x`; gains measured here are modest because transcendental calls dominate.

## Detailed Experience and Reflections

### What this project demonstrated clearly

- A strict stage-by-stage workflow prevented correctness regressions while adding major complexity.
- A minimal reverse-mode tape is enough to recover production-relevant Greeks with strong agreement to analytic checks.
- LLVM-backed runtime kernel generation is practical without linking the LLVM C++ API directly.
- SIMD plus tape architecture helps, but the real performance battleground is transcendental math and data movement.

### Stage-by-stage implementation story

- **Stage 1 (plain BS):** scalar pricing baseline with edge-case handling (`T<=0`, `sigma<=0`, invalid input semantics).
- **Stage 2 (minimal tape):** explicit node/value/adjoint system with operator overloading and reverse sweep tests.
- **Stage 3 (taped BS):** taped call/put with explicit `Erf` node to keep CDF smooth under AD.
- **Stage 4 (batch + benchmark + MC):** SoA array kernels and reproducible benchmark harness.
- **Stage 5 (array-level tape):** record-once topology with batched values/adjoints arrays and replay mechanics.
- **Stage 6 (LLVM runtime kernels):** generated source -> emitted IR -> dynamic library -> runtime symbol call.
- **Stage 7 (SIMD + inspection):** NEON arithmetic node paths and repeatable vectorization artifact dump.
- **Stage 8 (reporting + bottleneck-driven tuning):** benchmark consolidation and targeted transcendental optimizations.

### One-step vs two-step tape: practical guidance

Definitions:
- one-step: construct engine and run in one lifecycle
- two-step recreate+run: pre-record program, then create engine and run each time
- two-step replay-only: pre-record program, create engine once, replay many times

What latest data says:
- two-step recreate+run is basically parity with one-step (`~1.00x`)
- two-step replay-only is meaningfully better (`~1.15x`)

Conclusion:
- two-step is valuable when your deployment pattern is "record once, replay many batches."
- if you recreate engines per request, expected gain is small.

### Abstraction-heavy MC experiment: why it stays useful

The deliberately slow variant uses:
- runtime polymorphism (`virtual`)
- `std::function` indirection
- per-path heap allocations
- temporary containers in the hot region

This remains a useful stress baseline:
- quantifies abstraction overhead in numeric kernels
- shows where JIT can recover performance (`~5x` speedup vs heavy path in latest run)
- provides a concrete teaching benchmark for "what hurts optimizer throughput"

### Bottlenecks and limits (current)

- Transcendental function cost remains first-order in both BS and MC.
- Tape replay still carries memory bandwidth/adjoint-update overhead.
- JIT compile/load overhead exists and static `-O3` baselines are already strong.
- Apple NEON with double-precision width (`2` lanes) constrains upper bound for arithmetic-only speedups.

### Practical next optimizations

- Add optional approximate CDF/erf/exp modes with error budgets for throughput-focused runs.
- Introduce fixed-`paths_per_option` MC specializations (unrolling + branch simplification).
- Consider vector-friendly counter-based RNG variants and evaluate quality/performance tradeoffs.
- Split benchmark reporting into "strict accuracy mode" and "max throughput mode" to make tradeoffs explicit.

## Build

```bash
cmake -S . -B build
cmake --build build
```

## Run

Demo executable:

```bash
./build/bs_main
```

Rates demo executable:

```bash
./build/rates_demo
```

XVA demo executable:

```bash
./build/xva_demo
```

Run tests:

```bash
ctest --test-dir build --output-on-failure
```

Benchmark target:

```bash
./build/test_benchmark
```

Monte Carlo test target:

```bash
./build/test_monte_carlo
```

Run everything with aggregated logs:

```bash
./run_all.sh
```

Log outputs:
- concise summary: `out/all_results.log`
- full verbose dump: `out/all_results_full.log`
- dedicated rates demo log: `out/rates_demo.log`
- dedicated rates test logs:
  - `out/test_rates_curve.log`
  - `out/test_rates_schedule.log`
  - `out/test_swap_pricing.log`
  - `out/test_swaption_pricing.log`
- dedicated XVA demo log: `out/xva_demo.log`
- dedicated XVA test logs:
  - `out/test_xva_credit.log`
  - `out/test_xva_exposure.log`
  - `out/test_xva_bilateral.log`

### Fallback without CMake

If `cmake` is unavailable on the machine, you can still compile directly with `clang++` for quick validation:

```bash
clang++ -O3 -std=c++20 -Iinclude src/bs_formula.cpp src/tape.cpp src/tape_bs.cpp src/batch_tape.cpp src/simd_kernel.cpp src/monte_carlo.cpp tests/test_benchmark.cpp -o test_benchmark
./test_benchmark
```
