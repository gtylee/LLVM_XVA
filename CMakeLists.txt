cmake_minimum_required(VERSION 3.20)

project(LLVM_XVA LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(BS_LLVM_AAD_ENABLE_WARNINGS "Enable strict compiler warnings" ON)
option(BS_USE_REAL_LLVM "Enable in-process LLVM ORC JIT when LLVM libraries are available" ON)

if(BS_LLVM_AAD_ENABLE_WARNINGS)
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|AppleClang|GNU")
    add_compile_options(-Wall -Wextra -Wpedantic -Wconversion -Wshadow)
  endif()
endif()

add_library(bs_core
  src/bs_formula.cpp
  src/tape.cpp
  src/tape_bs.cpp
  src/simd_kernel.cpp
  src/stochastic_runtime.cpp
  src/monte_carlo.cpp
  src/batch_tape.cpp
  src/llvm_codegen.cpp
)

target_include_directories(bs_core
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

add_library(rates_core
  src/rates/amc.cpp
  src/rates/curve_bootstrap.cpp
  src/rates/date.cpp
  src/rates/day_count.cpp
  src/rates/portfolio_examples.cpp
  src/rates/risk.cpp
  src/rates/schedule.cpp
  src/rates/yield_term_structure.cpp
  src/rates/vanilla_swap.cpp
  src/rates/swaption.cpp
  src/rates/hull_white.cpp
  src/rates/pricing_engines.cpp
  src/rates/xva_credit.cpp
  src/rates/xva_netting.cpp
  src/rates/xva_exposure.cpp
  src/rates/xva_calculator.cpp
)

target_include_directories(rates_core
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(rates_core
  PUBLIC
    bs_core
)

if(APPLE)
  target_link_libraries(bs_core PRIVATE "-framework Accelerate")
endif()

if(BS_USE_REAL_LLVM)
  find_package(LLVM CONFIG QUIET)
  if(LLVM_FOUND)
    message(STATUS "LLVM found: enabling real ORC backend")
    target_compile_definitions(bs_core PRIVATE BS_LLVM_AAD_HAS_REAL_LLVM=1)
    target_include_directories(bs_core PRIVATE ${LLVM_INCLUDE_DIRS})
    if(TARGET LLVM)
      target_link_libraries(bs_core PRIVATE LLVM)
    else()
      include_directories(${LLVM_INCLUDE_DIRS})
      add_definitions(${LLVM_DEFINITIONS})
      if(COMMAND llvm_map_components_to_libnames)
        llvm_map_components_to_libnames(BS_LLVM_AAD_LLVM_LIBS
          Core
          ExecutionEngine
          OrcJIT
          Passes
          Analysis
          Support
          native
          nativecodegen
        )
        target_link_libraries(bs_core PRIVATE ${BS_LLVM_AAD_LLVM_LIBS})
      endif()
    endif()
  else()
    message(STATUS "LLVM not found: using clang-fallback JIT backend")
  endif()
endif()

add_executable(bs_main
  src/main.cpp
)
target_link_libraries(bs_main PRIVATE bs_core)

add_executable(rates_demo
  src/rates_demo.cpp
)
target_link_libraries(rates_demo PRIVATE rates_core)

add_executable(xva_demo
  src/xva_demo.cpp
)
target_link_libraries(xva_demo PRIVATE rates_core)

enable_testing()

add_executable(test_bs_formula
  tests/test_bs_formula.cpp
)
target_link_libraries(test_bs_formula PRIVATE bs_core)

add_test(NAME test_bs_formula COMMAND test_bs_formula)

add_executable(test_tape_basic
  tests/test_tape_basic.cpp
)
target_link_libraries(test_tape_basic PRIVATE bs_core)

add_test(NAME test_tape_basic COMMAND test_tape_basic)

add_executable(test_tape_bs
  tests/test_tape_bs.cpp
)
target_link_libraries(test_tape_bs PRIVATE bs_core)

add_test(NAME test_tape_bs COMMAND test_tape_bs)

add_executable(test_benchmark
  tests/test_benchmark.cpp
)
target_link_libraries(test_benchmark PRIVATE bs_core)

add_test(NAME test_benchmark COMMAND test_benchmark)

add_executable(test_monte_carlo
  tests/test_monte_carlo.cpp
)
target_link_libraries(test_monte_carlo PRIVATE bs_core)

add_test(NAME test_monte_carlo COMMAND test_monte_carlo)

add_executable(test_tape_batch
  tests/test_tape_batch.cpp
)
target_link_libraries(test_tape_batch PRIVATE bs_core)

add_test(NAME test_tape_batch COMMAND test_tape_batch)

add_executable(test_llvm_codegen
  tests/test_llvm_codegen.cpp
)
target_link_libraries(test_llvm_codegen PRIVATE bs_core)

add_test(NAME test_llvm_codegen COMMAND test_llvm_codegen)

add_executable(test_rates_curve
  tests/test_rates_curve.cpp
)
target_link_libraries(test_rates_curve PRIVATE rates_core)

add_test(NAME test_rates_curve COMMAND test_rates_curve)

add_executable(test_rates_schedule
  tests/test_rates_schedule.cpp
)
target_link_libraries(test_rates_schedule PRIVATE rates_core)

add_test(NAME test_rates_schedule COMMAND test_rates_schedule)

add_executable(test_swap_pricing
  tests/test_swap_pricing.cpp
)
target_link_libraries(test_swap_pricing PRIVATE rates_core)

add_test(NAME test_swap_pricing COMMAND test_swap_pricing)

add_executable(test_swaption_pricing
  tests/test_swaption_pricing.cpp
)
target_link_libraries(test_swaption_pricing PRIVATE rates_core)

add_test(NAME test_swaption_pricing COMMAND test_swaption_pricing)

add_executable(test_xva_credit
  tests/test_xva_credit.cpp
)
target_link_libraries(test_xva_credit PRIVATE rates_core)

add_test(NAME test_xva_credit COMMAND test_xva_credit)

add_executable(test_xva_exposure
  tests/test_xva_exposure.cpp
)
target_link_libraries(test_xva_exposure PRIVATE rates_core)

add_test(NAME test_xva_exposure COMMAND test_xva_exposure)

add_executable(test_xva_bilateral
  tests/test_xva_bilateral.cpp
)
target_link_libraries(test_xva_bilateral PRIVATE rates_core)

add_test(NAME test_xva_bilateral COMMAND test_xva_bilateral)

add_executable(test_xva_benchmark
  tests/test_xva_benchmark.cpp
)
target_link_libraries(test_xva_benchmark PRIVATE rates_core)

add_executable(test_amc_benchmark
  tests/test_amc_benchmark.cpp
)
target_link_libraries(test_amc_benchmark PRIVATE rates_core)

add_custom_target(stage7_dump_ir
  COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_SOURCE_DIR}/out/vectorization
  COMMAND ${CMAKE_CXX_COMPILER} -O3 -std=c++20 -I${CMAKE_CURRENT_SOURCE_DIR}/include -S -emit-llvm
          ${CMAKE_CURRENT_SOURCE_DIR}/src/simd_kernel.cpp
          -o ${CMAKE_CURRENT_SOURCE_DIR}/out/vectorization/simd_kernel.ll
  COMMAND ${CMAKE_CXX_COMPILER} -O3 -std=c++20 -I${CMAKE_CURRENT_SOURCE_DIR}/include -S -emit-llvm
          ${CMAKE_CURRENT_SOURCE_DIR}/src/batch_tape.cpp
          -o ${CMAKE_CURRENT_SOURCE_DIR}/out/vectorization/batch_tape.ll
  COMMENT "Dump Stage 7 LLVM IR artifacts"
)

add_custom_target(stage7_dump_asm
  COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_SOURCE_DIR}/out/vectorization
  COMMAND ${CMAKE_CXX_COMPILER} -O3 -std=c++20 -I${CMAKE_CURRENT_SOURCE_DIR}/include -S
          ${CMAKE_CURRENT_SOURCE_DIR}/src/simd_kernel.cpp
          -o ${CMAKE_CURRENT_SOURCE_DIR}/out/vectorization/simd_kernel.s
  COMMAND ${CMAKE_CXX_COMPILER} -O3 -std=c++20 -I${CMAKE_CURRENT_SOURCE_DIR}/include -S
          ${CMAKE_CURRENT_SOURCE_DIR}/src/batch_tape.cpp
          -o ${CMAKE_CURRENT_SOURCE_DIR}/out/vectorization/batch_tape.s
  COMMENT "Dump Stage 7 assembly artifacts"
)
