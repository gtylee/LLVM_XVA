#pragma once

#include "tape.hpp"

#include <stdexcept>
#include <string>
#include <utility>

namespace aad {

struct InputRef {
  Tape* tape = nullptr;
  int index = -1;
  std::string name;
};

struct OutputRef {
  Tape* tape = nullptr;
  int index = -1;
  std::string name;
};

struct Var {
  Tape* tape = nullptr;
  int index = -1;

  double value() const { return tape->value(index); }
  double grad() const { return tape->adjoint(index); }
  InputRef mark_as_input(std::string name = {}) const {
    return InputRef{tape, index, std::move(name)};
  }
  OutputRef mark_as_output(std::string name = {}) const {
    return OutputRef{tape, index, std::move(name)};
  }
};

inline void ensure_same_tape(const Var& lhs, const Var& rhs) {
  if (lhs.tape == nullptr || rhs.tape == nullptr) {
    throw std::runtime_error("aad::Var operation requires initialized operands");
  }
  if (lhs.tape != rhs.tape) {
    throw std::runtime_error("aad::Var operation requires operands from the same tape");
  }
}

inline Var make_input(Tape& tape, double value) {
  return Var{&tape, tape.create_input(value)};
}

inline Var constant(Tape& tape, double value) {
  return Var{&tape, tape.create_constant(value)};
}

inline Var operator+(const Var& lhs, const Var& rhs) {
  ensure_same_tape(lhs, rhs);
  return Var{lhs.tape, lhs.tape->record_add(lhs.index, rhs.index)};
}

inline Var operator-(const Var& lhs, const Var& rhs) {
  ensure_same_tape(lhs, rhs);
  return Var{lhs.tape, lhs.tape->record_sub(lhs.index, rhs.index)};
}

inline Var operator*(const Var& lhs, const Var& rhs) {
  ensure_same_tape(lhs, rhs);
  return Var{lhs.tape, lhs.tape->record_mul(lhs.index, rhs.index)};
}

inline Var operator/(const Var& lhs, const Var& rhs) {
  ensure_same_tape(lhs, rhs);
  return Var{lhs.tape, lhs.tape->record_div(lhs.index, rhs.index)};
}

inline Var operator+(const Var& lhs, double rhs) {
  return lhs + constant(*lhs.tape, rhs);
}

inline Var operator+(double lhs, const Var& rhs) {
  return constant(*rhs.tape, lhs) + rhs;
}

inline Var operator-(const Var& lhs, double rhs) {
  return lhs - constant(*lhs.tape, rhs);
}

inline Var operator-(double lhs, const Var& rhs) {
  return constant(*rhs.tape, lhs) - rhs;
}

inline Var operator*(const Var& lhs, double rhs) {
  return lhs * constant(*lhs.tape, rhs);
}

inline Var operator*(double lhs, const Var& rhs) {
  return constant(*rhs.tape, lhs) * rhs;
}

inline Var operator/(const Var& lhs, double rhs) {
  return lhs / constant(*lhs.tape, rhs);
}

inline Var operator/(double lhs, const Var& rhs) {
  return constant(*rhs.tape, lhs) / rhs;
}

inline Var operator-(const Var& arg) {
  return constant(*arg.tape, 0.0) - arg;
}

inline Var log(const Var& arg) {
  return Var{arg.tape, arg.tape->record_log(arg.index)};
}

inline Var exp(const Var& arg) {
  return Var{arg.tape, arg.tape->record_exp(arg.index)};
}

inline Var sin(const Var& arg) {
  return Var{arg.tape, arg.tape->record_sin(arg.index)};
}

inline Var sqrt(const Var& arg) {
  return Var{arg.tape, arg.tape->record_sqrt(arg.index)};
}

inline Var erf(const Var& arg) {
  return Var{arg.tape, arg.tape->record_erf(arg.index)};
}

}  // namespace aad
