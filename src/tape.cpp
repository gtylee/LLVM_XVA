#include "tape.hpp"

#include <algorithm>
#include <cmath>

namespace aad {

// This file implements a tiny reverse-mode autodiff tape.
//
// Mental model:
// - Each expression operation creates one immutable recorded Node and appends it
//   to nodes_.
// - Runtime primal/adjoint state lives in values_ / adjoints_.
// - reverse() walks nodes backward and applies the chain rule locally.
//
// The implementation is intentionally explicit and compact so that learning the
// reverse sweep mechanics is straightforward.

void Tape::reset() {
  // Drop the graph completely (topology + cached execution state).
  nodes_.clear();
  values_.clear();
  adjoints_.clear();
}

int Tape::push_node(Op op, int lhs, int rhs, double value) {
  nodes_.push_back(Node{op, lhs, rhs, value});
  values_.push_back(value);
  adjoints_.push_back(0.0);
  return static_cast<int>(nodes_.size()) - 1;
}

int Tape::create_input(double value) {
  // Input nodes are leaves in the graph.
  return push_node(Op::Input, -1, -1, value);
}

int Tape::create_constant(double value) {
  // Constant nodes are also leaves (no operands).
  return push_node(Op::Constant, -1, -1, value);
}

int Tape::record_add(int lhs, int rhs) {
  // Record topology + compute/store primal value immediately.
  return push_node(Op::Add, lhs, rhs, values_[static_cast<std::size_t>(lhs)] +
                                         values_[static_cast<std::size_t>(rhs)]);
}

int Tape::record_sub(int lhs, int rhs) {
  return push_node(Op::Sub, lhs, rhs, values_[static_cast<std::size_t>(lhs)] -
                                         values_[static_cast<std::size_t>(rhs)]);
}

int Tape::record_mul(int lhs, int rhs) {
  return push_node(Op::Mul, lhs, rhs, values_[static_cast<std::size_t>(lhs)] *
                                         values_[static_cast<std::size_t>(rhs)]);
}

int Tape::record_div(int lhs, int rhs) {
  return push_node(Op::Div, lhs, rhs, values_[static_cast<std::size_t>(lhs)] /
                                         values_[static_cast<std::size_t>(rhs)]);
}

int Tape::record_log(int arg) {
  return push_node(Op::Log, arg, -1, std::log(values_[static_cast<std::size_t>(arg)]));
}

int Tape::record_exp(int arg) {
  return push_node(Op::Exp, arg, -1, std::exp(values_[static_cast<std::size_t>(arg)]));
}

int Tape::record_sin(int arg) {
  return push_node(Op::Sin, arg, -1, std::sin(values_[static_cast<std::size_t>(arg)]));
}

int Tape::record_sqrt(int arg) {
  return push_node(Op::Sqrt, arg, -1, std::sqrt(values_[static_cast<std::size_t>(arg)]));
}

int Tape::record_erf(int arg) {
  return push_node(Op::Erf, arg, -1, std::erf(values_[static_cast<std::size_t>(arg)]));
}

void Tape::reverse(int output_index, double seed) {
  // Reverse pass step 1: clear all adjoints from previous runs.
  std::fill(adjoints_.begin(), adjoints_.end(), 0.0);

  // Reverse pass step 2: seed dOutput/dOutput = seed (usually 1).
  adjoints_[static_cast<std::size_t>(output_index)] = seed;

  // Reverse pass step 3: walk graph from last node -> first node.
  // Each case applies local derivatives and accumulates into parent adjoints.
  for (int i = static_cast<int>(nodes_.size()) - 1; i >= 0; --i) {
    const Node& node = nodes_[static_cast<std::size_t>(i)];
    const double adj = adjoints_[static_cast<std::size_t>(i)];

    // If this node has no sensitivity from output, skip work.
    if (adj == 0.0) {
      continue;
    }

    switch (node.op) {
      case Op::Input:
      case Op::Constant:
        // Leaves do not propagate to any earlier node.
        break;
      case Op::Add:
        // z = x + y  =>  dz/dx = 1, dz/dy = 1
        adjoints_[static_cast<std::size_t>(node.lhs)] += adj;
        adjoints_[static_cast<std::size_t>(node.rhs)] += adj;
        break;
      case Op::Sub:
        // z = x - y  =>  dz/dx = 1, dz/dy = -1
        adjoints_[static_cast<std::size_t>(node.lhs)] += adj;
        adjoints_[static_cast<std::size_t>(node.rhs)] -= adj;
        break;
      case Op::Mul: {
        // z = x * y  =>  dz/dx = y, dz/dy = x
        const double lhs = values_[static_cast<std::size_t>(node.lhs)];
        const double rhs = values_[static_cast<std::size_t>(node.rhs)];
        adjoints_[static_cast<std::size_t>(node.lhs)] += adj * rhs;
        adjoints_[static_cast<std::size_t>(node.rhs)] += adj * lhs;
        break;
      }
      case Op::Div: {
        // z = x / y  =>  dz/dx = 1/y, dz/dy = -x/y^2
        const double lhs = values_[static_cast<std::size_t>(node.lhs)];
        const double rhs = values_[static_cast<std::size_t>(node.rhs)];
        adjoints_[static_cast<std::size_t>(node.lhs)] += adj / rhs;
        adjoints_[static_cast<std::size_t>(node.rhs)] -= adj * lhs / (rhs * rhs);
        break;
      }
      case Op::Log: {
        // z = log(x)  =>  dz/dx = 1/x
        const double arg = values_[static_cast<std::size_t>(node.lhs)];
        adjoints_[static_cast<std::size_t>(node.lhs)] += adj / arg;
        break;
      }
      case Op::Exp: {
        // z = exp(x)  =>  dz/dx = exp(x) = z
        adjoints_[static_cast<std::size_t>(node.lhs)] += adj * values_[static_cast<std::size_t>(i)];
        break;
      }
      case Op::Sin: {
        // z = sin(x) => dz/dx = cos(x)
        const double arg = values_[static_cast<std::size_t>(node.lhs)];
        adjoints_[static_cast<std::size_t>(node.lhs)] += adj * std::cos(arg);
        break;
      }
      case Op::Sqrt: {
        // z = sqrt(x) => dz/dx = 1/(2*sqrt(x)) = 0.5/z
        const double root = values_[static_cast<std::size_t>(i)];
        adjoints_[static_cast<std::size_t>(node.lhs)] += adj * 0.5 / root;
        break;
      }
      case Op::Erf: {
        // z = erf(x)  =>  dz/dx = 2/sqrt(pi) * exp(-x^2)
        const double arg = values_[static_cast<std::size_t>(node.lhs)];
        adjoints_[static_cast<std::size_t>(node.lhs)] +=
            adj * 1.1283791670955126 * std::exp(-(arg * arg));
        break;
      }
    }
  }
}

double Tape::value(int index) const {
  // Read stored primal value at node index.
  return values_[static_cast<std::size_t>(index)];
}

double Tape::adjoint(int index) const {
  // Read accumulated reverse sensitivity at node index.
  return adjoints_[static_cast<std::size_t>(index)];
}

std::size_t Tape::size() const {
  // Number of recorded nodes in current graph.
  return nodes_.size();
}

const std::vector<Node>& Tape::nodes() const {
  // Expose immutable graph topology/recorded literals for execution backends.
  return nodes_;
}

}  // namespace aad
