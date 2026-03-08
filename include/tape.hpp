#pragma once

#include <cstddef>
#include <vector>

namespace aad {

enum class Op {
  Input,
  Constant,
  Add,
  Sub,
  Mul,
  Div,
  Log,
  Exp,
  Sin,
  Sqrt,
  Erf,
};

struct Node {
  Op op = Op::Constant;
  int lhs = -1;
  int rhs = -1;
  double value = 0.0;
};

class Tape {
 public:
  void reset();

  int create_input(double value);
  int create_constant(double value);

  int record_add(int lhs, int rhs);
  int record_sub(int lhs, int rhs);
  int record_mul(int lhs, int rhs);
  int record_div(int lhs, int rhs);
  int record_log(int arg);
  int record_exp(int arg);
  int record_sin(int arg);
  int record_sqrt(int arg);
  int record_erf(int arg);

  void reverse(int output_index, double seed = 1.0);

  double value(int index) const;
  double adjoint(int index) const;
  std::size_t size() const;
  const std::vector<Node>& nodes() const;

 private:
  int push_node(Op op, int lhs, int rhs, double value);

  std::vector<Node> nodes_;
  std::vector<double> values_;
  std::vector<double> adjoints_;
};

}  // namespace aad
