/* Copyright 2023-2024 CMU
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "mirage/threadblock/element_unary.h"
#include "mirage/threadblock/forloop_accum.h"
#include "mirage/threadblock/graph.h"
#include "mirage/threadblock/operator.h"
#include "mirage/threadblock/reduction.h"
#include "mirage/threadblock/smem_tensor.h"
#include "mirage/transpiler/utils.h"
#include "mirage/triton_transpiler/transpile.h"
#include <algorithm>
#include <iomanip>
#include <limits>
#include <sstream>

inline int round_up_to_power_of_2(int n) {
  if (n <= 0) {
    return 1;
  }
  n--;
  n |= n >> 1;
  n |= n >> 2;
  n |= n >> 4;
  n |= n >> 8;
  n |= n >> 16;
  return n + 1;
}

inline bool is_power_of_2(int n) {
  return n > 0 && (n & (n - 1)) == 0;
}

namespace mirage {
namespace triton_transpiler {

namespace kn = mirage::kernel;
namespace tb = mirage::threadblock;

using mirage::transpiler::CodeKeeper;
using mirage::transpiler::Combine;
using mirage::transpiler::fmt;
using mirage::transpiler::map;
using std::string;

inline std::string get_tensor_shape(tb::STensor const &stensor) {
  std::string shape = "";
  for (int i = 0; i < stensor.num_dims; i++) {
    shape += fmt("$,", stensor.dim[i]);
  }
  return shape;
}

std::vector<int> adjust_tensor_dims(tb::STensor const &stensor) {
  std::vector<int> adjusted_dims;
  for (int i = 0; i < stensor.num_dims; i++) {
    adjusted_dims.push_back(round_up_to_power_of_2(stensor.dim[i]));
  }
  return adjusted_dims;
}

string operator_type_to_triton(type::TBOperatorType type) {
  switch (type) {
    case type::TB_EXP_OP:
      return "tl.exp";
    case type::TB_SILU_OP:
      return "tl.sigmoid";
    case type::TB_SQRT_OP:
      return "tl.sqrt";
    case type::TB_DIV_OP:
      return "tl.fdiv"; // TODO: AttributeError: module 'triton.language' has no
                        // attribute 'div_rn'
    case type::TB_POW_OP:
      return "libdevice.pow";
    case type::TB_ADD_OP:
      return "+";
    case type::TB_SUB_OP:
      return "-";
    case type::TB_MUL_OP:
      return "*";
    default:
      throw std::runtime_error(
          fmt("Unsupported Triton elementwise operator $", type));
  }
}

// Broadcast a vector of indices along one logical tensor axis.
std::string along_axis(std::string const &expr, int axis, int rank) {
  std::vector<std::string> axes(rank, "None");
  axes[axis] = ":";
  return fmt("($)[$]", expr, axes);
}

std::string generate_mask_expr(tb::STensor const &stensor,
                               std::vector<int> const &adjusted_dims) {
  std::string mask;
  for (int i = 0; i < stensor.num_dims; ++i) {
    if (stensor.dim[i] != adjusted_dims[i]) {
      auto lanes = along_axis(
          fmt("tl.arange(0, $)", adjusted_dims[i]), i, stensor.num_dims);
      mask +=
          (mask.empty() ? "" : " & ") + fmt("($ < $)", lanes, stensor.dim[i]);
    }
  }
  return mask;
}

std::string tile_offset(std::vector<std::string> const &indices,
                        kn::DTensor const &tensor) {
  std::string offset;
  for (int i = 0; i < tensor.num_dims; ++i) {
    offset += (i ? " + " : "") + fmt("$.to(tl.int64) * stride$[$]",
                                     along_axis(indices[i], i, tensor.num_dims),
                                     tensor.guid,
                                     i);
  }
  return offset;
}

std::string tile_indices(int axis,
                         int3 const &mapping,
                         int tile_size,
                         int padded_size,
                         int loop_axis = -1) {
  std::string lanes = fmt("tl.arange(0, $)", padded_size);
  int mapped_axes[] = {mapping.x, mapping.y, mapping.z};
  for (int pid = 0; pid < 3; ++pid) {
    if (mapped_axes[pid] == axis) {
      lanes += fmt(" + tl.program_id($) * $", pid, tile_size);
    }
  }
  if (loop_axis == axis) {
    lanes += fmt(" + i * $", tile_size);
  }
  return lanes;
}

void emit_reduction(CodeKeeper &code, tb::TBOperator const *tb_op) {
  auto const &input = tb_op->input_tensors.at(0);
  auto const &output = tb_op->output_tensors.at(0);
  auto const *reduction = static_cast<tb::TBReductionOp const *>(tb_op);
  bool is_max = reduction->reduce_size == -1;
  int axis = reduction->reduce_dim;
  auto value = fmt("stensor$.to(tl.float32)", input.guid);
  auto mask = generate_mask_expr(input, adjust_tensor_dims(input));
  if (!mask.empty()) {
    value =
        fmt("tl.where($, $, $)", mask, value, is_max ? "float('-inf')" : "0.0");
  }
  if (reduction->reduce_size > 1) {
    if (input.dim[axis] % reduction->reduce_size != 0) {
      throw std::runtime_error(
          "Triton grouped reduction requires evenly sized groups");
    }
    code.e("stensor$ = grouped_sum($, $, $, $)",
           output.guid,
           value,
           axis,
           input.dim[axis],
           reduction->reduce_size);
    return;
  }
  code.e("$ = $($, axis=$, keep_dims=True)",
         fmt("stensor$", output.guid),
         is_max ? "tl.max" : "tl.sum",
         value,
         axis);
}

void emit_mul_scalar(CodeKeeper &code, tb::TBOperator const *op) {
  auto const *unary = static_cast<tb::TBElementUnaryOp const *>(op);
  std::ostringstream scalar;
  scalar << std::setprecision(std::numeric_limits<float>::max_digits10)
         << unary->scalar;
  code.e("stensor$ = stensor$ * $",
         op->output_tensors.at(0).guid,
         op->input_tensors.at(0).guid,
         scalar.str());
}

void emit_matmul(CodeKeeper &code, tb::TBOperator const *op) {
  auto const &a = op->input_tensors.at(0);
  auto const &b = op->input_tensors.at(1);
  code.e("stensor$ = threadblock_dot(stensor$, stensor$, $, $, $)",
         op->output_tensors.at(0).guid,
         a.guid,
         b.guid,
         a.dim[a.num_dims - 2],
         b.dim[b.num_dims - 1],
         a.dim[a.num_dims - 1]);
}

TritonCustomOPTranspileResult
    TritonTranspiler::transpile_kn_custom_op(kn::KNCustomizedOp const *op) {
  tb::Graph const &g = op->bgraph;
  int cur_kernel_idx = kernel_idx_counter++;
  string func_name = fmt("custom_kernel_$", cur_kernel_idx);

  // Generate kernel function
  CodeKeeper code;
  code.e("@triton.jit");
  auto tensors = Combine(op->output_tensors, op->input_tensors);
  std::vector<string> args;
  for (auto const &t : tensors) {
    auto name = fmt("dtensor$", t.guid);
    if (std::find(args.begin(), args.end(), name) == args.end()) {
      args.push_back(name);
      args.push_back(fmt("stride$: tl.constexpr", t.guid));
    }
  }
  code.e("def $($):", func_name, args);
  code.inc_indent();

  // Initialize accumulation tensors
  for (tb::TBOperator *tb_op : g.operators) {
    if (tb_op->op_type == type::TB_FORLOOP_ACCUM_NO_RED_OP) {
      tb::STensor const &stensor = tb_op->output_tensors.at(0);
      std::vector<int> adjusted_dims = adjust_tensor_dims(stensor);
      // STensorMeta meta = stensor_metas.at(stensor.guid);

      // Create accumulator with appropriate shape
      std::string shape = "";
      for (int i = 0; i < stensor.num_dims; i++) {
        // shape += fmt("$,", stensor.dim[i]);
        shape += fmt("$,", adjusted_dims[i]);
      }
      code.e("$ = tl.zeros(($), dtype=tl.float32)",
             fmt("stensor$", stensor.guid),
             shape);
      code.e("# Original shape: ($)", get_tensor_shape(stensor));
    }
  }
  // Generate forloop if needed
  if (g.forloop_range > 1) {
    code.e("for i in range($):", g.forloop_range);
    code.inc_indent();
  }

  // Generate code for operators before accum
  for (tb::TBOperator *tb_op : g.operators) {
    bool after_accum = false;
    for (tb::STensor const &input : tb_op->input_tensors) {
      if (input.after_accum) {
        after_accum = true;
      }
    }
    if (after_accum) {
      continue;
    }
    switch (tb_op->op_type) {
      case type::TB_INPUT_OP: {
        tb::TBInputOp const *input_op =
            static_cast<tb::TBInputOp const *>(tb_op);
        kn::DTensor const &dtensor = input_op->dtensor;
        tb::STensor const &stensor = input_op->output_tensors.at(0);
        std::vector<int> adjusted_dims = adjust_tensor_dims(stensor);

        int3 imap = input_op->input_map;
        int forloop_dim = input_op->forloop_dim;

        std::vector<std::string> dim_exprs;
        for (int i = 0; i < stensor.num_dims; i++) {
          dim_exprs.push_back(
              tile_indices(i,
                           imap,
                           stensor.dim[i],
                           adjusted_dims[i],
                           g.forloop_range > 1 ? forloop_dim : -1));
        }
        auto ptr_expr = tile_offset(dim_exprs, dtensor);
        auto mask_expr = generate_mask_expr(stensor, adjusted_dims);

        // Generate load instruction
        auto mask_arg =
            mask_expr.empty() ? "" : fmt(", mask=$, other=0", mask_expr);
        code.e("$ = tl.load($ + $$)",
               fmt("stensor$", stensor.guid),
               fmt("dtensor$", dtensor.guid),
               ptr_expr,
               mask_arg);
        break;
      }

      case type::TB_OUTPUT_OP: {
        throw std::runtime_error(
            "Triton requires threadblock outputs after accumulation");
        break;
      }

      case type::TB_MATMUL_OP: {
        emit_matmul(code, tb_op);
        break;
      }

      case type::TB_FORLOOP_ACCUM_NO_RED_OP: {
        tb::STensor const &input = tb_op->input_tensors.at(0);
        tb::STensor const &output = tb_op->output_tensors.at(0);
        code.e("$ += $",
               fmt("stensor$", output.guid),
               fmt("stensor$", input.guid));
        break;
      }

      case type::TB_EXP_OP:
      case type::TB_SILU_OP:
      case type::TB_SQRT_OP: {
        tb::STensor const &input = tb_op->input_tensors.at(0);
        tb::STensor const &output = tb_op->output_tensors.at(0);
        assert(input.num_dims == output.num_dims);

        string op_str = operator_type_to_triton(tb_op->op_type);

        auto x = fmt("stensor$", input.guid);
        auto value = fmt("$($.to(tl.float32))", op_str, x);
        code.e("$ = $",
               fmt("stensor$", output.guid),
               tb_op->op_type == type::TB_SILU_OP ? fmt("$ * $", x, value)
                                                  : value);
        break;
      }
      case type::TB_SQUARE_OP: {
        tb::STensor const &input = tb_op->input_tensors.at(0);
        tb::STensor const &output = tb_op->output_tensors.at(0);
        code.e("$ = $.to(tl.float32) * $.to(tl.float32)",
               fmt("stensor$", output.guid),
               fmt("stensor$", input.guid),
               fmt("stensor$", input.guid));
        break;
      }
      case type::TB_MUL_SCALAR_OP:
        emit_mul_scalar(code, tb_op);
        break;
      case type::TB_ADD_OP:
      case type::TB_MUL_OP:
      case type::TB_SUB_OP: {
        tb::STensor const &input0 = tb_op->input_tensors.at(0);
        tb::STensor const &input1 = tb_op->input_tensors.at(1);
        tb::STensor const &output = tb_op->output_tensors.at(0);
        assert(input0.num_dims == input1.num_dims);
        assert(input1.num_dims == output.num_dims);
        string op_str = operator_type_to_triton(tb_op->op_type);
        code.e("$ = $ $ $",
               fmt("stensor$", output.guid),
               fmt("stensor$", input0.guid),
               op_str,
               fmt("stensor$", input1.guid));
        break;
      }
      case type::TB_DIV_OP: {
        tb::STensor const &input0 = tb_op->input_tensors.at(0);
        tb::STensor const &input1 = tb_op->input_tensors.at(1);
        tb::STensor const &output = tb_op->output_tensors.at(0);
        assert(input0.num_dims == input1.num_dims);
        assert(input1.num_dims == output.num_dims);
        code.e("$ = $.to(tl.float32) / $.to(tl.float32)",
               fmt("stensor$", output.guid),
               fmt("stensor$", input0.guid),
               fmt("stensor$", input1.guid));
        break;
      }
      case type::TB_POW_OP: {
        tb::STensor const &input0 = tb_op->input_tensors.at(0);
        tb::STensor const &input1 = tb_op->input_tensors.at(1);
        tb::STensor const &output = tb_op->output_tensors.at(0);
        assert(input0.num_dims == input1.num_dims);
        assert(input1.num_dims == output.num_dims);
        code.e("$ = libdevice.pow($.to(tl.float32), $.to(tl.float32))",
               fmt("stensor$", output.guid),
               fmt("stensor$", input0.guid),
               fmt("stensor$", input1.guid));
        break;
      }

      case type::TB_REDUCTION_0_TO_DIMX_OP:
      case type::TB_REDUCTION_1_TO_DIMX_OP:
      case type::TB_REDUCTION_2_TO_DIMX_OP:
      case type::TB_REDUCTION_0_MAX_OP:
      case type::TB_REDUCTION_1_MAX_OP:
      case type::TB_REDUCTION_2_MAX_OP:
      case type::TB_REDUCTION_0_OP:
      case type::TB_REDUCTION_1_OP:
      case type::TB_REDUCTION_2_OP:
        emit_reduction(code, tb_op);
        break;

      default:
        throw std::runtime_error(
            fmt("Unsupported Triton threadblock operator $", tb_op->op_type));
    }
  }
  if (g.forloop_range > 1) {
    code.dec_indent();
  }

  // Perform post processing after forloop accum
  for (tb::TBOperator *tb_op : g.operators) {
    bool after_accum = false;
    for (tb::STensor const &input : tb_op->input_tensors) {
      if (input.after_accum) {
        after_accum = true;
      }
    }
    if (!after_accum) {
      continue;
    }

    switch (tb_op->op_type) {
      case type::TB_INPUT_OP: {
        throw std::runtime_error(
            "Triton requires threadblock inputs before accumulation");
        break;
      }

      case type::TB_OUTPUT_OP: {
        tb::TBOutputOp const *output_op =
            static_cast<tb::TBOutputOp const *>(tb_op);
        kn::DTensor const &dtensor = output_op->dtensor;
        tb::STensor const &stensor = output_op->input_tensors.at(0);
        std::vector<int> adjusted_dims = adjust_tensor_dims(stensor);

        int3 omap = output_op->output_map;

        std::vector<std::string> dim_exprs;
        for (int i = 0; i < stensor.num_dims; i++) {
          dim_exprs.push_back(
              tile_indices(i, omap, stensor.dim[i], adjusted_dims[i]));
        }

        auto ptr_expr = tile_offset(dim_exprs, dtensor);
        auto mask_expr = generate_mask_expr(stensor, adjusted_dims);

        if (!mask_expr.empty()) {
          code.e("tl.store($ + $, $, mask=$)",
                 fmt("dtensor$", output_op->dtensor.guid),
                 ptr_expr,
                 fmt("stensor$", stensor.guid),
                 mask_expr == "" ? "None" : mask_expr);
        } else {
          code.e("tl.store($ + $, $)",
                 fmt("dtensor$", output_op->dtensor.guid),
                 ptr_expr,
                 fmt("stensor$", stensor.guid));
        }

        break;
      }

      case type::TB_EXP_OP:
      case type::TB_SILU_OP:
      case type::TB_SQRT_OP: {
        tb::STensor const &input = tb_op->input_tensors.at(0);
        tb::STensor const &output = tb_op->output_tensors.at(0);

        string op_str = operator_type_to_triton(tb_op->op_type);
        auto x = fmt("stensor$", input.guid);
        auto value = fmt("$($.to(tl.float32))", op_str, x);
        code.e("$ = $",
               fmt("stensor$", output.guid),
               tb_op->op_type == type::TB_SILU_OP ? fmt("$ * $", x, value)
                                                  : value);
        break;
      }
      case type::TB_SQUARE_OP: {
        tb::STensor const &input = tb_op->input_tensors.at(0);
        tb::STensor const &output = tb_op->output_tensors.at(0);
        code.e("$ = $.to(tl.float32) * $.to(tl.float32)",
               fmt("stensor$", output.guid),
               fmt("stensor$", input.guid),
               fmt("stensor$", input.guid));
        break;
      }
      case type::TB_MUL_SCALAR_OP:
        emit_mul_scalar(code, tb_op);
        break;
      case type::TB_ADD_OP:
      case type::TB_MUL_OP:
      case type::TB_SUB_OP: {
        tb::STensor const &input0 = tb_op->input_tensors.at(0);
        tb::STensor const &input1 = tb_op->input_tensors.at(1);
        tb::STensor const &output = tb_op->output_tensors.at(0);

        string op_symbol = "";
        switch (tb_op->op_type) {
          case type::TB_ADD_OP:
            op_symbol = "+";
            break;
          case type::TB_MUL_OP:
            op_symbol = "*";
            break;
          case type::TB_SUB_OP:
            op_symbol = "-";
            break;
          default:
            assert(false);
        }

        code.e("$ = $ $ $",
               fmt("stensor$", output.guid),
               fmt("stensor$", input0.guid),
               op_symbol,
               fmt("stensor$", input1.guid));
        break;
      }
      case type::TB_DIV_OP: {
        tb::STensor const &input0 = tb_op->input_tensors.at(0);
        tb::STensor const &input1 = tb_op->input_tensors.at(1);
        tb::STensor const &output = tb_op->output_tensors.at(0);
        code.e("$ = $.to(tl.float32) / $.to(tl.float32)",
               fmt("stensor$", output.guid),
               fmt("stensor$", input0.guid),
               fmt("stensor$", input1.guid));
        break;
      }
      case type::TB_POW_OP: {
        tb::STensor const &input0 = tb_op->input_tensors.at(0);
        tb::STensor const &input1 = tb_op->input_tensors.at(1);
        tb::STensor const &output = tb_op->output_tensors.at(0);
        assert(input0.num_dims == input1.num_dims);
        assert(input1.num_dims == output.num_dims);
        code.e("$ = libdevice.pow($.to(tl.float32), $.to(tl.float32))",
               fmt("stensor$", output.guid),
               fmt("stensor$", input0.guid),
               fmt("stensor$", input1.guid));
        break;
      }

      case type::TB_REDUCTION_0_TO_DIMX_OP:
      case type::TB_REDUCTION_1_TO_DIMX_OP:
      case type::TB_REDUCTION_2_TO_DIMX_OP:
      case type::TB_REDUCTION_0_MAX_OP:
      case type::TB_REDUCTION_1_MAX_OP:
      case type::TB_REDUCTION_2_MAX_OP:
      case type::TB_REDUCTION_0_OP:
      case type::TB_REDUCTION_1_OP:
      case type::TB_REDUCTION_2_OP:
        emit_reduction(code, tb_op);
        break;
      case type::TB_MATMUL_OP: {
        emit_matmul(code, tb_op);
        break;
      }
      default: {
        std::cout << "Unsupported op_type: " << tb_op->op_type << std::endl;
        throw std::runtime_error(fmt("Unsupported op_type: $", tb_op->op_type));
      }
    }
  }

  return TritonCustomOPTranspileResult{func_name, code.to_string()};
}

} // namespace triton_transpiler
} // namespace mirage
