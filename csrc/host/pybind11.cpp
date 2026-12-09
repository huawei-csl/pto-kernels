/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
All rights reserved.

See LICENSE in the root of the software repository:
https://github.com/huawei-csl/pto-kernels/
for the full License text.
*/
#include <pybind11/pybind11.h>
#include <torch/extension.h>

#include "torch_abs.h"
#include "torch_batch_matrix_square.h"
#include "torch_block_quant.h"
#include "torch_csr_gather.h"
#include "torch_cube_norm.h"
#include "torch_cube_reduce.h"
#include "torch_cube_reduce_dim.h"
#include "torch_flash_attention.h"
#include "torch_gdn_chunk_cumsum.h"
#include "torch_gdn_chunk_h.h"
#include "torch_gdn_chunk_o.h"
#include "torch_gdn_mega.h"
#include "torch_gdn_scaled_dot_kkt.h"
#include "torch_gdn_wy_fast.h"
#include "torch_histogram.h"
#include "torch_kda_chunk_h.h"
#include "torch_kda_chunk_o.h"
#include "torch_kda_gate_cumsum.h"
#include "torch_kda_kkt.h"
#include "torch_kda_wy.h"
#include "torch_scan_ul1.h"
#include "torch_simple_matmul.h"
#include "torch_swiglu.h"
#include "torch_tri_inv_block_fwd.h"
#include "torch_tri_inv_col_sweep.h"
#include "torch_tri_inv_mix.h"
#include "torch_tri_inv_ns.h"
#include "torch_tri_inv_rank_one.h"
#include "torch_tri_inv_rec_unroll.h"
#include "torch_tri_inv_trick.h"

using namespace pto_isa_ops;

/**
 * @brief Pybind11 module.
 */
PYBIND11_MODULE(pto_kernels_ops, m) {
  m.doc() = "PTO-ISA Kernels";
  m.def(
      "get_aic_cores",
      [](int32_t device_id) { return pto_isa_ops::GetNumCubeCores(device_id); },
      pybind11::arg("device_id") = 0);
  m.def(
      "get_aiv_cores",
      [](int32_t device_id) {
        return pto_isa_ops::GetNumVectorCores(device_id);
      },
      pybind11::arg("device_id") = 0);
  m.def("pto_abs", &pto_isa_ops::run_abs);
  m.def("pto_histogram", &pto_isa_ops::run_histogram, py::arg("x"),
        py::arg("bins"), py::arg("range") = py::none());
  m.def("pto_gdn_chunk_h", &pto_isa_ops::run_gdn_chunk_h, py::arg("K"),
        py::arg("W"), py::arg("U"), py::arg("G"),
        py::arg("cu_seqlens") = at::zeros({1}), py::arg("batch_size"),
        py::arg("seq_len"), py::arg("total_chunks"));
  m.def("pto_kda_chunk_h", &pto_isa_ops::run_kda_chunk_h, py::arg("K"),
        py::arg("W"), py::arg("U"), py::arg("G"),
        py::arg("cu_seqlens") = at::zeros({1}), py::arg("batch_size"),
        py::arg("seq_len"), py::arg("total_chunks"), py::arg("chunk_size"));
  m.def("pto_kda_chunk_o", &pto_isa_ops::run_kda_chunk_o, py::arg("Q"),
        py::arg("K"), py::arg("V_corr"), py::arg("S"), py::arg("G"),
        py::arg("Mask"), py::arg("cu_seqlens") = at::zeros({1}),
        py::arg("batch_size"), py::arg("seq_len"), py::arg("total_chunks"));
  m.def("pto_gdn_chunk_cumsum", &pto_isa_ops::run_gdn_chunk_cumsum,
        py::arg("g"), py::arg("batch_size"), py::arg("seq_len"),
        py::arg("cu_seqlens") = at::zeros({1}));
  m.def("pto_kda_gate_cumsum", &pto_isa_ops::run_kda_gate_cumsum, py::arg("g"),
        py::arg("batch_size"), py::arg("seq_len"),
        py::arg("cu_seqlens") = at::zeros({1}));
  m.def("pto_batch_matrix_square", &pto_isa_ops::run_batch_matrix_square);
  m.def("pto_csr_gather", &pto_isa_ops::run_csr_gather);
  m.def("pto_flash_attention", &pto_isa_ops::run_flash_attention, py::arg("q"),
        py::arg("k"), py::arg("v"), py::arg("causal") = false,
        py::arg("qk_preload") = kFaQkPreload);
  m.def("pto_gdn_scaled_dot_kkt", &pto_isa_ops::run_gdn_scaled_dot_kkt,
        py::arg("K"), py::arg("Beta"), py::arg("G"), py::arg("Msk"),
        py::arg("batch_size"), py::arg("seq_len"),
        py::arg("cu_seqlens") = at::zeros({1}));
  m.def("pto_gdn_chunk_o", &pto_isa_ops::run_gdn_chunk_o, py::arg("Q"),
        py::arg("K"), py::arg("V"), py::arg("S"), py::arg("G"), py::arg("Msk"),
        py::arg("batch_size"), py::arg("seq_len"),
        py::arg("cu_seqlens") = at::zeros({1}));
  m.def("pto_gdn_mega", &pto_isa_ops::run_gdn_mega, py::arg("q"), py::arg("k"),
        py::arg("v"), py::arg("g"), py::arg("beta"), py::arg("mask_lower"),
        py::arg("mask_full"), py::arg("minus_identity"), py::arg("cu_seqlens"),
        py::arg("out"), py::arg("g_sum"), py::arg("g_t"), py::arg("beta_t"),
        py::arg("A"), py::arg("A_inv_f32"), py::arg("A_inv"), py::arg("w"),
        py::arg("u"), py::arg("s"), py::arg("v_new"), py::arg("final_state"),
        py::arg("initial_state"), py::arg("has_initial_state"),
        py::arg("kkt_workspace"), py::arg("wy_workspace_a1"),
        py::arg("wy_workspace_a2"), py::arg("h_workspace"),
        py::arg("o_workspace_qk"), py::arg("o_workspace_qs"),
        py::arg("o_workspace_gated"), py::arg("block_dim"),
        py::arg("batch_size"), py::arg("seq_len"), py::arg("total_tokens"),
        py::arg("num_matrices"));
  m.def("pto_scan_ul1", &pto_isa_ops::run_scan_ul1);
  m.def("pto_simple_matmul", &pto_isa_ops::run_simple_matmul);
  m.def("pto_cube_reduce", &pto_isa_ops::run_cube_reduce, py::arg("x"));
  m.def("pto_cube_norm", &pto_isa_ops::run_cube_norm, py::arg("x"));
  m.def("pto_cube_reduce_dim", &pto_isa_ops::run_cube_reduce_dim, py::arg("x"),
        py::arg("dim"));
  m.def("pto_swiglu", &pto_isa_ops::run_swiglu, py::arg("x"),
        py::arg("dim") = -1);
  m.def("pto_tri_inv_block_fwd", &pto_isa_ops::run_tri_inv_block_fwd,
        py::arg("x"), py::arg("is_bsnd_format") = false,
        py::arg("output_fp32") = false);
  m.def("pto_tri_inv_trick", &pto_isa_ops::run_tri_inv_trick);
  m.def("pto_tri_inv_rec_unroll", &pto_isa_ops::run_tri_inv_rec_unroll,
        py::arg("M"), py::arg("cu_seqlens") = at::zeros({1}),
        py::arg("is_bsnd_format") = false, py::arg("is_lower") = false,
        py::arg("max_doubling_block_size") = 16);
  m.def("pto_tri_inv_mix", &pto_isa_ops::run_tri_inv_mix, py::arg("M"),
        py::arg("cu_seqlens") = at::zeros({1}),
        py::arg("is_bsnd_format") = false, py::arg("is_lower") = false,
        py::arg("max_doubling_block_size") = 16,
        py::arg("cube_fraction") = py::none());
  m.def("pto_tri_inv_ns", &pto_isa_ops::run_tri_inv_ns, py::arg("M"),
        py::arg("num_iters") = 0, py::arg("scale_value") = 0.0f);
  m.def("pto_tri_inv_col_sweep", &pto_isa_ops::run_tri_inv_col_sweep,
        py::arg("x"), py::arg("is_bsnd_format") = false,
        py::arg("cu_seqlens") = at::zeros({1}));
  m.def("pto_tri_inv_rank_one", &pto_isa_ops::run_tri_inv_rank_one,
        py::arg("x"), py::arg("is_lower") = true,
        py::arg("is_bsnd_format") = false,
        py::arg("cu_seqlens") = at::zeros({1}));
  m.def("pto_gdn_wy_fast", &pto_isa_ops::run_gdn_wy_fast, py::arg("K"),
        py::arg("V"), py::arg("Beta"), py::arg("G"), py::arg("A"),
        py::arg("batch_size"), py::arg("seq_len"),
        py::arg("cu_seqlens") = at::zeros({1}));
  m.def("pto_kda_wy", &pto_isa_ops::run_kda_wy, py::arg("K"), py::arg("V"),
        py::arg("G"), py::arg("Beta"), py::arg("INV"), py::arg("batch_size"),
        py::arg("seq_len"), py::arg("cu_seqlens") = at::zeros({1}));
  m.def("pto_kda_kkt", &pto_isa_ops::run_kda_kkt, py::arg("K"), py::arg("G_cs"),
        py::arg("Beta"), py::arg("batch_size"), py::arg("seq_len"),
        py::arg("cu_seqlens") = at::zeros({1}));
  m.def("pto_macaq_hadamard", &pto_isa_ops::run_macaq_hadamard, py::arg("x"),
        py::arg("diag") = py::none(), py::arg("block_size") = 32);
  m.def("_pto_block_gemv", &pto_isa_ops::run_block_gemv, py::arg("a"),
        py::arg("w"), py::arg("fmt"), py::arg("lut"), py::arg("ksigns"),
        py::arg("diag") = py::none(), py::arg("hadamard_block") = 0);
  m.def("_pto_block_gemv_routed", &pto_isa_ops::run_block_gemv_routed,
        py::arg("a"), py::arg("w"), py::arg("expert_ids"), py::arg("fmt"),
        py::arg("lut"), py::arg("ksigns"), py::arg("diag") = py::none(),
        py::arg("hadamard_block") = 0);
  m.def("_pto_block_dequant", &pto_isa_ops::run_block_dequant, py::arg("w"),
        py::arg("fmt"), py::arg("lut"), py::arg("ksigns"),
        py::arg("out_bf16") = false);
}
