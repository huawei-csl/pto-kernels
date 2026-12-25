/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
All rights reserved.

See LICENSE in the root of the software repository:
https://github.com/huawei-csl/pto-kernels/
for the full License text.
*/
#pragma once

#include <ATen/ATen.h>
#include <torch/library.h>

#include <array>
#include <cstdint>
#include <vector>

#include "utils.h"

extern "C" {
void pto_launch_mxfp4_routed_gate(uint32_t blockDim, void* stream, void* a,
                                  void* sfa, void* gate_up, int32_t count,
                                  void* s0, void* s1, void* s2, void* s3,
                                  void* s4, void* s5);
void pto_launch_mxfp4_routed_swiglu_quant(uint32_t blockDim, void* stream,
                                          void* gate_up, void* weights,
                                          void* hidden_fp8, void* hidden_sfa,
                                          uint32_t encoded_columns);
void pto_launch_mxfp4_routed_down(uint32_t blockDim, void* stream,
                                  void* hidden_fp8, void* hidden_sfa, void* out,
                                  int32_t count, void* s0, void* s1, void* s2,
                                  void* s3, void* s4, void* s5);
}  // extern "C"

namespace pto_isa_ops {

/**
 * @brief Runs 3-stage packed MXFP4 (E2M1 + UE8M0) routed MoE on Ascend 950 (A5)
 *        for 1..6 active experts (K=5120, inter=2304):
 *        1. Mix (1 AIC : 2 AIV) W1/W3 gate+up with in-kernel E2M1->E4M3FN LUT
 *        2. Vec clamped SwiGLU + routing weight + NV MXFP8 TQUANT
 *        3. Mix (1 AIC : 2 AIV) W2 down projection -> BF16 [count, 5120]
 *
 * @param [in] a_fp8 Contiguous [1, 5120] float8_e4m3fn activation on NPU.
 * @param [in] a_scales Contiguous [1, 160] uint8/float8_e8m0fnu scales on NPU.
 * @param [in] expert_slots Vector of 1..6 contiguous uint8 NPU tensors, each
 *                          holding one packed MXFP4 expert slot (18,800,640 B).
 * @param [in] route_weights Contiguous float32 [1, top_k] routing weights.
 * @param [in] route_cols Vector of `count` column indices (0..7) into
 *                        `route_weights`.
 * @return at::Tensor Contiguous bfloat16 [count, 5120] expert outputs on NPU.
 */
inline at::Tensor run_mxfp4_routed_moe(
    const at::Tensor& a_fp8, const at::Tensor& a_scales,
    const std::vector<at::Tensor>& expert_slots,
    const at::Tensor& route_weights, const std::vector<int64_t>& route_cols) {
  constexpr int64_t kSlotBytes = 18800640;
  constexpr int64_t kGateN = 2304;
  constexpr int64_t kDownN = 5120;
  constexpr int64_t kHiddenSfaStride = 96;

  const int32_t count = static_cast<int32_t>(expert_slots.size());
  TORCH_CHECK(count >= 1 && count <= 6,
              "mxfp4_routed_moe: expects 1..6 expert slots, got ", count);
  TORCH_CHECK(static_cast<int32_t>(route_cols.size()) == count,
              "mxfp4_routed_moe: route_cols length must match expert_slots");
  TORCH_CHECK(a_fp8.device().type() == DEVICE_TYPE &&
                  a_scales.device().type() == DEVICE_TYPE &&
                  route_weights.device().type() == DEVICE_TYPE,
              "mxfp4_routed_moe: all tensors must be on NPU");
  TORCH_CHECK(a_fp8.is_contiguous() && a_fp8.numel() == kDownN,
              "mxfp4_routed_moe: a_fp8 must have 5120 elements");
  TORCH_CHECK(a_scales.is_contiguous() && a_scales.numel() == kDownN / 32,
              "mxfp4_routed_moe: a_scales must have 160 elements");
  TORCH_CHECK(route_weights.is_contiguous() &&
                  route_weights.scalar_type() == at::kFloat,
              "mxfp4_routed_moe: route_weights must be contiguous float32");

  std::array<void*, 6> s_ptrs = {nullptr, nullptr, nullptr,
                                 nullptr, nullptr, nullptr};
  uint32_t encoded_cols = 0;
  for (int32_t i = 0; i < count; ++i) {
    const auto& s = expert_slots[static_cast<size_t>(i)];
    TORCH_CHECK(s.device().type() == DEVICE_TYPE && s.is_contiguous() &&
                    s.scalar_type() == at::kByte && s.numel() >= kSlotBytes,
                "mxfp4_routed_moe: expert slot ", i,
                " must be contiguous uint8 (>= 18,800,640 bytes) on NPU");
    s_ptrs[static_cast<size_t>(i)] = s.data_ptr();
    const int64_t col = route_cols[static_cast<size_t>(i)];
    TORCH_CHECK(col >= 0 && col < 8,
                "mxfp4_routed_moe: route_col out of range [0, 7]");
    encoded_cols |= (static_cast<uint32_t>(col) << (4 * i));
  }

  auto bf16_opts = a_fp8.options().dtype(at::kBFloat16);
  auto fp8_opts = a_fp8.options().dtype(at::kFloat8_e4m3fn);
  auto u8_opts = a_fp8.options().dtype(at::kByte);

  at::Tensor gate_up = at::empty({count, 2 * kGateN}, bf16_opts);
  at::Tensor hidden_fp8 = at::empty({count, kGateN}, fp8_opts);
  at::Tensor hidden_sfa = at::empty({count, kHiddenSfaStride}, u8_opts);
  at::Tensor out = at::empty({count, kDownN}, bf16_opts);

  const uint32_t cube_cores = GetNumCubeCores();
  const uint32_t vec_blocks = static_cast<uint32_t>(count);

  EXEC_KERNEL_CMD(mxfp4_routed_gate, cube_cores, a_fp8, a_scales, gate_up,
                  count, s_ptrs[0], s_ptrs[1], s_ptrs[2], s_ptrs[3], s_ptrs[4],
                  s_ptrs[5]);
  EXEC_KERNEL_CMD(mxfp4_routed_swiglu_quant, vec_blocks, gate_up, route_weights,
                  hidden_fp8, hidden_sfa, encoded_cols);
  EXEC_KERNEL_CMD(mxfp4_routed_down, cube_cores, hidden_fp8, hidden_sfa, out,
                  count, s_ptrs[0], s_ptrs[1], s_ptrs[2], s_ptrs[3], s_ptrs[4],
                  s_ptrs[5]);
  return out;
}

}  // namespace pto_isa_ops
