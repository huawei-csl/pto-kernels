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

#include <algorithm>
#include <cstdint>

#include "utils.h"

extern "C" void pto_launch_engram_dequant(uint32_t blockDim, void* stream,
                                          void* rows, void* scales,
                                          void* output, uint32_t num_rows,
                                          uint32_t cols, uint32_t row_stride,
                                          uint32_t scale_stride);

namespace pto_isa_ops {

/**
 * @brief Dequantizes row-wise MXFP8 (E4M3FN + UE8M0 block-32 scale) to BF16.
 *
 * Designed for DeepSeek-V4.1 Engram conditional memory lookup tables and
 * general block-32 MXFP8 row dequantization on Ascend 950 (A5).
 *
 * @param [in] rows Contiguous 2D tensor [num_rows, cols] (float8_e4m3fn or
 *                  uint8 byte view), cols > 0 and cols % 32 == 0.
 * @param [in] scales Contiguous 2D uint8 tensor [num_rows, cols / 32] of
 *                    UE8M0 exponent bytes.
 * @return at::Tensor Contiguous bfloat16 tensor [num_rows, cols].
 */
inline at::Tensor run_engram_dequant(const at::Tensor& rows,
                                     const at::Tensor& scales) {
  TORCH_CHECK(rows.device().type() == DEVICE_TYPE &&
                  scales.device().type() == DEVICE_TYPE,
              "engram_dequant: tensors must be on NPU");
  TORCH_CHECK(rows.dim() == 2 && scales.dim() == 2,
              "engram_dequant: expects 2D rows and scales tensors");
  TORCH_CHECK(rows.is_contiguous() && scales.is_contiguous(),
              "engram_dequant: expects contiguous tensors");
  TORCH_CHECK(rows.scalar_type() == at::kFloat8_e4m3fn ||
                  rows.scalar_type() == at::kByte,
              "engram_dequant: rows must be float8_e4m3fn or uint8");
  TORCH_CHECK(scales.scalar_type() == at::kByte ||
                  scales.scalar_type() == at::kFloat8_e8m0fnu,
              "engram_dequant: scales must be uint8 or float8_e8m0fnu");

  const int64_t num_rows = rows.size(0);
  const int64_t cols = rows.size(1);
  TORCH_CHECK(num_rows > 0 && cols > 0 && (cols % 32) == 0,
              "engram_dequant: cols must be a positive multiple of 32, got ",
              cols);
  TORCH_CHECK(scales.size(0) == num_rows && scales.size(1) == cols / 32,
              "engram_dequant: scales shape must be [", num_rows, ", ",
              cols / 32, "], got [", scales.size(0), ", ", scales.size(1), "]");

  at::Tensor out =
      at::empty({num_rows, cols}, rows.options().dtype(at::kBFloat16));
  const int64_t total_blocks = num_rows * (cols / 32);
  const uint32_t block_dim = static_cast<uint32_t>(
      std::min<int64_t>(GetNumVectorCores(), total_blocks));
  const uint32_t u_rows = static_cast<uint32_t>(num_rows);
  const uint32_t u_cols = static_cast<uint32_t>(cols);
  const uint32_t u_row_stride = static_cast<uint32_t>(rows.stride(0));
  const uint32_t u_scale_stride = static_cast<uint32_t>(scales.stride(0));

  EXEC_KERNEL_CMD(engram_dequant, block_dim, rows, scales, out, u_rows, u_cols,
                  u_row_stride, u_scale_stride);
  return out;
}

}  // namespace pto_isa_ops
