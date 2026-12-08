/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
All rights reserved.

See LICENSE in the root of the software repository:
https://github.com/huawei-csl/pto-kernels/
for the full License text.
*/
#pragma once

#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>

#include <algorithm>
#include <limits>

#include "utils.h"

extern "C" int32_t rtGetC2cCtrlAddr(uint64_t* addr, uint32_t* len);

extern "C" {

void pto_launch_histogram_256_cube(uint32_t blockDim, void* stream,
                                   void* ffts_addr, void* ids, void* ws_base,
                                   void* partials_f32, void* partials_i32,
                                   void* hist_out, uint64_t total_len,
                                   uint32_t num_chunks, uint32_t tile);

}  // extern "C"

namespace pto_isa_ops {

/**
 * @brief 256-bin histogram of a uint8 NPU vector using the cube unit.
 *
 * Splits each uint8 element into its base-16 digits (high = x >> 4,
 * low = x & 0xF), encodes each chunk of `tile` elements as two one-hot fp16
 * matrices A[16, tile] and B[tile, 16] on the vector cores, multiplies them on
 * the cube cores into a 16x16 partial count matrix, and reduces the partials
 * into an int32[256] histogram.
 *
 * @param [in] ids 1D NPU uint8 tensor with at most INT32_MAX elements.
 * @param [in] tile Chunk size along the input; one of 16, 32, 64, or 128.
 * @return at::Tensor 1D int32 tensor of length 256 on the same NPU device.
 */
at::Tensor run_histogram_256_cube(const at::Tensor& ids, int64_t tile = 128) {
  TORCH_CHECK(ids.device().type() == DEVICE_TYPE,
              "pto_histogram_256_cube: tensor must be on NPU, got ",
              ids.device());
  TORCH_CHECK(ids.scalar_type() == at::kByte,
              "pto_histogram_256_cube: expected uint8 input, got ",
              ids.scalar_type());
  TORCH_CHECK(ids.dim() == 1,
              "pto_histogram_256_cube: expected a 1D vector, got ", ids.dim(),
              "D");
  TORCH_CHECK(ids.numel() <= std::numeric_limits<int32_t>::max(),
              "pto_histogram_256_cube: input length exceeds INT32_MAX");
  TORCH_CHECK(tile == 16 || tile == 32 || tile == 64 || tile == 128,
              "pto_histogram_256_cube: tile must be 16, 32, 64, or 128, got ",
              tile);

  const c10::DeviceGuard device_guard(ids.device());
  const auto int_options = ids.options().dtype(at::kInt);

  if (ids.numel() == 0) {
    return at::zeros({256}, int_options);
  }

  const at::Tensor ids_contig = ids.contiguous();
  const uint64_t total_len = static_cast<uint64_t>(ids_contig.numel());
  const uint32_t tile_u32 = static_cast<uint32_t>(tile);
  const uint32_t num_chunks =
      static_cast<uint32_t>((total_len + tile_u32 - 1) / tile_u32);
  const uint32_t num_cores = std::max(1u, GetNumCubeCores());
  const uint32_t block_dim = std::min(num_chunks, num_cores);

  const at::Tensor ws_base =
      at::empty({static_cast<int64_t>(block_dim) * 4 * 16 * tile},
                ids.options().dtype(at::kHalf));
  const at::Tensor partials_f32 = at::empty(
      {static_cast<int64_t>(block_dim) * 256}, ids.options().dtype(at::kFloat));
  const at::Tensor partials_i32 =
      at::empty({static_cast<int64_t>(block_dim) * 256}, int_options);
  const at::Tensor hist_out = at::empty({256}, int_options);

  uint64_t ffts = 0;
  uint32_t ffts_len = 0;
  const auto rt_status = rtGetC2cCtrlAddr(&ffts, &ffts_len);
  TORCH_CHECK(rt_status == 0 && ffts != 0,
              "pto_histogram_256_cube: failed to get FFTS control address, "
              "error ",
              rt_status);
  void* ffts_addr = reinterpret_cast<void*>(ffts);

  EXEC_KERNEL_CMD(histogram_256_cube, block_dim, ffts_addr, ids_contig, ws_base,
                  partials_f32, partials_i32, hist_out, total_len, num_chunks,
                  tile_u32);

  return hist_out;
}

}  // namespace pto_isa_ops
