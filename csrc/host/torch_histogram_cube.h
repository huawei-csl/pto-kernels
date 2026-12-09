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
#include <utility>

#include "utils.h"

extern "C" int32_t rtGetC2cCtrlAddr(uint64_t* addr, uint32_t* len);

extern "C" {

void pto_launch_histogram_cube_u8(uint32_t blockDim, void* stream,
                                  void* ffts_addr, void* ids, void* ws_base,
                                  void* partials_f32, void* partials_i32,
                                  void* hist_out, uint64_t total_len,
                                  uint32_t num_chunks, uint32_t bins,
                                  uint32_t rows, uint32_t cols, uint32_t tile);

void pto_launch_histogram_cube_i16(uint32_t blockDim, void* stream,
                                   void* ffts_addr, void* ids, void* ws_base,
                                   void* partials_f32, void* partials_i32,
                                   void* hist_out, uint64_t total_len,
                                   uint32_t num_chunks, uint32_t bins,
                                   uint32_t rows, uint32_t cols, uint32_t tile);

void pto_launch_histogram_cube_i32(uint32_t blockDim, void* stream,
                                   void* ffts_addr, void* ids, void* ws_base,
                                   void* partials_f32, void* partials_i32,
                                   void* hist_out, uint64_t total_len,
                                   uint32_t num_chunks, uint32_t bins,
                                   uint32_t rows, uint32_t cols, uint32_t tile);

}  // extern "C"

namespace pto_isa_ops {

namespace {

constexpr int64_t kMaxCubeHistBins = 128 * 128;

inline std::pair<uint32_t, uint32_t> SelectHistogramCubeFractal(int64_t bins) {
  if (bins <= 256) return {16, 16};
  if (bins <= 512) return {16, 32};
  if (bins <= 1024) return {32, 32};
  if (bins <= 2048) return {32, 64};
  if (bins <= 4096) return {64, 64};
  if (bins <= 8192) return {64, 128};
  return {128, 128};
}

}  // namespace

/**
 * @brief Integer histogram [0, bins) using the cube unit.
 *
 * Chooses a balanced cube fractal pair (R, C) from {16, 32, 64, 128} with
 * R * C >= bins (up to 16,384 bins). Each valid element v in [0, bins) is
 * decomposed as high = v / C and low = v % C, encoded on the vector cores as
 * one-hot fp16 matrices A[R, tile] and B[tile, C], and multiplied on the cube
 * cores into an R x C partial count matrix.
 *
 * @param [in] ids 1D NPU tensor of uint8, int16, or int32 with at most
 * INT32_MAX elements. Values outside [0, bins) are ignored.
 * @param [in] bins Number of histogram bins in [1, 16384]. Defaults to 256.
 * @param [in] tile Chunk size along the input; one of 16, 32, 64, or 128.
 * @return at::Tensor 1D int32 tensor of length `bins` on the same NPU device.
 */
at::Tensor run_histogram_cube(const at::Tensor& ids, int64_t bins = 256,
                              int64_t tile = 128) {
  TORCH_CHECK(ids.device().type() == DEVICE_TYPE,
              "pto_histogram_cube: tensor must be on NPU, got ", ids.device());
  const auto dtype = ids.scalar_type();
  TORCH_CHECK(dtype == at::kByte || dtype == at::kShort || dtype == at::kInt,
              "pto_histogram_cube: expected uint8, int16, or int32 input, got ",
              dtype);
  TORCH_CHECK(ids.dim() == 1, "pto_histogram_cube: expected a 1D vector, got ",
              ids.dim(), "D");
  TORCH_CHECK(ids.numel() <= std::numeric_limits<int32_t>::max(),
              "pto_histogram_cube: input length exceeds INT32_MAX");
  TORCH_CHECK(bins >= 1 && bins <= kMaxCubeHistBins,
              "pto_histogram_cube: bins must be in [1, ", kMaxCubeHistBins,
              "], got ", bins);
  TORCH_CHECK(tile == 16 || tile == 32 || tile == 64 || tile == 128,
              "pto_histogram_cube: tile must be 16, 32, 64, or 128, got ",
              tile);

  const c10::DeviceGuard device_guard(ids.device());
  const auto int_options = ids.options().dtype(at::kInt);

  if (ids.numel() == 0) {
    return at::zeros({bins}, int_options);
  }

  const auto [rows, cols] = SelectHistogramCubeFractal(bins);
  const int64_t total_bins = static_cast<int64_t>(rows) * cols;

  const at::Tensor ids_contig = ids.contiguous();
  const uint64_t total_len = static_cast<uint64_t>(ids_contig.numel());
  const uint32_t tile_u32 = static_cast<uint32_t>(tile);
  const uint32_t bins_u32 = static_cast<uint32_t>(bins);
  const uint32_t num_chunks =
      static_cast<uint32_t>((total_len + tile_u32 - 1) / tile_u32);
  const uint32_t num_cores = std::max(1u, GetNumCubeCores());
  const uint32_t block_dim = std::min(num_chunks, num_cores);

  const int64_t ws_elems = static_cast<int64_t>(block_dim) * 2 *
                           static_cast<int64_t>(rows + cols) * tile;
  const at::Tensor ws_base =
      at::empty({ws_elems}, ids.options().dtype(at::kHalf));
  const at::Tensor partials_f32 =
      at::empty({static_cast<int64_t>(block_dim) * total_bins},
                ids.options().dtype(at::kFloat));
  const at::Tensor partials_i32 =
      at::empty({static_cast<int64_t>(block_dim) * total_bins}, int_options);
  const at::Tensor hist_padded = at::empty({total_bins}, int_options);

  uint64_t ffts = 0;
  uint32_t ffts_len = 0;
  const auto rt_status = rtGetC2cCtrlAddr(&ffts, &ffts_len);
  TORCH_CHECK(rt_status == 0 && ffts != 0,
              "pto_histogram_cube: failed to get FFTS control address, error ",
              rt_status);
  void* ffts_addr = reinterpret_cast<void*>(ffts);

  if (dtype == at::kByte) {
    EXEC_KERNEL_CMD(histogram_cube_u8, block_dim, ffts_addr, ids_contig,
                    ws_base, partials_f32, partials_i32, hist_padded, total_len,
                    num_chunks, bins_u32, rows, cols, tile_u32);
  } else if (dtype == at::kShort) {
    EXEC_KERNEL_CMD(histogram_cube_i16, block_dim, ffts_addr, ids_contig,
                    ws_base, partials_f32, partials_i32, hist_padded, total_len,
                    num_chunks, bins_u32, rows, cols, tile_u32);
  } else {
    EXEC_KERNEL_CMD(histogram_cube_i32, block_dim, ffts_addr, ids_contig,
                    ws_base, partials_f32, partials_i32, hist_padded, total_len,
                    num_chunks, bins_u32, rows, cols, tile_u32);
  }

  return hist_padded.narrow(0, 0, bins);
}

}  // namespace pto_isa_ops
