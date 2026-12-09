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
#include <cmath>
#include <limits>
#include <tuple>
#include <utility>
#include <vector>

#include "utils.h"

extern "C" int32_t rtGetC2cCtrlAddr(uint64_t* addr, uint32_t* len);

extern "C" {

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

// Count already assigned bin IDs. The cube kernel ignores IDs outside
// [0, bins) and accumulates its partial counts in int32.
at::Tensor CountHistogramCubeIds(const at::Tensor& ids, int64_t bins,
                                 int64_t tile) {
  const auto int_options = ids.options().dtype(at::kInt);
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

  EXEC_KERNEL_CMD(histogram_cube_i32, block_dim, ffts_addr, ids_contig, ws_base,
                  partials_f32, partials_i32, hist_padded, total_len,
                  num_chunks, bins_u32, rows, cols, tile_u32);

  return hist_padded.narrow(0, 0, bins);
}

}  // namespace

// Equal-width histogram over all elements, with counts and edges in the input
// dtype.
std::tuple<at::Tensor, at::Tensor> run_histogram_cube(
    const at::Tensor& x, int64_t bins, c10::optional<std::vector<double>> range,
    int64_t tile) {
  TORCH_CHECK(x.device().type() == DEVICE_TYPE,
              "pto_histogram_cube: tensor must be on NPU, got ", x.device());
  const auto dtype = x.scalar_type();
  TORCH_CHECK(dtype == at::kHalf || dtype == at::kFloat,
              "pto_histogram_cube: expected float16 or float32 input, got ",
              dtype);
  TORCH_CHECK(x.numel() <= std::numeric_limits<int32_t>::max(),
              "pto_histogram_cube: input length exceeds INT32_MAX");
  TORCH_CHECK(bins >= 1 && bins <= kMaxCubeHistBins,
              "pto_histogram_cube: bins must be in [1, ", kMaxCubeHistBins,
              "], got ", bins);
  TORCH_CHECK(tile == 16 || tile == 32 || tile == 64 || tile == 128,
              "pto_histogram_cube: tile must be 16, 32, 64, or 128, got ",
              tile);

  const c10::DeviceGuard device_guard(x.device());
  const auto options = x.options();
  float lo = 0.0f, hi = 1.0f;
  if (range.has_value()) {
    TORCH_CHECK(range->size() == 2,
                "pto_histogram_cube: range must hold exactly two values");
    lo = (*range)[0];
    hi = (*range)[1];
  } else if (x.numel() > 0) {
    const auto [minimum, maximum] = at::aminmax(x);
    const auto bounds = at::stack({minimum, maximum}).to(at::kFloat).cpu();
    lo = bounds.const_data_ptr<float>()[0];
    hi = bounds.const_data_ptr<float>()[1];
  }
  TORCH_CHECK(std::isfinite(lo) && std::isfinite(hi),
              "pto_histogram_cube: histogram range must be finite");
  TORCH_CHECK(lo <= hi,
              "pto_histogram_cube: range min must not exceed range max");
  if (lo == hi) {
    lo -= 0.5f;
    hi += 0.5f;
  }
  // Use the same linspace rounding as the CPU torch.histogram reference.
  // Generate in fp32 first so fp16 cannot round the interpolation indices.
  auto edges =
      at::linspace(lo, hi, bins + 1, at::TensorOptions().dtype(at::kFloat))
          .to(options);
  if (x.numel() == 0) {
    return {at::zeros({bins}, options), edges};
  }

  const auto values = x.reshape({-1}).to(at::kFloat).contiguous();
  const auto boundaries = edges.to(at::kFloat);
  auto ids = at::bucketize(values, boundaries, true, true).sub_(1);
  // The fp32 equal-width torch.histogram overload refines a linear estimate
  // by searching only the neighboring edges. A global upper_bound agrees
  // unless rounding collapses multiple edges onto a single fp32 value.
  const float span = hi - lo;
  const float resolution = std::max(std::abs(lo), std::abs(hi)) *
                           std::numeric_limits<float>::epsilon();
  if (dtype == at::kFloat && span > 0 && span / bins <= resolution) {
    auto estimate = ((values - lo) / span * bins).clamp(0, bins).to(at::kInt);
    estimate.clamp_(0, bins);
    ids = at::clamp(ids, estimate - 2, estimate + 1);
  }
  ids.clamp_(0, bins - 1);
  ids.masked_fill_(~((values >= boundaries[0]) & (values <= boundaries[bins])),
                   -1);
  return {CountHistogramCubeIds(ids, bins, tile).to(dtype), edges};
}

}  // namespace pto_isa_ops
