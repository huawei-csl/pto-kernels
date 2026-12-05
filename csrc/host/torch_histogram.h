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

#include <tuple>
#include <vector>

#include "utils.h"

extern "C" {

void pto_launch_vhistogram_fp16(uint32_t blockDim, void* stream, void* x,
                                void* bounds, void* counts, void* bin_edges,
                                uint32_t total_size, uint32_t num_bins,
                                float hist_min, float hist_max,
                                uint32_t bounds_in_gm);

}  // extern "C"

namespace pto_isa_ops {

namespace {

/// @brief Elements per tile; must match `kTileLen` in kernel_histogram.cpp.
constexpr uint32_t kHistTileLen = 4096;

/// @brief Largest supported bin count; must match `kMaxBins` in the kernel.
constexpr int64_t kHistMaxBins = 256;

/// @brief Slack, in elements, on the two kernel outputs.
///
/// TSTORE moves whole 32-byte blocks, so a store of `n` fp32 values touches up
/// to `n` rounded up to a multiple of 8. The tensors are over-allocated by one
/// block and narrowed before being handed back, so the rounding never writes
/// past an allocation.
constexpr int64_t kHistStoreSlack = 8;

/// @brief Elements the kernel reads from the bounds buffer.
///
/// The `{min, max}` pair is loaded as one 32-byte block rather than as two
/// elements, so the buffer is padded out to a full block.
constexpr int64_t kHistBoundsLen = 16;

}  // namespace

/**
 * @brief Histogram using vector cores; the `torch.histogram` of `x`.
 *
 * Every element of `x` is histogrammed whatever its shape or layout, as
 * `torch.histogram` does. Bin `j` spans `[bin_edges[j], bin_edges[j + 1])`,
 * the last bin is closed on both ends, and elements outside the range are not
 * counted.
 *
 * The histogram spans `range` when it is given and `[min(x), max(x)]`
 * otherwise. The default range is computed on the device and handed to the
 * kernel as a two-element tensor: reading the reduction back to the host would
 * need a blocking synchronization costing far more than the kernel itself.
 *
 * The edges come back from the kernel rather than being reconstructed here:
 * they are the fp32 values it compared against, and on the default path the
 * host does not even know the range they span.
 *
 * Unlike `torch.histogram`, the counts come back as fp32 rather than in the
 * dtype of `x`: fp16 cannot represent counts above 2048 exactly, so it would
 * corrupt the result of any input larger than that.
 *
 * @param [in] x Input data tensor of any shape; only fp16 is supported.
 * @param [in] bins Number of equal-width bins; at most 256.
 * @param [in] range Two values bounding the bins. Defaults to the range of
 * `x`. An empty range, whether given or degenerate, is widened by half a unit
 * on each side, as `torch.histogram` does.
 * @return Pair of the `bins` counts and the `bins + 1` bin edges.
 */
std::tuple<at::Tensor, at::Tensor> run_histogram(
    const at::Tensor& x, int64_t bins,
    c10::optional<std::vector<double>> range = c10::nullopt) {
  TORCH_CHECK(x.device().type() == DEVICE_TYPE,
              "pto_histogram: tensor must be on NPU, got ", x.device());
  TORCH_CHECK(bins > 0, "pto_histogram: bins must be > 0, but got ", bins, ".");
  TORCH_CHECK(bins <= kHistMaxBins, "pto_histogram: bins must be at most ",
              kHistMaxBins, ", but got ", bins, ".");
  TORCH_CHECK(x.scalar_type() == at::kHalf,
              "pto_histogram: only float16 input is supported, but got ",
              x.scalar_type(), ".");
  TORCH_CHECK(!range.has_value() || range->size() == 2,
              "pto_histogram: range must hold exactly two values, but got ",
              range.has_value() ? range->size() : 0, ".");

  const at::Device device = x.options().device();
  const auto float_options =
      at::TensorOptions().dtype(at::kFloat).device(device);

  // `torch.histogram` histograms every element whatever the shape, and the
  // kernel reads its input as a flat row-major buffer, ignoring both strides
  // and the storage offset. `contiguous()` is a no-op when the layout already
  // is one, and the reshape is then a view.
  const at::Tensor x_flat = x.contiguous().reshape({-1});
  const auto total_size = static_cast<uint32_t>(x_flat.numel());
  const auto num_bins = static_cast<uint32_t>(bins);

  // Without caller-supplied bounds the range is a device-side reduction that
  // the kernel reads itself. An empty input has no range to reduce over, and
  // torch falls back to [0, 1].
  const bool bounds_in_gm = !range.has_value() && total_size > 0;
  float hist_min = 0.0F;
  float hist_max = 1.0F;

  if (range.has_value()) {
    hist_min = static_cast<float>((*range)[0]);
    hist_max = static_cast<float>((*range)[1]);
    TORCH_CHECK(hist_min <= hist_max,
                "pto_histogram: range min must not exceed range max, got ",
                hist_min, " > ", hist_max, ".");
    // An empty range would collapse every edge onto one value and make the
    // step zero; torch widens it so that the input lands in the middle bin.
    if (hist_min == hist_max) {
      hist_min -= 0.5F;
      hist_max += 0.5F;
    }
  }

  // An empty input leaves every bin at zero, and there is no tile to hand to a
  // core; the kernel that would have written the edges never runs, so they are
  // interpolated here instead. Nothing was counted, so the handful of ulp
  // between `linspace` and the kernel's own edges cannot matter.
  if (total_size == 0) {
    return {at::zeros({bins}, float_options),
            at::linspace(hist_min, hist_max, bins + 1, float_options)};
  }

  // The kernel rounds both stores up to a whole 32-byte block, so both buffers
  // carry one block of slack that is dropped on the way out.
  at::Tensor counts_padded = at::zeros({bins + kHistStoreSlack}, float_options);
  at::Tensor edges_padded =
      at::empty({bins + 1 + kHistStoreSlack}, float_options);

  // The kernel loads the bounds as one 32-byte block, so the pair is padded
  // out to that length rather than handed over as two elements.
  at::Tensor bounds;
  if (bounds_in_gm) {
    const auto x_minmax = at::aminmax(x_flat);
    bounds = at::constant_pad_nd(
        at::stack({std::get<0>(x_minmax), std::get<1>(x_minmax)}),
        {0, kHistBoundsLen - 2});
  } else {
    bounds = at::zeros({kHistBoundsLen}, x_flat.options());
  }

  const uint32_t num_tiles = (total_size + kHistTileLen - 1) / kHistTileLen;
  uint32_t block_dim = GetNumVectorCores();
  if (num_tiles < block_dim) {
    block_dim = num_tiles;
  }

  // EXEC_KERNEL_CMD binds its arguments by lvalue reference, so every one of
  // them has to be a named variable rather than a temporary.
  const auto bounds_flag = static_cast<uint32_t>(bounds_in_gm);

  EXEC_KERNEL_CMD(vhistogram_fp16, block_dim, x_flat, bounds, counts_padded,
                  edges_padded, total_size, num_bins, hist_min, hist_max,
                  bounds_flag);

  return {counts_padded.narrow(0, 0, bins),
          edges_padded.narrow(0, 0, bins + 1)};
}

}  // namespace pto_isa_ops
