/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
All rights reserved.

See LICENSE in the root of the software repository:
https://github.com/huawei-csl/pto-kernels/
for the full License text.
*/

#include "kernel_utils.h"

using namespace pto;

// Everything below is vector-core code: it issues vector instructions and sets
// the vector mask, neither of which the cube core's compilation pass accepts.
// The kernel entry point is guarded the same way.
#if defined(__DAV_VEC__)

namespace {

/// @brief Elements per input tile. Chosen so that the five full-width UB
/// buffers below (one fp16 input, three fp32 working tiles and the bit mask)
/// fit comfortably in UB alongside the bin accumulators.
constexpr uint32_t kTileLen = 4096;

/// @brief Largest bin count the kernel accepts, and the width of the two
/// small UB tiles that hold the counts and the edges. The host rejects
/// anything larger rather than silently truncating.
constexpr uint32_t kMaxBins = 256;

/// @brief Edges tile width: `kMaxBins + 1` edges rounded up to a 32-byte
/// block, since TSTORE moves whole blocks.
constexpr uint32_t kEdgesCols = 264;

/// @brief Bin counts live in fp32: they are exact up to 2^24, which no single
/// bin can exceed for the input sizes this kernel is launched on, and fp32 is
/// what the host hands back to the caller.
using CountT = float;

/**
 * @brief Widens an unsigned count to fp32.
 *
 * The aicore compiler rejects a direct unsigned-to-float conversion, so every
 * one goes through int32. Nothing converted here -- a bin index, a bin count,
 * a tile length -- comes close to 2^31, so the detour is exact.
 */
AICORE inline float ToFloat(uint32_t value) {
  return static_cast<float>(static_cast<int32_t>(value));
}

using FlatShape = pto::Shape<1, 1, 1, 1, DYNAMIC>;
using FlatStride = pto::Stride<1, 1, 1, 1, 1>;

template <typename T>
using FlatGlobal = pto::GlobalTensor<T, FlatShape, FlatStride>;

/// Input tile, as loaded: fp16, dynamically sized so the last tile of the
/// input can be short.
using InTile =
    Tile<TileType::Vec, half, 1, kTileLen, BLayout::RowMajor, 1, DYNAMIC>;
/// Working tiles, in fp32. The comparisons are carried out here rather than
/// in fp16; see `CountCompare`.
using WorkTile =
    Tile<TileType::Vec, float, 1, kTileLen, BLayout::RowMajor, 1, DYNAMIC>;
/// Static-width counterpart of `WorkTile`, for the buffers whose whole width
/// is written once and then reused (the tile of ones, the reduction scratch).
using FullTile = Tile<TileType::Vec, float, 1, kTileLen>;
/// One bit per element of the input tile, as TCMPS writes it.
using MaskTile = Tile<TileType::Vec, uint8_t, 1, kTileLen / 8>;
/// Single-value destination of TROWSUM; one 32-byte block wide.
using SumTile = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, 1>;
/// Scratch the TSELS scalar is staged through.
using SelScratch = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, 1>;
/// Per-block bin counts, accumulated across this block's tiles.
using CountsTile =
    Tile<TileType::Vec, CountT, 1, kMaxBins, BLayout::RowMajor, 1, DYNAMIC>;
/// The `num_bins + 1` bin edges, written once by block 0.
using EdgesTile =
    Tile<TileType::Vec, float, 1, kEdgesCols, BLayout::RowMajor, 1, DYNAMIC>;
/// The `{min, max}` pair, when the range comes from global memory.
using BoundsTile = Tile<TileType::Vec, half, 1, 16, BLayout::RowMajor, 1, 16>;

// UB layout. Every buffer is laid out by hand at a 32-byte aligned offset;
// nothing overlaps, so no tile has to be re-assigned inside the tile loop.
constexpr uint32_t kUbIn = 0;
constexpr uint32_t kUbF32 = kUbIn + kTileLen * sizeof(half);
constexpr uint32_t kUbOnes = kUbF32 + kTileLen * sizeof(float);
constexpr uint32_t kUbSel = kUbOnes + kTileLen * sizeof(float);
constexpr uint32_t kUbRowTmp = kUbSel + kTileLen * sizeof(float);
constexpr uint32_t kUbMask = kUbRowTmp + kTileLen * sizeof(float);
constexpr uint32_t kUbSum = kUbMask + kTileLen / 8;
constexpr uint32_t kUbSelScratch = kUbSum + 32;
constexpr uint32_t kUbCounts = kUbSelScratch + 32;
constexpr uint32_t kUbEdges = kUbCounts + kMaxBins * sizeof(CountT);
constexpr uint32_t kUbBounds = kUbEdges + kEdgesCols * sizeof(float);

/**
 * @brief Counts the tile elements that compare true against @p edge.
 *
 * The comparison runs in fp32 against the unrounded edge, which is the exact
 * comparison: every fp16 input converts to fp32 without loss, and the edges
 * are fp32 values to begin with. The AscendC implementation this is ported
 * from compares in fp16 instead and flips between `<` and `<=` to undo the
 * rounding of the pivot; widening the input is the same comparison without
 * the correction, and it is why no such correction appears here.
 *
 * The count itself is a select-and-reduce: the mask selects 1.0f where the
 * comparison held and 0.0f elsewhere, and the row sum of that is the count.
 * Summing in fp32 keeps it exact, since a tile holds far fewer than 2^24
 * elements.
 *
 * @param [in] mode Comparison against @p edge; `CmpMode::LT` for a bin edge,
 * `CmpMode::LE` for the closed upper end of the range.
 * @param [in] edge Bin edge, in the fp32 the range is kept in.
 * @param [in] size Number of valid elements in the tile.
 * @return Number of elements of the tile satisfying the comparison.
 */
AICORE inline float CountCompare(CmpMode mode, float edge, uint32_t size) {
  WorkTile x_f32(size);
  WorkTile sel(size);
  MaskTile mask;
  FullTile ones;
  FullTile row_tmp;
  SumTile sum;
  SelScratch sel_scratch;

  TASSIGN(x_f32, kUbF32);
  TASSIGN(sel, kUbSel);
  TASSIGN(mask, kUbMask);
  TASSIGN(ones, kUbOnes);
  TASSIGN(row_tmp, kUbRowTmp);
  TASSIGN(sum, kUbSum);
  TASSIGN(sel_scratch, kUbSelScratch);

  TCMPS(mask, x_f32, edge, mode);
  kernel_utils::PipeBarrierVec();

  // `ones` is the tile selected from where the mask holds; 0.0f fills the
  // rest, so the row sum below counts exactly the elements that compared
  // true.
  TSELS(sel, mask, ones, sel_scratch, 0.0f);
  kernel_utils::PipeBarrierVec();

  TROWSUM(sum, sel, row_tmp);

  // GetValue is a scalar read of what the vector pipe just reduced.
  kernel_utils::SetWaitFlag<PIPE_V, PIPE_S>(0);
  return sum.GetValue(0);
}

/**
 * @brief Writes out the `num_bins + 1` edges that bound the bins.
 *
 * The expressions are the ones the counting loop compares against, so the
 * edges reported are exactly the ones the counts were decided by, down to the
 * last bit of the fp32 rounding. The lowest edge is `hist_min` itself rather
 * than `hist_max - num_bins * step`, which the rounding of `step` would place
 * a hair to either side of it.
 */
AICORE inline void WriteBinEdges(__gm__ float* bin_edges, uint32_t num_bins,
                                 float hist_min, float hist_max) {
  const float step = (hist_max - hist_min) / ToFloat(num_bins);

  EdgesTile edges(num_bins + 1);
  TASSIGN(edges, kUbEdges);

  edges.SetValue(0, hist_min);
  for (uint32_t i = 1; i <= num_bins; i++) {
    edges.SetValue(i, hist_max - ToFloat(num_bins - i) * step);
  }

  FlatGlobal<float> edges_global(bin_edges,
                                 {static_cast<int32_t>(num_bins + 1)});

  // The stores above run on the scalar pipe and the copy below on MTE3.
  kernel_utils::SetWaitFlag<PIPE_S, PIPE_MTE3>(0);
  TSTORE(edges_global, edges);
}

/**
 * @brief Reads the histogram range from global memory.
 *
 * On the default path the range spans the input, so it is a reduction over
 * `x` that the host leaves on the device: reading it back would cost a
 * blocking device-to-host synchronization far larger than this kernel. Every
 * block loads the same two values, which land in L2 after the first touch.
 *
 * A constant input spans an empty range, which would make the step zero and
 * every edge equal. `torch.histogram` widens such a range to
 * `[min - 0.5, max + 0.5]`, and only the kernel can apply that on this path:
 * the host never reads the reduction back, so it cannot tell that the range
 * degenerated.
 */
AICORE inline void LoadBounds(__gm__ half* bounds, float* hist_min,
                              float* hist_max) {
  BoundsTile bounds_tile;
  TASSIGN(bounds_tile, kUbBounds);

  FlatGlobal<half> bounds_global(bounds, {16});
  TLOAD(bounds_tile, bounds_global);
  kernel_utils::SetWaitFlag<PIPE_MTE2, PIPE_S>(0);

  float lo = static_cast<float>(bounds_tile.GetValue(0));
  float hi = static_cast<float>(bounds_tile.GetValue(1));
  if (lo == hi) {
    lo -= 0.5F;
    hi += 0.5F;
  }
  *hist_min = lo;
  *hist_max = hi;
}

/**
 * @brief Accumulates one tile's counts into @p counts.
 *
 * Walks the edges downwards from the top of the range, exactly as the AscendC
 * implementation does: each probe counts the elements below one edge, and the
 * difference against the previous probe is the population of the bin between
 * them. Bin `j` therefore spans `[edges[j], edges[j + 1])` and the last bin is
 * closed on both ends.
 *
 * @param [in] bounds_in_gm Whether the range came from the input's own
 * min/max. Nothing can then fall outside it, so neither out-of-range count has
 * to be computed.
 */
AICORE inline void ProcessTile(CountsTile& counts, uint32_t size,
                               uint32_t num_bins, float hist_min,
                               float hist_max, bool bounds_in_gm) {
  const float step = (hist_max - hist_min) / ToFloat(num_bins);

  // Elements outside the range are dropped rather than folded into the end
  // bins, as `torch.histogram` does. The upper end is closed, so an element
  // equal to the largest edge still belongs to the last bin.
  float current =
      bounds_in_gm ? ToFloat(size) : CountCompare(CmpMode::LE, hist_max, size);

  for (uint32_t i = 1; i < num_bins; i++) {
    const float below =
        CountCompare(CmpMode::LT, hist_max - ToFloat(i) * step, size);
    const uint32_t bin = num_bins - i;
    counts.SetValue(bin, counts.GetValue(bin) + (current - below));
    current = below;
  }

  // The lowest two edges are the only pair not derived from one another, so
  // they are also the only pair that can come out of order: a range much
  // narrower than one fp32 ulp of its own magnitude leaves `step` below the
  // rounding granularity, and `hist_max - (num_bins - 1) * step` can then land
  // just under `hist_min`. The count between them is meaningless at that
  // point, but it must not be negative.
  const float below_range =
      bounds_in_gm ? 0.0F : CountCompare(CmpMode::LT, hist_min, size);
  const float first_bin = current - below_range;
  counts.SetValue(0, counts.GetValue(0) + (first_bin > 0.0F ? first_bin : 0));
}

}  // namespace

/**
 * @brief Histogram of a flat fp16 buffer; the counts of `torch.histogram`.
 *
 * The input is read as a flat buffer, so the shape of the tensor it came from
 * is irrelevant: `torch.histogram` histograms every element regardless of
 * layout, and the host hands over a contiguous, flattened view.
 *
 * Each block accumulates the counts of the tiles assigned to it and adds them
 * into the zeroed output atomically, so the blocks need no barrier between
 * them. The kernel also writes out the edges it binned against: they are the
 * second half of what `torch.histogram` returns, and on the default path the
 * host cannot derive them, since the range is a device-side reduction it never
 * reads back.
 *
 * @param [in] x Input vector.
 * @param [in] bounds `{min, max}` pair in global memory, read only when
 * @p bounds_in_gm is set; may be null otherwise.
 * @param [out] counts The `num_bins` counts, accumulated atomically.
 * @param [out] bin_edges The `num_bins + 1` edges, written by block 0.
 * @param [in] total_size Number of elements of @p x.
 * @param [in] num_bins Number of equal-width bins; at most `kMaxBins`.
 * @param [in] hist_min Lower end of the range. Ignored if @p bounds_in_gm.
 * @param [in] hist_max Upper end of the range. Ignored if @p bounds_in_gm.
 * @param [in] bounds_in_gm Whether to take the range from @p bounds instead.
 */
AICORE void runHistogram(__gm__ half* x, __gm__ half* bounds,
                         __gm__ float* counts, __gm__ float* bin_edges,
                         uint32_t total_size, uint32_t num_bins, float hist_min,
                         float hist_max, uint32_t bounds_in_gm) {
  set_mask_norm();
  set_vector_mask(-1, -1);

  const bool from_gm = bounds_in_gm != 0;
  if (from_gm) {
    LoadBounds(bounds, &hist_min, &hist_max);
  }

  const uint32_t num_aiv_cores = get_block_num();
  const uint32_t aiv_core_id = get_block_idx();

  // Every block holds the same range and would compute the same edges, so one
  // of them writes them out and the rest stay off that buffer.
  if (aiv_core_id == 0) {
    WriteBinEdges(bin_edges, num_bins, hist_min, hist_max);
  }

  CountsTile counts_tile(num_bins);
  TASSIGN(counts_tile, kUbCounts);
  for (uint32_t i = 0; i < num_bins; i++) {
    counts_tile.SetValue(i, 0.0F);
  }

  // The tile of ones that `CountCompare` selects from. Written once; every
  // probe of every tile reads it.
  FullTile ones;
  TASSIGN(ones, kUbOnes);
  TEXPANDS(ones, 1.0F);
  kernel_utils::PipeBarrierVec();

  const uint32_t num_tiles = kernel_utils::CeilDiv(total_size, kTileLen);
  const uint32_t tiles_per_block =
      kernel_utils::CeilDiv(num_tiles, num_aiv_cores);
  const uint32_t block_begin = aiv_core_id * kTileLen * tiles_per_block;
  const uint32_t block_end =
      min(block_begin + kTileLen * tiles_per_block, total_size);

  for (uint32_t offset = block_begin; offset < block_end; offset += kTileLen) {
    const uint32_t size = min(kTileLen, block_end - offset);

    FlatGlobal<half> x_global(x + offset, {static_cast<int32_t>(size)});
    InTile x_tile(size);
    WorkTile x_f32(size);
    TASSIGN(x_tile, kUbIn);
    TASSIGN(x_f32, kUbF32);

    TLOAD(x_tile, x_global);
    kernel_utils::SetWaitFlag<PIPE_MTE2, PIPE_V>(0);

    // Widening once per tile is what makes every comparison below exact; see
    // `CountCompare`.
    TCVT(x_f32, x_tile, RoundMode::CAST_NONE);
    kernel_utils::PipeBarrierVec();

    ProcessTile(counts_tile, size, num_bins, hist_min, hist_max, from_gm);
  }

  // The accumulation above is scalar; the store below runs on MTE3.
  kernel_utils::SetWaitFlag<PIPE_S, PIPE_MTE3>(0);

  FlatGlobal<float> counts_global(counts, {static_cast<int32_t>(num_bins)});
  TSTORE<CountsTile, FlatGlobal<float>, AtomicType::AtomicAdd>(counts_global,
                                                               counts_tile);
}

#endif  // __DAV_VEC__

extern "C" __global__ AICORE void vhistogram_fp16(
    GM_ADDR x, GM_ADDR bounds, GM_ADDR counts, GM_ADDR bin_edges,
    uint32_t total_size, uint32_t num_bins, float hist_min, float hist_max,
    uint32_t bounds_in_gm) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__DAV_VEC__)
  runHistogram((__gm__ half*)x, (__gm__ half*)bounds, (__gm__ float*)counts,
               (__gm__ float*)bin_edges, total_size, num_bins, hist_min,
               hist_max, bounds_in_gm);
#else
  (void)x;
  (void)bounds;
  (void)counts;
  (void)bin_edges;
  (void)total_size;
  (void)num_bins;
  (void)hist_min;
  (void)hist_max;
  (void)bounds_in_gm;
#endif
}

// Host-callable launch shim: the `<<<>>>` syntax is only understood by the
// kernel compiler, so the launch lives here rather than in the host wrappers
// under csrc/host/.
extern "C" void pto_launch_vhistogram_fp16(uint32_t blockDim, void* stream,
                                           void* x, void* bounds, void* counts,
                                           void* bin_edges, uint32_t total_size,
                                           uint32_t num_bins, float hist_min,
                                           float hist_max,
                                           uint32_t bounds_in_gm) {
  vhistogram_fp16<<<blockDim, nullptr, stream>>>(
      (GM_ADDR)x, (GM_ADDR)bounds, (GM_ADDR)counts, (GM_ADDR)bin_edges,
      total_size, num_bins, hist_min, hist_max, bounds_in_gm);
}
