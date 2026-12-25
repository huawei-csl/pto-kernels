/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
All rights reserved.

See LICENSE in the root of the software repository:
https://github.com/huawei-csl/pto-kernels/
for the full License text.
*/

// Row-wise MXFP8 (float8_e4m3fn + UE8M0 block-32 scale) to BF16 dequantization
// on Ascend 950 (A5 / REGISTER_BASE) in pure PTO-ISA (PIPE_V).
// Designed for DeepSeek-V4.1 Engram conditional memory lookup tables and
// general MXFP8 row-wise dequantization (arbitrary rows, cols % 32 == 0).

#include <cstdint>

#include "kernel_utils.h"

using namespace pto;
using namespace kernel_utils;

#if defined(REGISTER_BASE)

namespace {

// 192 blocks of 32 = 6144 elements per chunk (< 255 rows for TROWEXPANDMUL).
// Double-buffered UB layout: 2 * 46080 B + 4 KB shared const/scratch = ~96 KB.
constexpr uint32_t kMaxBlocks = 192;
constexpr uint32_t kMaxChunkCols = kMaxBlocks * 32;  // 6144
constexpr uint32_t kBufStride = 46080;               // 45 KB per ping-pong slot
constexpr uint32_t kOffFp8 = 0;                      // 6144 B
constexpr uint32_t kOffF32 = 6144;                   // 24576 B
constexpr uint32_t kOffScaleRaw = 30720;             // 256 B (192 uint8)
constexpr uint32_t kOffScaleF16 = 30976;             // 512 B (192 half)
constexpr uint32_t kOffScaleI32 = 31488;             // 1024 B (192 int32)
constexpr uint32_t kOffScaleF32 = 32512;             // 1024 B (192 float/i32)
constexpr uint32_t kOffBf16 = 33536;                 // 12288 B (end: 45824)

// Shared loop-invariant constant & scratch buffers (outside ping-pong slots).
constexpr uint32_t kConstMinOff = 92160;  // 1024 B (0x00400000)
constexpr uint32_t kConstNanOff = 93184;  // 1024 B (0x7FC00000)
constexpr uint32_t kScratchMask = 94208;  // 256 B
constexpr uint32_t kScratchTmp = 94464;   // 1024 B

#if defined(__DAV_VEC__)
AICORE inline void decode_ue8m0_vec(uint32_t ub_base, uint32_t sc_load) {
  using TileU8 = Tile<TileType::Vec, uint8_t, 1, kMaxBlocks, BLayout::RowMajor,
                      1, DYNAMIC>;
  using TileF16 =
      Tile<TileType::Vec, half, 1, kMaxBlocks, BLayout::RowMajor, 1, DYNAMIC>;
  using TileI32 = Tile<TileType::Vec, int32_t, 1, kMaxBlocks, BLayout::RowMajor,
                       1, DYNAMIC>;
  using TileTmp =
      Tile<TileType::Vec, uint8_t, 1, 1024, BLayout::RowMajor, 1, 1024>;

  TileU8 t_sc_u8(sc_load);
  TASSIGN(t_sc_u8, ub_base + kOffScaleRaw);
  TileF16 t_sc_f16(sc_load);
  TASSIGN(t_sc_f16, ub_base + kOffScaleF16);
  TileI32 t_sc_i32(sc_load);
  TASSIGN(t_sc_i32, ub_base + kOffScaleI32);
  TileI32 t_bits(sc_load);
  TASSIGN(t_bits, ub_base + kOffScaleF32);
  TileU8 t_mask(sc_load);
  TASSIGN(t_mask, kScratchMask);
  TileI32 t_min(sc_load);
  TASSIGN(t_min, kConstMinOff);
  TileI32 t_nan(sc_load);
  TASSIGN(t_nan, kConstNanOff);
  TileTmp t_tmp;
  TASSIGN(t_tmp, kScratchTmp);

  TCVT(t_sc_f16, t_sc_u8, RoundMode::CAST_NONE);
  TCVT(t_sc_i32, t_sc_f16, RoundMode::CAST_RINT);
  TSHLS(t_bits, t_sc_i32, 23);
  TCMPS(t_mask, t_sc_i32, 0, CmpMode::EQ);
  TSEL(t_bits, t_mask, t_min, t_bits, t_tmp);
  TCMPS(t_mask, t_sc_i32, 255, CmpMode::EQ);
  TSEL(t_bits, t_mask, t_nan, t_bits, t_tmp);
}
#endif

}  // namespace

__global__ AICORE void pto_engram_dequant_kernel(
    __gm__ float8_e4m3_t* rows_gm, __gm__ uint8_t* scales_gm,
    __gm__ bfloat16_t* out_gm, uint32_t num_rows, uint32_t cols,
    uint32_t row_stride, uint32_t scale_stride) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__DAV_VEC__)
  const uint32_t core_id = get_block_idx();
  const uint32_t num_cores = get_block_num();

  using TileFp8 = Tile<TileType::Vec, float8_e4m3_t, 1, kMaxChunkCols,
                       BLayout::RowMajor, 1, DYNAMIC>;
  using TileF32 = Tile<TileType::Vec, float, 1, kMaxChunkCols,
                       BLayout::RowMajor, 1, DYNAMIC>;
  using TileBf16 = Tile<TileType::Vec, bfloat16_t, 1, kMaxChunkCols,
                        BLayout::RowMajor, 1, DYNAMIC>;
  using TileU8 = Tile<TileType::Vec, uint8_t, 1, kMaxBlocks, BLayout::RowMajor,
                      1, DYNAMIC>;
  using TileF16 =
      Tile<TileType::Vec, half, 1, kMaxBlocks, BLayout::RowMajor, 1, DYNAMIC>;
  using TileI32 = Tile<TileType::Vec, int32_t, 1, kMaxBlocks, BLayout::RowMajor,
                       1, DYNAMIC>;
  using TileI32Full = Tile<TileType::Vec, int32_t, 1, kMaxBlocks,
                           BLayout::RowMajor, 1, kMaxBlocks>;
  using TileTmp =
      Tile<TileType::Vec, uint8_t, 1, 1024, BLayout::RowMajor, 1, 1024>;
  using TileF32Blk = Tile<TileType::Vec, float, kMaxBlocks, 32,
                          BLayout::RowMajor, DYNAMIC, 32>;
  using TileScaleCol =
      Tile<TileType::Vec, float, kMaxBlocks, 1, BLayout::ColMajor, DYNAMIC, 1>;
  using GlobalFp8 = GlobalTensor<float8_e4m3_t, Shape<1, 1, 1, 1, DYNAMIC>,
                                 pto::Stride<1, 1, 1, 1, 1>>;
  using GlobalU8 = GlobalTensor<uint8_t, Shape<1, 1, 1, 1, DYNAMIC>,
                                pto::Stride<1, 1, 1, 1, 1>>;
  using GlobalBf16 = GlobalTensor<bfloat16_t, Shape<1, 1, 1, 1, DYNAMIC>,
                                  pto::Stride<1, 1, 1, 1, 1>>;

  // Initialize loop-invariant UE8M0 edge-case bit patterns once on PIPE_V.
  TileI32Full t_min_full;
  TASSIGN(t_min_full, kConstMinOff);
  TEXPANDS(t_min_full, static_cast<int32_t>(0x00400000));
  TileI32Full t_nan_full;
  TASSIGN(t_nan_full, kConstNanOff);
  TEXPANDS(t_nan_full, static_cast<int32_t>(0x7FC00000));

  const uint32_t blocks_per_row = cols / 32u;
  if (row_stride == cols && scale_stride == blocks_per_row) {
    // Contiguous fast path: flatten to 1D blocks of 32, partition evenly across
    // all active AIV cores, and double-buffer large (up to 6144-element) chunks
    // entirely on PIPE_V (zero PIPE_S stalls).
    const uint64_t total_blocks =
        static_cast<uint64_t>(num_rows) * blocks_per_row;
    const uint64_t base_blocks = total_blocks / num_cores;
    const uint64_t rem_blocks = total_blocks % num_cores;
    const uint64_t my_blocks = base_blocks + (core_id < rem_blocks ? 1u : 0u);
    if (my_blocks == 0) return;

    const uint64_t start_block = static_cast<uint64_t>(core_id) * base_blocks +
                                 (core_id < rem_blocks ? core_id : rem_blocks);

    uint64_t blk_done = 0;
    uint32_t slot = 0;
    while (blk_done < my_blocks) {
      uint32_t n_blocks = static_cast<uint32_t>(my_blocks - blk_done);
      if (n_blocks > kMaxBlocks) n_blocks = kMaxBlocks;
      const uint32_t chunk = n_blocks * 32u;
      const uint32_t sc_load = (n_blocks + 31u) & ~31u;
      const uint32_t ub_base = slot * kBufStride;
      const uint32_t ev = slot;
      const uint64_t g_blk = start_block + blk_done;
      const uint64_t g_elem = g_blk * 32u;

      if (blk_done >= 2u * kMaxBlocks) {
        wait_flag(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(ev));
      }

      TileFp8 t_fp8(chunk);
      TASSIGN(t_fp8, ub_base + kOffFp8);
      GlobalFp8 g_fp8(rows_gm + g_elem, Shape<1, 1, 1, 1, DYNAMIC>(chunk),
                      pto::Stride<1, 1, 1, 1, 1>());
      TLOAD(t_fp8, g_fp8);

      TileU8 t_sc(sc_load);
      TASSIGN(t_sc, ub_base + kOffScaleRaw);
      GlobalU8 g_sc(scales_gm + g_blk, Shape<1, 1, 1, 1, DYNAMIC>(sc_load),
                    pto::Stride<1, 1, 1, 1, 1>());
      TLOAD(t_sc, g_sc);
      SetWaitFlag<PIPE_MTE2, PIPE_V>(ev);

      TileF32 t_f32(chunk);
      TASSIGN(t_f32, ub_base + kOffF32);
      TCVT(t_f32, t_fp8, RoundMode::CAST_NONE);

      decode_ue8m0_vec(ub_base, sc_load);

      TileF32Blk t_blk(n_blocks);
      TASSIGN(t_blk, ub_base + kOffF32);
      TileScaleCol t_sc_col(n_blocks);
      TASSIGN(t_sc_col, ub_base + kOffScaleF32);
      TROWEXPANDMUL(t_blk, t_blk, t_sc_col);

      TileBf16 t_bf16(chunk);
      TASSIGN(t_bf16, ub_base + kOffBf16);
      TCVT(t_bf16, t_f32, RoundMode::CAST_RINT);

      SetWaitFlag<PIPE_V, PIPE_MTE3>(ev);
      GlobalBf16 g_out(out_gm + g_elem, Shape<1, 1, 1, 1, DYNAMIC>(chunk),
                       pto::Stride<1, 1, 1, 1, 1>());
      TSTORE(g_out, t_bf16);

      blk_done += n_blocks;
      if (blk_done + kMaxBlocks < my_blocks) {
        set_flag(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(ev));
      }
      slot ^= 1u;
    }
    return;
  }

  // General strided path (e.g. interleaved packed records with row_stride >
  // cols).
  if (core_id >= num_rows) return;

  for (uint32_t r = core_id; r < num_rows; r += num_cores) {
    uint32_t c_done = 0;
    while (c_done < cols) {
      uint32_t chunk = cols - c_done;
      if (chunk > kMaxChunkCols) chunk = kMaxChunkCols;
      const uint32_t n_blocks = chunk / 32u;
      const uint32_t sc_load = (n_blocks + 31u) & ~31u;

      TileFp8 t_fp8(chunk);
      TASSIGN(t_fp8, kOffFp8);
      GlobalFp8 g_fp8(rows_gm + static_cast<uint64_t>(r) * row_stride + c_done,
                      Shape<1, 1, 1, 1, DYNAMIC>(chunk),
                      pto::Stride<1, 1, 1, 1, 1>());
      TLOAD(t_fp8, g_fp8);

      TileU8 t_sc(sc_load);
      TASSIGN(t_sc, kOffScaleRaw);
      GlobalU8 g_sc(
          scales_gm + static_cast<uint64_t>(r) * scale_stride + (c_done / 32u),
          Shape<1, 1, 1, 1, DYNAMIC>(sc_load), pto::Stride<1, 1, 1, 1, 1>());
      TLOAD(t_sc, g_sc);
      SetWaitFlag<PIPE_MTE2, PIPE_V>(0);

      TileF32 t_f32(chunk);
      TASSIGN(t_f32, kOffF32);
      TCVT(t_f32, t_fp8, RoundMode::CAST_NONE);

      decode_ue8m0_vec(0, sc_load);

      TileF32Blk t_blk(n_blocks);
      TASSIGN(t_blk, kOffF32);
      TileScaleCol t_sc_col(n_blocks);
      TASSIGN(t_sc_col, kOffScaleF32);
      TROWEXPANDMUL(t_blk, t_blk, t_sc_col);

      TileBf16 t_bf16(chunk);
      TASSIGN(t_bf16, kOffBf16);
      TCVT(t_bf16, t_f32, RoundMode::CAST_RINT);

      SetWaitFlag<PIPE_V, PIPE_MTE3>(0);
      GlobalBf16 g_out(out_gm + static_cast<uint64_t>(r) * cols + c_done,
                       Shape<1, 1, 1, 1, DYNAMIC>(chunk),
                       pto::Stride<1, 1, 1, 1, 1>());
      TSTORE(g_out, t_bf16);
      SetWaitFlag<PIPE_MTE3, PIPE_MTE2>(0);

      c_done += chunk;
    }
  }
#endif
}

#endif  // defined(REGISTER_BASE)

extern "C" void pto_launch_engram_dequant(uint32_t blockDim, void* stream,
                                          void* rows, void* scales,
                                          void* output, uint32_t num_rows,
                                          uint32_t cols, uint32_t row_stride,
                                          uint32_t scale_stride) {
#if defined(REGISTER_BASE)
  pto_engram_dequant_kernel<<<blockDim, nullptr, stream>>>(
      (__gm__ float8_e4m3_t*)rows, (__gm__ uint8_t*)scales,
      (__gm__ bfloat16_t*)output, num_rows, cols, row_stride, scale_stride);
#else
  (void)blockDim;
  (void)stream;
  (void)rows;
  (void)scales;
  (void)output;
  (void)num_rows;
  (void)cols;
  (void)row_stride;
  (void)scale_stride;
#endif
}
