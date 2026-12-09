/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
All rights reserved.

See LICENSE in the root of the software repository:
https://github.com/huawei-csl/pto-kernels/
for the full License text.
*/

// Ascend 950PR (A5 / dav-c310-vec) 100% PTO-ISA vectorized kernels for MACaQ
// (diagonal + block-Hadamard) and GGML block-quantized formats:
//   Trunk:   Q8_0 (34B/32), Q6_K (210B/256), IQ4_NL (18B/32)
//   Experts: IQ3_XXS (98B/256), IQ2_XXS (66B/256)
//   (+ MXFP4 handled natively on A5 Cube via mxfp4_routed / fp4.py)
//
// V2: Fully vectorized on PIPE_V (256B/cycle):
//   - Stockham auto-sort FWHT on PIPE_V (TDEINTERLEAVE + TADD + TSUB + TCONCAT)
//   - Vectorized TGATHER + bit-unpack + TCVT + TROWEXPANDMUL + TMULA decoders
//     processing up to 1024 values per vector pass, with zero scalar inner
//     loops.

#include <cstdint>

#include "kernel_utils.h"

using namespace pto;

#if defined(REGISTER_BASE)

struct FormatQ8_0;
struct FormatIQ4_NL;
struct FormatQ6_K;
struct FormatIQ3_XXS;
struct FormatIQ2_XXS;

#if defined(__DAV_VEC__)

#define SYNC_PIPE(A, B)         \
  do {                          \
    set_flag(A, B, EVENT_ID0);  \
    wait_flag(A, B, EVENT_ID0); \
  } while (0)

constexpr uint32_t kNumCores = 56;
constexpr uint32_t kMaxK = 16384;
constexpr uint32_t kMaxRowBytes = 20480;  // >= (16384/32)*34 + 64 = 17472
constexpr uint32_t kChunkMax256 = 4;  // process up to 4*256 = 1024 vals/pass
constexpr uint32_t kChunkMaxVals = 1024;

// UB layout (total < 252 KB < 256 KB A5 AIV UB)
constexpr uint32_t kUbX = 0;       // 64 KB (up to 16384 float)
constexpr uint32_t kUbW0 = 65536;  // 20 KB
constexpr uint32_t kUbW1 = 86016;  // 20 KB
constexpr uint32_t kUbAcc =
    106496;  // 32 KB (8 x 1024 float for 8-row batched TROWSUM)
constexpr uint32_t kUbDec = 139264;  // 4 KB (1024 float)
constexpr uint32_t kUbOut = 143360;  // 4 KB (1024 float)
constexpr uint32_t kUbLut = 147456;  // 4 KB (LUT + ksigns_u64)
constexpr uint32_t kUbTmp = 151552;  // 64 B (dummy tmp for TGATHER)
constexpr uint32_t kUbScratch =
    151616;  // ~104 KB (decoder tables & temps; FWHT uses kUbAcc for 148 KB)

// ---------------------------------------------------------------------------
// 1. Vectorized Stockham FWHT on PIPE_V (B in {32, 64, 128, 256})
//    Zero scalar butterflies: log2(B) stages of TDEINTERLEAVE + TADD + TSUB.
// ---------------------------------------------------------------------------
template <uint32_t kBlockSize, uint32_t kStages>
__aicore__ inline void fwht_vec_ub_impl(uint32_t ub_x_off, uint32_t ub_work_off,
                                        uint32_t num_blocks, float inv_sqrt_b) {
  constexpr uint32_t kHalf = kBlockSize / 2;
  constexpr uint32_t kMaxBlocks = kMaxK / kBlockSize;
  using TileFull = Tile<TileType::Vec, float, kMaxBlocks, kBlockSize,
                        BLayout::RowMajor, DYNAMIC, kBlockSize>;
  using TileHalf = Tile<TileType::Vec, float, kMaxBlocks, kHalf,
                        BLayout::RowMajor, DYNAMIC, kHalf>;

  uint32_t half_bytes = ((num_blocks * kHalf * sizeof(float) + 31u) & ~31u);
  TileFull t_x(num_blocks);
  TileHalf t_left(num_blocks);
  TileHalf t_right(num_blocks);
  TileHalf t_even(num_blocks);
  TileHalf t_odd(num_blocks);

  TASSIGN(t_x, ub_x_off);
  TASSIGN(t_left, ub_work_off);
  TASSIGN(t_right, ub_work_off + half_bytes);
  TASSIGN(t_even, ub_work_off + 2 * half_bytes);
  TASSIGN(t_odd, ub_work_off + 3 * half_bytes);

  // Stage 0: split x[num_blocks, B] -> even/odd [num_blocks, B/2]
  TDEINTERLEAVE(t_odd, t_even, t_x);
  TADD(t_left, t_even, t_odd);
  TSUB(t_right, t_even, t_odd);

  // Stages 1 .. log2(B)-1
  for (uint32_t s = 1; s < kStages; ++s) {
    TDEINTERLEAVE(t_odd, t_even, t_right, t_left);
    TADD(t_left, t_even, t_odd);
    TSUB(t_right, t_even, t_odd);
  }

  TMULS(t_left, t_left, inv_sqrt_b);
  TMULS(t_right, t_right, inv_sqrt_b);
  TCONCAT(t_x, t_left, t_right);
}

__aicore__ inline void fwht_vec_ub(uint32_t ub_x_off, uint32_t ub_work_off,
                                   uint32_t k, uint32_t block_size) {
  if (block_size == 32) {
    fwht_vec_ub_impl<32, 5>(ub_x_off, ub_work_off, k / 32, 0.1767766952966369f);
  } else if (block_size == 64) {
    fwht_vec_ub_impl<64, 6>(ub_x_off, ub_work_off, k / 64, 0.125f);
  } else if (block_size == 128) {
    fwht_vec_ub_impl<128, 7>(ub_x_off, ub_work_off, k / 128,
                             0.08838834764831845f);
  } else if (block_size == 256) {
    fwht_vec_ub_impl<256, 8>(ub_x_off, ub_work_off, k / 256, 0.0625f);
  }
}

// ---------------------------------------------------------------------------
// 2. Standalone MACaQ (diag + block-Hadamard) kernel on 56 AIV cores
// ---------------------------------------------------------------------------
#endif

template <bool kIsBf16>
__global__ AICORE void pto_macaq_hadamard_kernel(__gm__ void* x_gm,
                                                 __gm__ float* diag_gm,
                                                 __gm__ void* out_gm,
                                                 uint32_t m, uint32_t k,
                                                 uint32_t block_size) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__DAV_VEC__)

  uint32_t core = get_block_idx();
  uint32_t rows_per = (m + kNumCores - 1) / kNumCores;
  uint32_t r0 = core * rows_per;
  if (r0 >= m) return;
  uint32_t r1 = r0 + rows_per;
  if (r1 > m) r1 = m;

  using TileF32 =
      Tile<TileType::Vec, float, 1, kMaxK, BLayout::RowMajor, 1, DYNAMIC>;
  using TileBF16 =
      Tile<TileType::Vec, bfloat16_t, 1, kMaxK, BLayout::RowMajor, 1, DYNAMIC>;
  using GlobalF32 = GlobalTensor<float, Shape<1, 1, 1, 1, DYNAMIC>,
                                 pto::Stride<1, 1, 1, 1, 1>>;
  using GlobalBF16 = GlobalTensor<bfloat16_t, Shape<1, 1, 1, 1, DYNAMIC>,
                                  pto::Stride<1, 1, 1, 1, 1>>;

  constexpr uint32_t kHadaX = 0;          // 64 KB
  constexpr uint32_t kHadaDiag = 65536;   // 64 KB (or 32 KB bf16)
  constexpr uint32_t kHadaWork = 131072;  // 128 KB for FWHT (up to K=16384)
  constexpr uint32_t kHadaBf = 131072;    // reuse work area for bf16 load/store

  TileF32 t_x(k);
  TASSIGN(t_x, kHadaX);
  TileF32 t_d(k);
  TASSIGN(t_d, kHadaDiag);

  if (diag_gm != nullptr) {
    GlobalF32 g_d(diag_gm, Shape<1, 1, 1, 1, DYNAMIC>(k),
                  pto::Stride<1, 1, 1, 1, 1>());
    TLOAD(t_d, g_d);
    SYNC_PIPE(PIPE_MTE2, PIPE_V);
  }

  for (uint32_t r = r0; r < r1; ++r) {
    if constexpr (kIsBf16) {
      TileBF16 t_bf(k);
      TASSIGN(t_bf, kHadaBf);
      GlobalBF16 g_x(reinterpret_cast<__gm__ bfloat16_t*>(x_gm) +
                         static_cast<uint64_t>(r) * k,
                     Shape<1, 1, 1, 1, DYNAMIC>(k),
                     pto::Stride<1, 1, 1, 1, 1>());
      TLOAD(t_bf, g_x);
      SYNC_PIPE(PIPE_MTE2, PIPE_V);
      TCVT(t_x, t_bf, RoundMode::CAST_NONE);
    } else {
      GlobalF32 g_x(
          reinterpret_cast<__gm__ float*>(x_gm) + static_cast<uint64_t>(r) * k,
          Shape<1, 1, 1, 1, DYNAMIC>(k), pto::Stride<1, 1, 1, 1, 1>());
      TLOAD(t_x, g_x);
      SYNC_PIPE(PIPE_MTE2, PIPE_V);
    }

    if (diag_gm != nullptr) {
      TMUL(t_x, t_x, t_d);
    }
    if (block_size >= 32) {
      fwht_vec_ub(kHadaX, kHadaWork, k, block_size);
    }

    if constexpr (kIsBf16) {
      TileBF16 t_bf(k);
      TASSIGN(t_bf, kHadaBf);
      TCVT(t_bf, t_x, RoundMode::CAST_RINT);
      SYNC_PIPE(PIPE_V, PIPE_MTE3);
      GlobalBF16 g_o(reinterpret_cast<__gm__ bfloat16_t*>(out_gm) +
                         static_cast<uint64_t>(r) * k,
                     Shape<1, 1, 1, 1, DYNAMIC>(k),
                     pto::Stride<1, 1, 1, 1, 1>());
      TSTORE(g_o, t_bf);
      SYNC_PIPE(PIPE_MTE3, PIPE_MTE2);
    } else {
      SYNC_PIPE(PIPE_V, PIPE_MTE3);
      GlobalF32 g_o(reinterpret_cast<__gm__ float*>(out_gm) +
                        static_cast<uint64_t>(r) * k,
                    Shape<1, 1, 1, 1, DYNAMIC>(k),
                    pto::Stride<1, 1, 1, 1, 1>());
      TSTORE(g_o, t_x);
      SYNC_PIPE(PIPE_MTE3, PIPE_MTE2);
    }
  }

#endif
}

#if defined(__DAV_VEC__)

// ---------------------------------------------------------------------------
// 3. Vectorized PIPE_V Format Decoders (up to 1024 values per call)
//    All 5 formats share the exact same interface:
//      init_tables(lut_gm, ksigns_gm)  — once at kernel start
//      decode_chunks(ub_w_off, chunk_byte_off, num_256, ub_dec_off) — pure
//      PIPE_V
// ---------------------------------------------------------------------------

// Helper: expand 128-entry KSIGNS uint8_t bitmask into 128 uint64_t entries,
// where each uint64_t packs 8 int8_t values (+1 or -1) in little-endian order.
__aicore__ inline void init_ksigns_u64(__ubuf__ uint64_t* dst_u64,
                                       __gm__ uint8_t* ksigns_gm) {
  // Load 128 bytes via TLOAD into temp, then expand once at kernel start (128
  // iters).
  using Tile128 =
      Tile<TileType::Vec, uint8_t, 1, 128, BLayout::RowMajor, 1, 128>;
  using Global128 =
      GlobalTensor<uint8_t, Shape<1, 1, 1, 1, 128>, pto::Stride<1, 1, 1, 1, 1>>;
  Tile128 t_ks;
  TASSIGN(t_ks, kUbScratch);
  Global128 g_ks(ksigns_gm);
  TLOAD(t_ks, g_ks);
  SYNC_PIPE(PIPE_MTE2, PIPE_S);
  __ubuf__ uint8_t* src = reinterpret_cast<__ubuf__ uint8_t*>(kUbScratch);
  __ubuf__ int8_t* dst_i8 = reinterpret_cast<__ubuf__ int8_t*>(dst_u64);
  for (uint32_t i = 0; i < 128; ++i) {
    uint8_t bits = src[i];
    for (uint32_t b = 0; b < 8; ++b) {
      dst_i8[i * 8 + b] =
          ((bits >> b) & 1u) ? static_cast<int8_t>(-1) : static_cast<int8_t>(1);
    }
  }
  SYNC_PIPE(PIPE_S, PIPE_V);
}

// ---- Q8_0: 32 vals/block, 34 B/block = 272 B / 256 vals ----
struct FormatQ8_0 {
  static constexpr uint32_t kBytesPer256 = 272;
  // Scratch UB offsets (starting at kUbScratch = 122944)
  static constexpr uint32_t kIdxQsBase = kUbScratch;  // 1024 B (32x16 u16)
  static constexpr uint32_t kIdxDBase = kUbScratch + 2048;  // 64 B (32 u16)
  static constexpr uint32_t kIdxQsCur = kUbScratch + 2112;  // 2048 B
  static constexpr uint32_t kIdxDCur = kUbScratch + 4160;   // 64 B
  static constexpr uint32_t kQsI8 = kUbScratch + 4224;      // 1024 B (32x32 i8)
  static constexpr uint32_t kQsF16 = kUbScratch + 5248;  // 2048 B (32x32 f16)
  static constexpr uint32_t kDF16 = kUbScratch + 7296;   // 64 B (32 f16)
  static constexpr uint32_t kDF32 = kUbScratch + 7360;   // 128 B (32 f32)

  __aicore__ static inline void init_tables(__gm__ uint8_t*, __gm__ uint8_t*) {
    __ubuf__ uint16_t* iqs = reinterpret_cast<__ubuf__ uint16_t*>(kIdxQsBase);
    __ubuf__ uint16_t* id = reinterpret_cast<__ubuf__ uint16_t*>(kIdxDBase);
    for (uint32_t b = 0; b < 32; ++b) {
      id[b] = static_cast<uint16_t>(b * 17u);
      for (uint32_t j = 0; j < 16; ++j) {
        iqs[b * 16 + j] = static_cast<uint16_t>(b * 17u + 1u + j);
      }
    }
    SYNC_PIPE(PIPE_S, PIPE_V);
  }

  __aicore__ static inline void decode_chunks(uint32_t ub_w_off,
                                              uint32_t chunk_byte_off,
                                              uint32_t num_256,
                                              uint32_t ub_dec_off) {
    uint32_t nb = num_256 * 8u;  // 8..32 blocks of 32
    uint32_t nval = nb * 32u;    // 256..1024 values
    uint32_t nhw = nb * 16u;     // 128..512 halfwords
    using TileW_U16 = Tile<TileType::Vec, uint16_t, 1, kMaxRowBytes / 2,
                           BLayout::RowMajor, 1, kMaxRowBytes / 2>;
    using TileW_F16 = Tile<TileType::Vec, half, 1, kMaxRowBytes / 2,
                           BLayout::RowMajor, 1, kMaxRowBytes / 2>;
    using TileIdxQs =
        Tile<TileType::Vec, uint16_t, 1, 512, BLayout::RowMajor, 1, DYNAMIC>;
    using TileIdxD =
        Tile<TileType::Vec, uint16_t, 1, 32, BLayout::RowMajor, 1, DYNAMIC>;
    using TileQsU16 =
        Tile<TileType::Vec, uint16_t, 1, 512, BLayout::RowMajor, 1, DYNAMIC>;
    using TileQsI8 =
        Tile<TileType::Vec, int8_t, 1, 1024, BLayout::RowMajor, 1, DYNAMIC>;
    using TileQsF16 =
        Tile<TileType::Vec, half, 1, 1024, BLayout::RowMajor, 1, DYNAMIC>;
    using TileWF32_1 =
        Tile<TileType::Vec, float, 1, 1024, BLayout::RowMajor, 1, DYNAMIC>;
    using TileWF32 =
        Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, DYNAMIC, 32>;
    using TileDF16 =
        Tile<TileType::Vec, half, 1, 32, BLayout::RowMajor, 1, DYNAMIC>;
    using TileDF32 =
        Tile<TileType::Vec, float, 1, 32, BLayout::RowMajor, 1, DYNAMIC>;
    using TileDCol =
        Tile<TileType::Vec, float, 32, 1, BLayout::ColMajor, DYNAMIC, 1>;
    using TileTmp =
        Tile<TileType::Vec, uint8_t, 1, 32, BLayout::RowMajor, 1, 32>;

    TileW_U16 t_wu16;
    TASSIGN(t_wu16, ub_w_off);
    TileW_F16 t_wf16;
    TASSIGN(t_wf16, ub_w_off);
    TileIdxQs t_iqs_b(nhw);
    TASSIGN(t_iqs_b, kIdxQsBase);
    TileIdxQs t_iqs_c(nhw);
    TASSIGN(t_iqs_c, kIdxQsCur);
    TileIdxD t_id_b(nb);
    TASSIGN(t_id_b, kIdxDBase);
    TileIdxD t_id_c(nb);
    TASSIGN(t_id_c, kIdxDCur);
    TileQsU16 t_qu16(nhw);
    TASSIGN(t_qu16, kQsI8);
    TileQsI8 t_qi8(nval);
    TASSIGN(t_qi8, kQsI8);
    TileQsF16 t_qf16(nval);
    TASSIGN(t_qf16, kQsF16);
    TileWF32_1 t_wf32_1(nval);
    TASSIGN(t_wf32_1, ub_dec_off);
    TileWF32 t_wf32(nb);
    TASSIGN(t_wf32, ub_dec_off);
    TileDF16 t_df16(nb);
    TASSIGN(t_df16, kDF16);
    TileDF32 t_df32(nb);
    TASSIGN(t_df32, kDF32);
    TileDCol t_dcol(nb);
    TASSIGN(t_dcol, kDF32);
    TileTmp t_tmp;
    TASSIGN(t_tmp, kUbTmp);

    TADDS(t_iqs_c, t_iqs_b, static_cast<uint16_t>(chunk_byte_off >> 1));
    TGATHER(t_qu16, t_wu16, t_iqs_c, t_tmp);
    TCVT(t_qf16, t_qi8, RoundMode::CAST_NONE);
    TCVT(t_wf32_1, t_qf16, RoundMode::CAST_NONE);

    TADDS(t_id_c, t_id_b, static_cast<uint16_t>(chunk_byte_off >> 1));
    TGATHER(t_df16, t_wf16, t_id_c, t_tmp);
    TCVT(t_df32, t_df16, RoundMode::CAST_NONE);
    TROWEXPANDMUL(t_wf32, t_wf32, t_dcol);
  }
};

// ---- IQ4_NL: 32 vals/block, 18 B/block = 144 B / 256 vals ----
struct FormatIQ4_NL {
  static constexpr uint32_t kBytesPer256 = 144;
  static constexpr uint32_t kIdxQBase = kUbScratch;  // 1024 B (32x16 u16)
  static constexpr uint32_t kIdxDBase = kUbScratch + 1024;  // 64 B (32 u16)
  static constexpr uint32_t kIdxQCur = kUbScratch + 1088;   // 1024 B
  static constexpr uint32_t kIdxDCur = kUbScratch + 2112;   // 64 B
  static constexpr uint32_t kQU8 = kUbScratch + 2176;       // 512 B (1x512 u8)
  static constexpr uint32_t kLoU8 = kUbScratch + 2688;      // 512 B
  static constexpr uint32_t kHiU8 = kUbScratch + 3200;      // 512 B
  static constexpr uint32_t kLoF16 = kUbScratch + 3712;    // 1024 B (32x16 f16)
  static constexpr uint32_t kHiF16 = kUbScratch + 4736;    // 1024 B (32x16 f16)
  static constexpr uint32_t kLoU16 = kUbScratch + 5760;    // 1024 B (32x16 u16)
  static constexpr uint32_t kHiU16 = kUbScratch + 6784;    // 1024 B (32x16 u16)
  static constexpr uint32_t kWLoF16 = kUbScratch + 7808;   // 1024 B (32x16 f16)
  static constexpr uint32_t kWHiF16 = kUbScratch + 8832;   // 1024 B (32x16 f16)
  static constexpr uint32_t kWF16 = kUbScratch + 9856;     // 2048 B (32x32 f16)
  static constexpr uint32_t kDF16 = kUbScratch + 11904;    // 64 B
  static constexpr uint32_t kDF32 = kUbScratch + 11968;    // 128 B
  static constexpr uint32_t kPerm1K = kUbScratch + 12096;  // 2048 B (1024 u16)

  __aicore__ static inline void init_tables(__gm__ uint8_t* lut_gm,
                                            __gm__ uint8_t*) {
    // Load 32-byte padded int8 IQ4_NL LUT and convert to 16 halfs in kUbLut
    using TileLutI8 =
        Tile<TileType::Vec, int8_t, 1, 32, BLayout::RowMajor, 1, 32>;
    using TileLutF16 =
        Tile<TileType::Vec, half, 1, 32, BLayout::RowMajor, 1, 32>;
    using Global32 =
        GlobalTensor<int8_t, Shape<1, 1, 1, 1, 32>, pto::Stride<1, 1, 1, 1, 1>>;
    TileLutI8 t_li8;
    TASSIGN(t_li8, kUbDec);
    TileLutF16 t_lf16;
    TASSIGN(t_lf16, kUbLut);
    Global32 g_l(reinterpret_cast<__gm__ int8_t*>(lut_gm));
    TLOAD(t_li8, g_l);
    SYNC_PIPE(PIPE_MTE2, PIPE_V);
    TCVT(t_lf16, t_li8, RoundMode::CAST_NONE);

    __ubuf__ uint16_t* iq = reinterpret_cast<__ubuf__ uint16_t*>(kIdxQBase);
    __ubuf__ uint16_t* id = reinterpret_cast<__ubuf__ uint16_t*>(kIdxDBase);
    __ubuf__ uint16_t* pm = reinterpret_cast<__ubuf__ uint16_t*>(kPerm1K);
    for (uint32_t b = 0; b < 32; ++b) {
      id[b] = static_cast<uint16_t>(b * 9u);
      for (uint32_t j = 0; j < 8; ++j) {
        iq[b * 8 + j] = static_cast<uint16_t>(b * 9u + 1u + j);
      }
      for (uint32_t j = 0; j < 16; ++j) {
        pm[b * 32 + j] = static_cast<uint16_t>(b * 16u + j);
        pm[b * 32 + 16 + j] = static_cast<uint16_t>(512u + b * 16u + j);
      }
    }
    SYNC_PIPE(PIPE_S, PIPE_V);
  }

  __aicore__ static inline void decode_chunks(uint32_t ub_w_off,
                                              uint32_t chunk_byte_off,
                                              uint32_t num_256,
                                              uint32_t ub_dec_off) {
    uint32_t nb = num_256 * 8u;
    uint32_t nq = nb * 16u;
    using TileW_U16 = Tile<TileType::Vec, uint16_t, 1, kMaxRowBytes / 2,
                           BLayout::RowMajor, 1, kMaxRowBytes / 2>;
    using TileW_F16 = Tile<TileType::Vec, half, 1, kMaxRowBytes / 2,
                           BLayout::RowMajor, 1, kMaxRowBytes / 2>;
    using TileLutF16 =
        Tile<TileType::Vec, half, 1, 32, BLayout::RowMajor, 1, 32>;
    using TileIdxQ =
        Tile<TileType::Vec, uint16_t, 1, 128, BLayout::RowMajor, 1, DYNAMIC>;
    using TileQsU16 =
        Tile<TileType::Vec, uint16_t, 1, 128, BLayout::RowMajor, 1, DYNAMIC>;
    using TileQU16 =
        Tile<TileType::Vec, uint16_t, 1, 256, BLayout::RowMajor, 1, DYNAMIC>;
    using TileIdxD =
        Tile<TileType::Vec, uint16_t, 1, 32, BLayout::RowMajor, 1, DYNAMIC>;
    using TileU8_1D =
        Tile<TileType::Vec, uint8_t, 1, 512, BLayout::RowMajor, 1, DYNAMIC>;
    using TileF16_1D =
        Tile<TileType::Vec, half, 1, 512, BLayout::RowMajor, 1, DYNAMIC>;
    using TileI16_1D =
        Tile<TileType::Vec, int16_t, 1, 512, BLayout::RowMajor, 1, DYNAMIC>;
    using TileU16_1D =
        Tile<TileType::Vec, uint16_t, 1, 512, BLayout::RowMajor, 1, DYNAMIC>;
    using TileF16_Src =
        Tile<TileType::Vec, half, 1, 1024, BLayout::RowMajor, 1, 1024>;
    using TilePerm1K =
        Tile<TileType::Vec, uint16_t, 1, 1024, BLayout::RowMajor, 1, DYNAMIC>;
    using TileF16_1K =
        Tile<TileType::Vec, half, 1, 1024, BLayout::RowMajor, 1, DYNAMIC>;
    using TileF32_1K =
        Tile<TileType::Vec, float, 1, 1024, BLayout::RowMajor, 1, DYNAMIC>;
    using TileF32_32 =
        Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, DYNAMIC, 32>;
    using TileDF16 =
        Tile<TileType::Vec, half, 1, 32, BLayout::RowMajor, 1, DYNAMIC>;
    using TileDF32 =
        Tile<TileType::Vec, float, 1, 32, BLayout::RowMajor, 1, DYNAMIC>;
    using TileDCol =
        Tile<TileType::Vec, float, 32, 1, BLayout::ColMajor, DYNAMIC, 1>;
    using TileTmp =
        Tile<TileType::Vec, uint8_t, 1, 32, BLayout::RowMajor, 1, 32>;

    TileW_U16 t_wu16;
    TASSIGN(t_wu16, ub_w_off);
    TileW_F16 t_wf16_raw;
    TASSIGN(t_wf16_raw, ub_w_off);
    TileLutF16 t_lut;
    TASSIGN(t_lut, kUbLut);
    TileIdxQ t_iq_b(nq >> 1);
    TASSIGN(t_iq_b, kIdxQBase);
    TileIdxQ t_iq_c(nq >> 1);
    TASSIGN(t_iq_c, kIdxQCur);
    TileQU16 t_qu16(nq >> 1);
    TASSIGN(t_qu16, kQU8);
    TileIdxD t_id_b(nb);
    TASSIGN(t_id_b, kIdxDBase);
    TileIdxD t_id_c(nb);
    TASSIGN(t_id_c, kIdxDCur);
    TileU8_1D t_q(nq);
    TASSIGN(t_q, kQU8);
    TileU8_1D t_lo8(nq);
    TASSIGN(t_lo8, kLoU8);
    TileU8_1D t_hi8(nq);
    TASSIGN(t_hi8, kHiU8);
    TileU16_1D t_lo16_1d(nq);
    TASSIGN(t_lo16_1d, kLoU16);
    TileU16_1D t_hi16_1d(nq);
    TASSIGN(t_hi16_1d, kHiU16);
    TileU16_1D t_lo16(nq);
    TASSIGN(t_lo16, kLoU16);
    TileU16_1D t_hi16(nq);
    TASSIGN(t_hi16, kHiU16);
    TileF16_1D t_wlo_1d(nq);
    TASSIGN(t_wlo_1d, kWLoF16);
    TileF16_1D t_whi_1d(nq);
    TASSIGN(t_whi_1d, kWHiF16);
    TileF16_Src t_wlh_src;
    TASSIGN(t_wlh_src, kWLoF16);
    TilePerm1K t_perm(nb * 32u);
    TASSIGN(t_perm, kPerm1K);
    TileF16_1K t_wf16_1k(nb * 32u);
    TASSIGN(t_wf16_1k, kWF16);
    TileF32_1K t_wf32_1k(nb * 32u);
    TASSIGN(t_wf32_1k, ub_dec_off);
    TileF32_32 t_wf32(nb);
    TASSIGN(t_wf32, ub_dec_off);
    TileDF16 t_df16(nb);
    TASSIGN(t_df16, kDF16);
    TileDF32 t_df32(nb);
    TASSIGN(t_df32, kDF32);
    TileDCol t_dcol(nb);
    TASSIGN(t_dcol, kDF32);
    TileTmp t_tmp;
    TASSIGN(t_tmp, kUbTmp);

    TADDS(t_iq_c, t_iq_b, static_cast<uint16_t>(chunk_byte_off >> 1));
    TGATHER(t_qu16, t_wu16, t_iq_c, t_tmp);
    TANDS(t_lo8, t_q, static_cast<uint8_t>(0x0Fu));
    TSHRS(t_hi8, t_q, static_cast<uint8_t>(4u));
    TCVT(t_lo16_1d, t_lo8, RoundMode::CAST_NONE);
    TCVT(t_hi16_1d, t_hi8, RoundMode::CAST_NONE);

    TGATHER(t_wlo_1d, t_lut, t_lo16, t_tmp);
    TGATHER(t_whi_1d, t_lut, t_hi16, t_tmp);
    TGATHER(t_wf16_1k, t_wlh_src, t_perm, t_tmp);
    TCVT(t_wf32_1k, t_wf16_1k, RoundMode::CAST_NONE);

    TADDS(t_id_c, t_id_b, static_cast<uint16_t>(chunk_byte_off >> 1));
    TGATHER(t_df16, t_wf16_raw, t_id_c, t_tmp);
    TCVT(t_df32, t_df16, RoundMode::CAST_NONE);
    TROWEXPANDMUL(t_wf32, t_wf32, t_dcol);
  }
};

// ---- Q6_K: 256 vals/super-block, 210 B/super-block ----
struct FormatQ6_K {
  static constexpr uint32_t kBytesPer256 = 210;
  // 4 super-blocks = 8 halves of 128 vals (each half has 32 ql0, 32 ql1, 32 qh)
  static constexpr uint32_t kIdxQl0B = kUbScratch;         // 512 B (8x32 u16)
  static constexpr uint32_t kIdxQl1B = kUbScratch + 512;   // 512 B
  static constexpr uint32_t kIdxQhB = kUbScratch + 1024;   // 512 B
  static constexpr uint32_t kIdxScB = kUbScratch + 1536;   // 128 B (64 u16)
  static constexpr uint32_t kIdxDB = kUbScratch + 1664;    // 32 B  (4 u16)
  static constexpr uint32_t kIdxCur = kUbScratch + 1696;   // 512 B (reused)
  static constexpr uint32_t kQl0 = kUbScratch + 2208;      // 256 B (8x32 u8)
  static constexpr uint32_t kQl1 = kUbScratch + 2464;      // 256 B
  static constexpr uint32_t kQh = kUbScratch + 2720;       // 256 B
  static constexpr uint32_t kTmpA = kUbScratch + 2976;     // 256 B (u8)
  static constexpr uint32_t kTmpB = kUbScratch + 3232;     // 256 B (u8)
  static constexpr uint32_t kQ1H = kUbScratch + 3488;      // 512 B (8x32 f16)
  static constexpr uint32_t kQ2H = kUbScratch + 4000;      // 512 B
  static constexpr uint32_t kQ3H = kUbScratch + 4512;      // 512 B
  static constexpr uint32_t kQ4H = kUbScratch + 5024;      // 512 B
  static constexpr uint32_t kQ12H = kUbScratch + 5536;     // 1024 B (8x64 f16)
  static constexpr uint32_t kQ34H = kUbScratch + 6560;     // 1024 B (8x64 f16)
  static constexpr uint32_t kQAllH = kUbScratch + 7584;    // 2048 B (8x128 f16)
  static constexpr uint32_t kScI8 = kUbScratch + 9632;     // 64 B (4x16 i8)
  static constexpr uint32_t kScF16 = kUbScratch + 9696;    // 128 B (4x16 f16)
  static constexpr uint32_t kScF32 = kUbScratch + 9824;    // 256 B (4x16 f32)
  static constexpr uint32_t kDF16 = kUbScratch + 10080;    // 32 B (4 f16)
  static constexpr uint32_t kDF32 = kUbScratch + 10112;    // 32 B (4 f32)
  static constexpr uint32_t kPerm1K = kUbScratch + 10144;  // 2048 B (1024 u16)
  static constexpr uint32_t kScBcast = kUbScratch + 12192;  // 4096 B (1024 u32)
  static constexpr uint32_t kScExp = kUbScratch + 16288;    // 4096 B (1024 f32)

  __aicore__ static inline void init_tables(__gm__ uint8_t*, __gm__ uint8_t*) {
    __ubuf__ uint16_t* iql0 = reinterpret_cast<__ubuf__ uint16_t*>(kIdxQl0B);
    __ubuf__ uint16_t* iql1 = reinterpret_cast<__ubuf__ uint16_t*>(kIdxQl1B);
    __ubuf__ uint16_t* iqh = reinterpret_cast<__ubuf__ uint16_t*>(kIdxQhB);
    __ubuf__ uint16_t* isc = reinterpret_cast<__ubuf__ uint16_t*>(kIdxScB);
    __ubuf__ uint16_t* id = reinterpret_cast<__ubuf__ uint16_t*>(kIdxDB);
    __ubuf__ uint16_t* pm = reinterpret_cast<__ubuf__ uint16_t*>(kPerm1K);
    __ubuf__ uint32_t* sb_i = reinterpret_cast<__ubuf__ uint32_t*>(kScBcast);
    for (uint32_t i = 0; i < 1024; ++i) {
      sb_i[i] = i >> 4;
    }
    for (uint32_t h = 0; h < 8; ++h) {
      for (uint32_t q = 0; q < 4; ++q) {
        for (uint32_t l = 0; l < 32; ++l) {
          pm[h * 128u + q * 32u + l] =
              static_cast<uint16_t>(q * 256u + h * 32u + l);
        }
      }
    }
    for (uint32_t sb = 0; sb < 4; ++sb) {
      uint32_t base = sb * 210u;
      id[sb] = static_cast<uint16_t>((base + 208u) >> 1);
      for (uint32_t s = 0; s < 8; ++s) {
        isc[sb * 8 + s] = static_cast<uint16_t>((base + 192u) / 2u + s);
      }
      for (uint32_t h = 0; h < 2; ++h) {
        uint32_t row = sb * 2 + h;
        for (uint32_t l = 0; l < 16; ++l) {
          iql0[row * 16 + l] = static_cast<uint16_t>((base + h * 64u) / 2u + l);
          iql1[row * 16 + l] =
              static_cast<uint16_t>((base + h * 64u + 32u) / 2u + l);
          iqh[row * 16 + l] =
              static_cast<uint16_t>((base + 128u + h * 32u) / 2u + l);
        }
      }
    }
    SYNC_PIPE(PIPE_S, PIPE_V);
  }

  __aicore__ static inline void decode_chunks(uint32_t ub_w_off,
                                              uint32_t chunk_byte_off,
                                              uint32_t num_256,
                                              uint32_t ub_dec_off) {
    uint32_t nh = num_256 * 2u;    // 2..8 halves
    uint32_t nsc = num_256 * 16u;  // 16..64 scales
    uint32_t nh16 = nh * 16u;      // 32..128 halfwords
    uint32_t nh32 = nh * 32u;      // 64..256 bytes
    uint32_t nval = num_256 * 256u;
    using TileW_U16 = Tile<TileType::Vec, uint16_t, 1, kMaxRowBytes / 2,
                           BLayout::RowMajor, 1, kMaxRowBytes / 2>;
    using TileW_F16 = Tile<TileType::Vec, half, 1, kMaxRowBytes / 2,
                           BLayout::RowMajor, 1, kMaxRowBytes / 2>;
    using TileIdx1D =
        Tile<TileType::Vec, uint16_t, 1, 128, BLayout::RowMajor, 1, DYNAMIC>;
    using TileU16_1D =
        Tile<TileType::Vec, uint16_t, 1, 128, BLayout::RowMajor, 1, DYNAMIC>;
    using TileU8_1D =
        Tile<TileType::Vec, uint8_t, 1, 256, BLayout::RowMajor, 1, DYNAMIC>;
    using TileF16_1D =
        Tile<TileType::Vec, half, 1, 256, BLayout::RowMajor, 1, DYNAMIC>;
    using TileF16_Src =
        Tile<TileType::Vec, half, 1, 1024, BLayout::RowMajor, 1, 1024>;
    using TilePerm1K =
        Tile<TileType::Vec, uint16_t, 1, 1024, BLayout::RowMajor, 1, DYNAMIC>;
    using TileF16_1K =
        Tile<TileType::Vec, half, 1, 1024, BLayout::RowMajor, 1, DYNAMIC>;
    using TileF32_1K =
        Tile<TileType::Vec, float, 1, 1024, BLayout::RowMajor, 1, DYNAMIC>;
    using TileF32_16 =
        Tile<TileType::Vec, float, 64, 16, BLayout::RowMajor, DYNAMIC, 16>;
    using TileIdxSc =
        Tile<TileType::Vec, uint16_t, 1, 32, BLayout::RowMajor, 1, DYNAMIC>;
    using TileScU16 =
        Tile<TileType::Vec, uint16_t, 1, 32, BLayout::RowMajor, 1, DYNAMIC>;
    using TileScI8 =
        Tile<TileType::Vec, int8_t, 1, 64, BLayout::RowMajor, 1, DYNAMIC>;
    using TileScF16 =
        Tile<TileType::Vec, half, 1, 64, BLayout::RowMajor, 1, DYNAMIC>;
    using TileScF32_1 =
        Tile<TileType::Vec, float, 1, 64, BLayout::RowMajor, 1, DYNAMIC>;
    using TileScF32_2 =
        Tile<TileType::Vec, float, 4, 16, BLayout::RowMajor, DYNAMIC, 16>;
    using TileScCol =
        Tile<TileType::Vec, float, 64, 1, BLayout::ColMajor, DYNAMIC, 1>;
    using TileIdxD =
        Tile<TileType::Vec, uint16_t, 1, 16, BLayout::RowMajor, 1, DYNAMIC>;
    using TileDF16 =
        Tile<TileType::Vec, half, 1, 16, BLayout::RowMajor, 1, DYNAMIC>;
    using TileDF32 =
        Tile<TileType::Vec, float, 1, 16, BLayout::RowMajor, 1, DYNAMIC>;
    using TileDCol =
        Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, DYNAMIC, 1>;
    using TileTmp =
        Tile<TileType::Vec, uint8_t, 1, 32, BLayout::RowMajor, 1, 32>;

    TileW_U16 t_wu16;
    TASSIGN(t_wu16, ub_w_off);
    TileW_F16 t_wf16_raw;
    TASSIGN(t_wf16_raw, ub_w_off);
    TileIdx1D t_iql0(nh16);
    TASSIGN(t_iql0, kIdxQl0B);
    TileIdx1D t_iql1(nh16);
    TASSIGN(t_iql1, kIdxQl1B);
    TileIdx1D t_iqh(nh16);
    TASSIGN(t_iqh, kIdxQhB);
    TileIdx1D t_icur(nh16);
    TASSIGN(t_icur, kIdxCur);
    TileU16_1D t_ql0_16(nh16);
    TASSIGN(t_ql0_16, kQl0);
    TileU16_1D t_ql1_16(nh16);
    TASSIGN(t_ql1_16, kQl1);
    TileU16_1D t_qh_16(nh16);
    TASSIGN(t_qh_16, kQh);
    TileU8_1D t_ql0(nh32);
    TASSIGN(t_ql0, kQl0);
    TileU8_1D t_ql1(nh32);
    TASSIGN(t_ql1, kQl1);
    TileU8_1D t_qh(nh32);
    TASSIGN(t_qh, kQh);
    TileU8_1D t_ta(nh32);
    TASSIGN(t_ta, kTmpA);
    TileU8_1D t_tb(nh32);
    TASSIGN(t_tb, kTmpB);
    TileF16_1D t_q1h_1d(nh32);
    TASSIGN(t_q1h_1d, kQ1H);
    TileF16_1D t_q2h_1d(nh32);
    TASSIGN(t_q2h_1d, kQ2H);
    TileF16_1D t_q3h_1d(nh32);
    TASSIGN(t_q3h_1d, kQ3H);
    TileF16_1D t_q4h_1d(nh32);
    TASSIGN(t_q4h_1d, kQ4H);
    TileF16_Src t_qsrc;
    TASSIGN(t_qsrc, kQ1H);
    TilePerm1K t_perm(nval);
    TASSIGN(t_perm, kPerm1K);
    TileF16_1K t_qallh_1k(nval);
    TASSIGN(t_qallh_1k, kQAllH);
    TileF32_1K t_wf32_1k(nval);
    TASSIGN(t_wf32_1k, ub_dec_off);
    TileF32_16 t_wf32_16(nsc);
    TASSIGN(t_wf32_16, ub_dec_off);
    TileTmp t_tmp;
    TASSIGN(t_tmp, kUbTmp);

    uint16_t off16 = static_cast<uint16_t>(chunk_byte_off >> 1);
    TADDS(t_icur, t_iql0, off16);
    TGATHER(t_ql0_16, t_wu16, t_icur, t_tmp);
    TADDS(t_icur, t_iql1, off16);
    TGATHER(t_ql1_16, t_wu16, t_icur, t_tmp);
    TADDS(t_icur, t_iqh, off16);
    TGATHER(t_qh_16, t_wu16, t_icur, t_tmp);

    // q1 = (ql0 & 0x0F) | ((qh & 3) << 4)
    TANDS(t_ta, t_ql0, static_cast<uint8_t>(0x0Fu));
    TANDS(t_tb, t_qh, static_cast<uint8_t>(0x03u));
    TSHLS(t_tb, t_tb, static_cast<uint8_t>(4u));
    TOR(t_ta, t_ta, t_tb);
    TCVT(t_q1h_1d, t_ta, RoundMode::CAST_NONE);

    // q2 = (ql1 & 0x0F) | (((qh >> 2) & 3) << 4)
    TANDS(t_ta, t_ql1, static_cast<uint8_t>(0x0Fu));
    TSHRS(t_tb, t_qh, static_cast<uint8_t>(2u));
    TANDS(t_tb, t_tb, static_cast<uint8_t>(0x03u));
    TSHLS(t_tb, t_tb, static_cast<uint8_t>(4u));
    TOR(t_ta, t_ta, t_tb);
    TCVT(t_q2h_1d, t_ta, RoundMode::CAST_NONE);

    // q3 = (ql0 >> 4) | (((qh >> 4) & 3) << 4)
    TSHRS(t_ta, t_ql0, static_cast<uint8_t>(4u));
    TSHRS(t_tb, t_qh, static_cast<uint8_t>(4u));
    TANDS(t_tb, t_tb, static_cast<uint8_t>(0x03u));
    TSHLS(t_tb, t_tb, static_cast<uint8_t>(4u));
    TOR(t_ta, t_ta, t_tb);
    TCVT(t_q3h_1d, t_ta, RoundMode::CAST_NONE);

    // q4 = (ql1 >> 4) | (((qh >> 6) & 3) << 4)
    TSHRS(t_ta, t_ql1, static_cast<uint8_t>(4u));
    TSHRS(t_tb, t_qh, static_cast<uint8_t>(6u));
    TSHLS(t_tb, t_tb, static_cast<uint8_t>(4u));
    TOR(t_ta, t_ta, t_tb);
    TCVT(t_q4h_1d, t_ta, RoundMode::CAST_NONE);

    TGATHER(t_qallh_1k, t_qsrc, t_perm, t_tmp);
    TSUBS(t_qallh_1k, t_qallh_1k, static_cast<half>(32.0f));
    TCVT(t_wf32_1k, t_qallh_1k, RoundMode::CAST_NONE);

    // Scales: sc[num_256, 16] * d[num_256, 1]
    TileIdxSc t_isc_b(nsc >> 1);
    TASSIGN(t_isc_b, kIdxScB);
    TileIdxSc t_isc_c(nsc >> 1);
    TASSIGN(t_isc_c, kIdxCur);
    TileScU16 t_scu16(nsc >> 1);
    TASSIGN(t_scu16, kScI8);
    TileScI8 t_sci8(nsc);
    TASSIGN(t_sci8, kScI8);
    TileScF16 t_scf16(nsc);
    TASSIGN(t_scf16, kScF16);
    TileScF32_1 t_scf32_1(nsc);
    TASSIGN(t_scf32_1, kScF32);
    TileScF32_2 t_scf32_2(num_256);
    TASSIGN(t_scf32_2, kScF32);
    TileScCol t_sccol(nsc);
    TASSIGN(t_sccol, kScF32);
    TileIdxD t_id_b(num_256);
    TASSIGN(t_id_b, kIdxDB);
    TileIdxD t_id_c(num_256);
    TASSIGN(t_id_c, kIdxCur);
    TileDF16 t_df16(num_256);
    TASSIGN(t_df16, kDF16);
    TileDF32 t_df32(num_256);
    TASSIGN(t_df32, kDF32);
    TileDCol t_dcol(num_256);
    TASSIGN(t_dcol, kDF32);

    TADDS(t_isc_c, t_isc_b, off16);
    TGATHER(t_scu16, t_wu16, t_isc_c, t_tmp);
    TCVT(t_scf16, t_sci8, RoundMode::CAST_NONE);
    TCVT(t_scf32_1, t_scf16, RoundMode::CAST_NONE);

    TADDS(t_id_c, t_id_b, static_cast<uint16_t>(chunk_byte_off >> 1));
    TGATHER(t_df16, t_wf16_raw, t_id_c, t_tmp);
    TCVT(t_df32, t_df16, RoundMode::CAST_NONE);
    TROWEXPANDMUL(t_scf32_2, t_scf32_2, t_dcol);
    using TileScSrc =
        Tile<TileType::Vec, float, 1, 64, BLayout::RowMajor, 1, 64>;
    using TileScIdx =
        Tile<TileType::Vec, uint32_t, 1, 1024, BLayout::RowMajor, 1, DYNAMIC>;
    TileScSrc t_sc_src;
    TASSIGN(t_sc_src, kScF32);
    TileScIdx t_sc_idx(nval);
    TASSIGN(t_sc_idx, kScBcast);
    TileF32_1K t_sc_exp(nval);
    TASSIGN(t_sc_exp, kScExp);
    TGATHER(t_sc_exp, t_sc_src, t_sc_idx, t_tmp);
    TMUL(t_wf32_1k, t_wf32_1k, t_sc_exp);
  }
};

// ---- IQ3_XXS: 256 vals/super-block, 98 B/super-block (100% pure PIPE_V) ----
// Grid:  256 uint32_t entries (4 contiguous uint8_t values each) -> TGATHER
// u32! Signs: 256 uint32_t entries (128 pairs of 4 int8_t +1/-1 each) ->
// TGATHER u32!
struct FormatIQ3_XXS {
  static constexpr uint32_t kBytesPer256 = 98;
  // kUbLut: [0..1023] = iq3_u32[256], [1024..2047] = ksigns_u32[256] (128x8 i8)
  static constexpr uint32_t kLutGrid = kUbLut;
  static constexpr uint32_t kLutSigns = kUbLut + 1024;
  static constexpr uint32_t kIdxQsB = kUbScratch;         // 256 B (128 u16)
  static constexpr uint32_t kIdxAuxB = kUbScratch + 256;  // 128 B (64 u16)
  static constexpr uint32_t kIdxDB = kUbScratch + 384;    // 32 B  (4 u16)
  static constexpr uint32_t kPermS = kUbScratch + 416;    // 1024 B (256 u32)
  static constexpr uint32_t kIdxCur = kUbScratch + 1440;  // 256 B (reused)
  static constexpr uint32_t kQsU8 =
      kUbScratch + 1696;  // 256 B (128 u16 == 256 u8)
  static constexpr uint32_t kQsF16 = kUbScratch + 1952;  // 512 B (256 f16)
  static constexpr uint32_t kQsF32 = kUbScratch + 2464;  // 1024 B (256 f32)
  static constexpr uint32_t kQsU32 = kUbScratch + 3488;  // 1024 B (256 u32)
  static constexpr uint32_t kGridBytes =
      kUbScratch + 4512;  // 1024 B (256 u32 == 1024 u8)
  static constexpr uint32_t kGridF16 = kUbScratch + 5536;  // 2048 B (1024 f16)
  static constexpr uint32_t kAuxU32 =
      kUbScratch + 7584;  // 128 B (64 u16 == 32 u32)
  static constexpr uint32_t kScU32 = kUbScratch + 7712;  // 128 B (32 u32)
  static constexpr uint32_t kDF16 = kUbScratch + 7840;   // 32 B  (4 f16)
  static constexpr uint32_t kDF32 = kUbScratch + 7872;   // 32 B  (4 f32)
  static constexpr uint32_t kDbF32 = kUbScratch + 7904;  // 128 B (32 f32)
  static constexpr uint32_t kSAll =
      kUbScratch + 8032;  // 512 B (4x32 u32: 2*s0..2*s3)
  static constexpr uint32_t kSAllP1 =
      kUbScratch + 8544;  // 512 B (4x32 u32: 2*s+1)
  static constexpr uint32_t kSignIdx = kUbScratch + 9056;  // 1024 B (256 u32)
  static constexpr uint32_t kSignBytes =
      kUbScratch + 10080;  // 1024 B (256 u32 == 1024 i8)
  static constexpr uint32_t kSignF16 = kUbScratch + 11104;  // 2048 B (1024 f16)
  static constexpr uint32_t kSignF32 = kUbScratch + 13152;  // 4096 B (1024 f32)

  __aicore__ static inline void init_tables(__gm__ uint8_t* lut_gm,
                                            __gm__ uint8_t* ksigns_gm) {
    using TileGrid =
        Tile<TileType::Vec, uint32_t, 1, 256, BLayout::RowMajor, 1, 256>;
    using GlobalGrid = GlobalTensor<uint32_t, Shape<1, 1, 1, 1, 256>,
                                    pto::Stride<1, 1, 1, 1, 1>>;
    TileGrid t_g;
    TASSIGN(t_g, kLutGrid);
    GlobalGrid g_g(reinterpret_cast<__gm__ uint32_t*>(lut_gm));
    TLOAD(t_g, g_g);
    SYNC_PIPE(PIPE_MTE2, PIPE_V);

    init_ksigns_u64(reinterpret_cast<__ubuf__ uint64_t*>(kLutSigns), ksigns_gm);

    __ubuf__ uint16_t* iqs = reinterpret_cast<__ubuf__ uint16_t*>(kIdxQsB);
    __ubuf__ uint16_t* iaux = reinterpret_cast<__ubuf__ uint16_t*>(kIdxAuxB);
    __ubuf__ uint16_t* id = reinterpret_cast<__ubuf__ uint16_t*>(kIdxDB);
    __ubuf__ uint32_t* ps = reinterpret_cast<__ubuf__ uint32_t*>(kPermS);
    for (uint32_t sb = 0; sb < 4; ++sb) {
      id[sb] = static_cast<uint16_t>(sb * 49u);
      for (uint32_t i = 0; i < 32; ++i) {
        iqs[sb * 32 + i] = static_cast<uint16_t>(sb * 49u + 1u + i);
      }
      for (uint32_t i = 0; i < 16; ++i) {
        iaux[sb * 16 + i] = static_cast<uint16_t>(sb * 49u + 33u + i);
      }
    }
    for (uint32_t ib = 0; ib < 32; ++ib) {
      for (uint32_t q = 0; q < 4; ++q) {
        ps[ib * 8 + q * 2 + 0] = q * 32u + ib;
        ps[ib * 8 + q * 2 + 1] = 128u + q * 32u + ib;
      }
    }
    SYNC_PIPE(PIPE_S, PIPE_V);
  }

  __aicore__ static inline void decode_chunks(uint32_t ub_w_off,
                                              uint32_t chunk_byte_off,
                                              uint32_t num_256,
                                              uint32_t ub_dec_off) {
    uint32_t nqs = num_256 * 64u;    // 64..256 grid indices
    uint32_t nval = num_256 * 256u;  // 256..1024 values
    uint32_t nsub = num_256 * 8u;    // 8..32 sub-blocks
    uint32_t ns2 = num_256 * 64u;    // 64..256 u32 sign words
    uint16_t hw_off = static_cast<uint16_t>(chunk_byte_off >> 1);

    using TileW_U16 = Tile<TileType::Vec, uint16_t, 1, kMaxRowBytes / 2,
                           BLayout::RowMajor, 1, kMaxRowBytes / 2>;
    using TileW_F16 = Tile<TileType::Vec, half, 1, kMaxRowBytes / 2,
                           BLayout::RowMajor, 1, kMaxRowBytes / 2>;
    using TileLutU32 =
        Tile<TileType::Vec, uint32_t, 1, 256, BLayout::RowMajor, 1, 256>;
    using TileIdx128 =
        Tile<TileType::Vec, uint16_t, 1, 128, BLayout::RowMajor, 1, DYNAMIC>;
    using TileIdx64 =
        Tile<TileType::Vec, uint16_t, 1, 64, BLayout::RowMajor, 1, DYNAMIC>;
    using TileIdxD =
        Tile<TileType::Vec, uint16_t, 1, 16, BLayout::RowMajor, 1, DYNAMIC>;
    using TileQsU16 =
        Tile<TileType::Vec, uint16_t, 1, 128, BLayout::RowMajor, 1, DYNAMIC>;
    using TileAuxU16 =
        Tile<TileType::Vec, uint16_t, 1, 64, BLayout::RowMajor, 1, DYNAMIC>;
    using TileQsU8 =
        Tile<TileType::Vec, uint8_t, 1, 256, BLayout::RowMajor, 1, DYNAMIC>;
    using TileQsF16 =
        Tile<TileType::Vec, half, 1, 256, BLayout::RowMajor, 1, DYNAMIC>;
    using TileQsF32 =
        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, 1, DYNAMIC>;
    using TileQsI32 =
        Tile<TileType::Vec, int32_t, 1, 256, BLayout::RowMajor, 1, DYNAMIC>;
    using TileU32_256 =
        Tile<TileType::Vec, uint32_t, 1, 256, BLayout::RowMajor, 1, DYNAMIC>;
    using TileU32_128 =
        Tile<TileType::Vec, uint32_t, 1, 128, BLayout::RowMajor, 1, 128>;
    using TileU32_32 =
        Tile<TileType::Vec, uint32_t, 1, 32, BLayout::RowMajor, 1, DYNAMIC>;
    using TileI32_32 =
        Tile<TileType::Vec, int32_t, 1, 32, BLayout::RowMajor, 1, DYNAMIC>;
    using TileF32_32 =
        Tile<TileType::Vec, float, 1, 32, BLayout::RowMajor, 1, DYNAMIC>;
    using TileDb2D =
        Tile<TileType::Vec, float, 4, 8, BLayout::RowMajor, DYNAMIC, 8>;
    using TileDF16 =
        Tile<TileType::Vec, half, 1, 16, BLayout::RowMajor, 1, DYNAMIC>;
    using TileDF32 =
        Tile<TileType::Vec, float, 1, 16, BLayout::RowMajor, 1, DYNAMIC>;
    using TileDCol =
        Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, DYNAMIC, 1>;
    using TileU8_1K =
        Tile<TileType::Vec, uint8_t, 1, 1024, BLayout::RowMajor, 1, DYNAMIC>;
    using TileI8_1K =
        Tile<TileType::Vec, int8_t, 1, 1024, BLayout::RowMajor, 1, DYNAMIC>;
    using TileF16_1K =
        Tile<TileType::Vec, half, 1, 1024, BLayout::RowMajor, 1, DYNAMIC>;
    using TileF32_1K =
        Tile<TileType::Vec, float, 1, 1024, BLayout::RowMajor, 1, DYNAMIC>;
    using TileF32_2D =
        Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, DYNAMIC, 32>;
    using TileDbCol =
        Tile<TileType::Vec, float, 32, 1, BLayout::ColMajor, DYNAMIC, 1>;
    using TileTmp =
        Tile<TileType::Vec, uint8_t, 1, 32, BLayout::RowMajor, 1, 32>;

    TileW_U16 t_wu16;
    TASSIGN(t_wu16, ub_w_off);
    TileW_F16 t_wf16_raw;
    TASSIGN(t_wf16_raw, ub_w_off);
    TileLutU32 t_lut_g;
    TASSIGN(t_lut_g, kLutGrid);
    TileLutU32 t_lut_s;
    TASSIGN(t_lut_s, kLutSigns);
    TileTmp t_tmp;
    TASSIGN(t_tmp, kUbTmp);

    // 1. Grid decode: gather qs (u16 -> u8 -> f16 -> f32 -> i32) -> TGATHER u32
    // -> u8 -> f16 -> f32
    TileIdx128 t_iq_b(nqs >> 1);
    TASSIGN(t_iq_b, kIdxQsB);
    TileIdx128 t_iq_c(nqs >> 1);
    TASSIGN(t_iq_c, kIdxCur);
    TileQsU16 t_qu16(nqs >> 1);
    TASSIGN(t_qu16, kQsU8);
    TileQsU8 t_qu8(nqs);
    TASSIGN(t_qu8, kQsU8);
    TileQsF16 t_qf16(nqs);
    TASSIGN(t_qf16, kQsF16);
    TileQsF32 t_qf32(nqs);
    TASSIGN(t_qf32, kQsF32);
    TileQsI32 t_qi32(nqs);
    TASSIGN(t_qi32, kQsU32);
    TileU32_256 t_qu32(nqs);
    TASSIGN(t_qu32, kQsU32);
    TileU32_256 t_gu32(nqs);
    TASSIGN(t_gu32, kGridBytes);
    TileU8_1K t_gu8(nval);
    TASSIGN(t_gu8, kGridBytes);
    TileF16_1K t_gf16(nval);
    TASSIGN(t_gf16, kGridF16);
    TileF32_1K t_wf32_1d(nval);
    TASSIGN(t_wf32_1d, ub_dec_off);

    TADDS(t_iq_c, t_iq_b, hw_off);
    TGATHER(t_qu16, t_wu16, t_iq_c, t_tmp);
    TCVT(t_qf16, t_qu8, RoundMode::CAST_NONE);
    TCVT(t_qi32, t_qf16, RoundMode::CAST_TRUNC);
    TGATHER(t_gu32, t_lut_g, t_qu32, t_tmp);
    TCVT(t_gf16, t_gu8, RoundMode::CAST_NONE);

    // 2. Aux32 + d scales & sign indices on pure PIPE_V (zero PIPE_S!)
    TileIdx64 t_iaux_b(nsub * 2u);
    TASSIGN(t_iaux_b, kIdxAuxB);
    TileIdx64 t_iaux_c(nsub * 2u);
    TASSIGN(t_iaux_c, kIdxCur);
    TileAuxU16 t_aux16(nsub * 2u);
    TASSIGN(t_aux16, kAuxU32);
    TileU32_32 t_aux32(nsub);
    TASSIGN(t_aux32, kAuxU32);
    TileU32_32 t_scu32(nsub);
    TASSIGN(t_scu32, kScU32);
    TileI32_32 t_sci32(nsub);
    TASSIGN(t_sci32, kScU32);
    TileF32_32 t_db_1d(nsub);
    TASSIGN(t_db_1d, kDbF32);
    TileDb2D t_db_2d(num_256);
    TASSIGN(t_db_2d, kDbF32);
    TileIdxD t_id_b(num_256);
    TASSIGN(t_id_b, kIdxDB);
    TileIdxD t_id_c(num_256);
    TASSIGN(t_id_c, kIdxCur);
    TileDF16 t_df16(num_256);
    TASSIGN(t_df16, kDF16);
    TileDF32 t_df32(num_256);
    TASSIGN(t_df32, kDF32);
    TileDCol t_dcol(num_256);
    TASSIGN(t_dcol, kDF32);

    TADDS(t_iaux_c, t_iaux_b, hw_off);
    TGATHER(t_aux16, t_wu16, t_iaux_c, t_tmp);
    TSHRS(t_scu32, t_aux32, 28u);
    TCVT(t_db_1d, t_sci32, RoundMode::CAST_NONE);
    TADDS(t_db_1d, t_db_1d, 0.5f);
    TMULS(t_db_1d, t_db_1d, 0.5f);

    TADDS(t_id_c, t_id_b, hw_off);
    TGATHER(t_df16, t_wf16_raw, t_id_c, t_tmp);
    TCVT(t_df32, t_df16, RoundMode::CAST_NONE);
    TROWEXPANDMUL(t_db_2d, t_db_2d, t_dcol);

    // 3. Extract 4x 7-bit sign indices -> [2*s, 2*s+1] -> TGATHER u32 (zero
    // Int64Gather!)
    TileU32_32 t_s0(nsub);
    TASSIGN(t_s0, kSAll);
    TileU32_32 t_s1(nsub);
    TASSIGN(t_s1, kSAll + 128);
    TileU32_32 t_s2(nsub);
    TASSIGN(t_s2, kSAll + 256);
    TileU32_32 t_s3(nsub);
    TASSIGN(t_s3, kSAll + 384);
    TileU32_128 t_sall;
    TASSIGN(t_sall, kSAll);
    TileU32_128 t_sall_p1;
    TASSIGN(t_sall_p1, kSAllP1);
    TileLutU32 t_ssrc;
    TASSIGN(t_ssrc, kSAll);
    TileU32_256 t_perm(ns2);
    TASSIGN(t_perm, kPermS);
    TileU32_256 t_sidx(ns2);
    TASSIGN(t_sidx, kSignIdx);
    TileU32_256 t_su32(ns2);
    TASSIGN(t_su32, kSignBytes);
    TileI8_1K t_si8(nval);
    TASSIGN(t_si8, kSignBytes);
    TileF16_1K t_sf16(nval);
    TASSIGN(t_sf16, kSignF16);
    TileF32_1K t_sf32(nval);
    TASSIGN(t_sf32, kSignF32);
    TileF32_2D t_wf32_2d(nsub);
    TASSIGN(t_wf32_2d, ub_dec_off);
    TileDbCol t_dbcol(nsub);
    TASSIGN(t_dbcol, kDbF32);

    TANDS(t_s0, t_aux32, 0x7Fu);
    TSHRS(t_s1, t_aux32, 7u);
    TANDS(t_s1, t_s1, 0x7Fu);
    TSHRS(t_s2, t_aux32, 14u);
    TANDS(t_s2, t_s2, 0x7Fu);
    TSHRS(t_s3, t_aux32, 21u);
    TANDS(t_s3, t_s3, 0x7Fu);
    TSHLS(t_sall, t_sall, 1u);
    TADDS(t_sall_p1, t_sall, 1u);
    TGATHER(t_sidx, t_ssrc, t_perm, t_tmp);
    TGATHER(t_su32, t_lut_s, t_sidx, t_tmp);
    TCVT(t_sf16, t_si8, RoundMode::CAST_NONE);
    TMUL(t_gf16, t_gf16, t_sf16);
    TCVT(t_wf32_1d, t_gf16, RoundMode::CAST_NONE);
    TROWEXPANDMUL(t_wf32_2d, t_wf32_2d, t_dbcol);
  }
};

// ---- IQ2_XXS: 256 vals/super-block, 66 B/super-block (100% pure PIPE_V) ----
// Grid:  512 uint32_t entries (256 pairs of 4 uint8_t values each) -> TGATHER
// u32! Signs: 256 uint32_t entries (128 pairs of 4 int8_t +1/-1 each)   ->
// TGATHER u32!
struct FormatIQ2_XXS {
  static constexpr uint32_t kBytesPer256 = 66;
  // kUbLut: [0..2047] = iq2_u32[512] (256x8 u8), [2048..3071] = ksigns_u32[256]
  // (128x8 i8)
  static constexpr uint32_t kLutGrid = kUbLut;
  static constexpr uint32_t kLutSigns = kUbLut + 2048;
  static constexpr uint32_t kIdxQsB = kUbScratch;         // 128 B (64 u16)
  static constexpr uint32_t kIdxAuxB = kUbScratch + 128;  // 128 B (64 u16)
  static constexpr uint32_t kIdxDB = kUbScratch + 256;    // 32 B  (4 u16)
  static constexpr uint32_t kPermG = kUbScratch + 288;    // 1024 B (256 u32)
  static constexpr uint32_t kPermS = kUbScratch + 1312;   // 1024 B (256 u32)
  static constexpr uint32_t kIdxCur = kUbScratch + 2336;  // 128 B (reused)
  static constexpr uint32_t kQsU8 =
      kUbScratch + 2464;  // 128 B (64 u16 == 128 u8)
  static constexpr uint32_t kQsF16 = kUbScratch + 2592;  // 256 B (128 f16)
  static constexpr uint32_t kQsF32 = kUbScratch + 2848;  // 512 B (128 f32)
  static constexpr uint32_t kGAll = kUbScratch + 3360;   // 512 B (128 u32: 2*g)
  static constexpr uint32_t kGAllP1 =
      kUbScratch + 3872;  // 512 B (128 u32: 2*g+1)
  static constexpr uint32_t kGridIdx = kUbScratch + 4384;  // 1024 B (256 u32)
  static constexpr uint32_t kGridBytes =
      kUbScratch + 5408;  // 1024 B (256 u32 == 1024 u8)
  static constexpr uint32_t kGridF16 = kUbScratch + 6432;  // 2048 B (1024 f16)
  static constexpr uint32_t kAuxU32 =
      kUbScratch + 8480;  // 128 B (64 u16 == 32 u32)
  static constexpr uint32_t kScU32 = kUbScratch + 8608;  // 128 B (32 u32)
  static constexpr uint32_t kDF16 = kUbScratch + 8736;   // 32 B  (4 f16)
  static constexpr uint32_t kDF32 = kUbScratch + 8768;   // 32 B  (4 f32)
  static constexpr uint32_t kDbF32 = kUbScratch + 8800;  // 128 B (32 f32)
  static constexpr uint32_t kSAll =
      kUbScratch + 8928;  // 512 B (4x32 u32: 2*s0..2*s3)
  static constexpr uint32_t kSAllP1 =
      kUbScratch + 9440;  // 512 B (4x32 u32: 2*s+1)
  static constexpr uint32_t kSignIdx = kUbScratch + 9952;  // 1024 B (256 u32)
  static constexpr uint32_t kSignBytes =
      kUbScratch + 10976;  // 1024 B (256 u32 == 1024 i8)
  static constexpr uint32_t kSignF16 = kUbScratch + 12000;  // 2048 B (1024 f16)
  static constexpr uint32_t kSignF32 = kUbScratch + 14048;  // 4096 B (1024 f32)

  __aicore__ static inline void init_tables(__gm__ uint8_t* lut_gm,
                                            __gm__ uint8_t* ksigns_gm) {
    using TileGrid =
        Tile<TileType::Vec, uint32_t, 1, 512, BLayout::RowMajor, 1, 512>;
    using GlobalGrid = GlobalTensor<uint32_t, Shape<1, 1, 1, 1, 512>,
                                    pto::Stride<1, 1, 1, 1, 1>>;
    TileGrid t_g;
    TASSIGN(t_g, kLutGrid);
    GlobalGrid g_g(reinterpret_cast<__gm__ uint32_t*>(lut_gm));
    TLOAD(t_g, g_g);
    SYNC_PIPE(PIPE_MTE2, PIPE_V);

    init_ksigns_u64(reinterpret_cast<__ubuf__ uint64_t*>(kLutSigns), ksigns_gm);

    __ubuf__ uint16_t* iqs = reinterpret_cast<__ubuf__ uint16_t*>(kIdxQsB);
    __ubuf__ uint16_t* iaux = reinterpret_cast<__ubuf__ uint16_t*>(kIdxAuxB);
    __ubuf__ uint16_t* id = reinterpret_cast<__ubuf__ uint16_t*>(kIdxDB);
    __ubuf__ uint32_t* pg = reinterpret_cast<__ubuf__ uint32_t*>(kPermG);
    __ubuf__ uint32_t* ps = reinterpret_cast<__ubuf__ uint32_t*>(kPermS);
    for (uint32_t sb = 0; sb < 4; ++sb) {
      id[sb] = static_cast<uint16_t>(sb * 33u);
      for (uint32_t ib = 0; ib < 8; ++ib) {
        uint32_t hbase = sb * 33u + 1u + ib * 4u;
        iqs[(sb * 8 + ib) * 2 + 0] = static_cast<uint16_t>(hbase + 0u);
        iqs[(sb * 8 + ib) * 2 + 1] = static_cast<uint16_t>(hbase + 1u);
        iaux[(sb * 8 + ib) * 2 + 0] = static_cast<uint16_t>(hbase + 2u);
        iaux[(sb * 8 + ib) * 2 + 1] = static_cast<uint16_t>(hbase + 3u);
      }
    }
    for (uint32_t i = 0; i < 128; ++i) {
      pg[i * 2 + 0] = i;
      pg[i * 2 + 1] = 128u + i;
    }
    for (uint32_t ib = 0; ib < 32; ++ib) {
      for (uint32_t q = 0; q < 4; ++q) {
        ps[ib * 8 + q * 2 + 0] = q * 32u + ib;
        ps[ib * 8 + q * 2 + 1] = 128u + q * 32u + ib;
      }
    }
    SYNC_PIPE(PIPE_S, PIPE_V);
  }

  __aicore__ static inline void decode_chunks(uint32_t ub_w_off,
                                              uint32_t chunk_byte_off,
                                              uint32_t num_256,
                                              uint32_t ub_dec_off) {
    uint32_t nval = num_256 * 256u;  // 256..1024 values
    uint32_t nsub = num_256 * 8u;    // 8..32 sub-blocks
    uint32_t ng8 = num_256 * 32u;    // 32..128 grid indices (8 vals each)
    uint32_t nw = num_256 * 64u;     // 64..256 u32 words (4 vals each)
    uint16_t hw_off = static_cast<uint16_t>(chunk_byte_off >> 1);

    using TileW_U16 = Tile<TileType::Vec, uint16_t, 1, kMaxRowBytes / 2,
                           BLayout::RowMajor, 1, kMaxRowBytes / 2>;
    using TileW_F16 = Tile<TileType::Vec, half, 1, kMaxRowBytes / 2,
                           BLayout::RowMajor, 1, kMaxRowBytes / 2>;
    using TileLutG =
        Tile<TileType::Vec, uint32_t, 1, 512, BLayout::RowMajor, 1, 512>;
    using TileLutS =
        Tile<TileType::Vec, uint32_t, 1, 256, BLayout::RowMajor, 1, 256>;
    using TileIdx64 =
        Tile<TileType::Vec, uint16_t, 1, 64, BLayout::RowMajor, 1, DYNAMIC>;
    using TileIdxD =
        Tile<TileType::Vec, uint16_t, 1, 16, BLayout::RowMajor, 1, DYNAMIC>;
    using TileU16_64 =
        Tile<TileType::Vec, uint16_t, 1, 64, BLayout::RowMajor, 1, DYNAMIC>;
    using TileU8_128 =
        Tile<TileType::Vec, uint8_t, 1, 128, BLayout::RowMajor, 1, DYNAMIC>;
    using TileF16_128 =
        Tile<TileType::Vec, half, 1, 128, BLayout::RowMajor, 1, DYNAMIC>;
    using TileF32_128 =
        Tile<TileType::Vec, float, 1, 128, BLayout::RowMajor, 1, DYNAMIC>;
    using TileI32_128 =
        Tile<TileType::Vec, int32_t, 1, 128, BLayout::RowMajor, 1, DYNAMIC>;
    using TileU32_128 =
        Tile<TileType::Vec, uint32_t, 1, 128, BLayout::RowMajor, 1, 128>;
    using TileU32_256 =
        Tile<TileType::Vec, uint32_t, 1, 256, BLayout::RowMajor, 1, DYNAMIC>;
    using TileU32_32 =
        Tile<TileType::Vec, uint32_t, 1, 32, BLayout::RowMajor, 1, DYNAMIC>;
    using TileI32_32 =
        Tile<TileType::Vec, int32_t, 1, 32, BLayout::RowMajor, 1, DYNAMIC>;
    using TileF32_32 =
        Tile<TileType::Vec, float, 1, 32, BLayout::RowMajor, 1, DYNAMIC>;
    using TileDb2D =
        Tile<TileType::Vec, float, 4, 8, BLayout::RowMajor, DYNAMIC, 8>;
    using TileDF16 =
        Tile<TileType::Vec, half, 1, 16, BLayout::RowMajor, 1, DYNAMIC>;
    using TileDF32 =
        Tile<TileType::Vec, float, 1, 16, BLayout::RowMajor, 1, DYNAMIC>;
    using TileDCol =
        Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, DYNAMIC, 1>;
    using TileU8_1K =
        Tile<TileType::Vec, uint8_t, 1, 1024, BLayout::RowMajor, 1, DYNAMIC>;
    using TileI8_1K =
        Tile<TileType::Vec, int8_t, 1, 1024, BLayout::RowMajor, 1, DYNAMIC>;
    using TileF16_1K =
        Tile<TileType::Vec, half, 1, 1024, BLayout::RowMajor, 1, DYNAMIC>;
    using TileF32_1K =
        Tile<TileType::Vec, float, 1, 1024, BLayout::RowMajor, 1, DYNAMIC>;
    using TileF32_2D =
        Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, DYNAMIC, 32>;
    using TileDbCol =
        Tile<TileType::Vec, float, 32, 1, BLayout::ColMajor, DYNAMIC, 1>;
    using TileTmp =
        Tile<TileType::Vec, uint8_t, 1, 32, BLayout::RowMajor, 1, 32>;

    TileW_U16 t_wu16;
    TASSIGN(t_wu16, ub_w_off);
    TileW_F16 t_wf16_raw;
    TASSIGN(t_wf16_raw, ub_w_off);
    TileLutG t_lut_g;
    TASSIGN(t_lut_g, kLutGrid);
    TileLutS t_lut_s;
    TASSIGN(t_lut_s, kLutSigns);
    TileTmp t_tmp;
    TASSIGN(t_tmp, kUbTmp);

    // 1. Grid decode on pure PIPE_V (u16 -> u8 -> i32 -> [2*g, 2*g+1] ->
    // TGATHER u32)
    TileIdx64 t_iq_b(nsub * 2u);
    TASSIGN(t_iq_b, kIdxQsB);
    TileIdx64 t_iq_c(nsub * 2u);
    TASSIGN(t_iq_c, kIdxCur);
    TileU16_64 t_qu16(nsub * 2u);
    TASSIGN(t_qu16, kQsU8);
    TileU8_128 t_qu8(ng8);
    TASSIGN(t_qu8, kQsU8);
    TileF16_128 t_qf16(ng8);
    TASSIGN(t_qf16, kQsF16);
    TileF32_128 t_qf32(ng8);
    TASSIGN(t_qf32, kQsF32);
    TileI32_128 t_qi32(ng8);
    TASSIGN(t_qi32, kGAll);
    TileU32_128 t_gall;
    TASSIGN(t_gall, kGAll);
    TileU32_128 t_gall_p1;
    TASSIGN(t_gall_p1, kGAllP1);
    TileLutS t_gsrc;
    TASSIGN(t_gsrc, kGAll);
    TileU32_256 t_pg(nw);
    TASSIGN(t_pg, kPermG);
    TileU32_256 t_gidx(nw);
    TASSIGN(t_gidx, kGridIdx);
    TileU32_256 t_gu32(nw);
    TASSIGN(t_gu32, kGridBytes);
    TileU8_1K t_gu8(nval);
    TASSIGN(t_gu8, kGridBytes);
    TileF16_1K t_gf16(nval);
    TASSIGN(t_gf16, kGridF16);
    TileF32_1K t_wf32_1d(nval);
    TASSIGN(t_wf32_1d, ub_dec_off);

    TADDS(t_iq_c, t_iq_b, hw_off);
    TGATHER(t_qu16, t_wu16, t_iq_c, t_tmp);
    TCVT(t_qf16, t_qu8, RoundMode::CAST_NONE);
    TCVT(t_qi32, t_qf16, RoundMode::CAST_TRUNC);
    TSHLS(t_gall, t_gall, 1u);
    TADDS(t_gall_p1, t_gall, 1u);
    TGATHER(t_gidx, t_gsrc, t_pg, t_tmp);
    TGATHER(t_gu32, t_lut_g, t_gidx, t_tmp);
    TCVT(t_gf16, t_gu8, RoundMode::CAST_NONE);

    // 2. Aux32 + d scales on pure PIPE_V
    TileIdx64 t_iaux_b(nsub * 2u);
    TASSIGN(t_iaux_b, kIdxAuxB);
    TileIdx64 t_iaux_c(nsub * 2u);
    TASSIGN(t_iaux_c, kIdxCur);
    TileU16_64 t_aux16(nsub * 2u);
    TASSIGN(t_aux16, kAuxU32);
    TileU32_32 t_aux32(nsub);
    TASSIGN(t_aux32, kAuxU32);
    TileU32_32 t_scu32(nsub);
    TASSIGN(t_scu32, kScU32);
    TileI32_32 t_sci32(nsub);
    TASSIGN(t_sci32, kScU32);
    TileF32_32 t_db_1d(nsub);
    TASSIGN(t_db_1d, kDbF32);
    TileDb2D t_db_2d(num_256);
    TASSIGN(t_db_2d, kDbF32);
    TileIdxD t_id_b(num_256);
    TASSIGN(t_id_b, kIdxDB);
    TileIdxD t_id_c(num_256);
    TASSIGN(t_id_c, kIdxCur);
    TileDF16 t_df16(num_256);
    TASSIGN(t_df16, kDF16);
    TileDF32 t_df32(num_256);
    TASSIGN(t_df32, kDF32);
    TileDCol t_dcol(num_256);
    TASSIGN(t_dcol, kDF32);

    TADDS(t_iaux_c, t_iaux_b, hw_off);
    TGATHER(t_aux16, t_wu16, t_iaux_c, t_tmp);
    TSHRS(t_scu32, t_aux32, 28u);
    TCVT(t_db_1d, t_sci32, RoundMode::CAST_NONE);
    TADDS(t_db_1d, t_db_1d, 0.5f);
    TMULS(t_db_1d, t_db_1d, 0.25f);

    TADDS(t_id_c, t_id_b, hw_off);
    TGATHER(t_df16, t_wf16_raw, t_id_c, t_tmp);
    TCVT(t_df32, t_df16, RoundMode::CAST_NONE);
    TROWEXPANDMUL(t_db_2d, t_db_2d, t_dcol);

    // 3. Signs on pure PIPE_V (zero Int64Gather!)
    TileU32_32 t_s0(nsub);
    TASSIGN(t_s0, kSAll);
    TileU32_32 t_s1(nsub);
    TASSIGN(t_s1, kSAll + 128);
    TileU32_32 t_s2(nsub);
    TASSIGN(t_s2, kSAll + 256);
    TileU32_32 t_s3(nsub);
    TASSIGN(t_s3, kSAll + 384);
    TileU32_128 t_sall;
    TASSIGN(t_sall, kSAll);
    TileU32_128 t_sall_p1;
    TASSIGN(t_sall_p1, kSAllP1);
    TileLutS t_ssrc;
    TASSIGN(t_ssrc, kSAll);
    TileU32_256 t_ps(nw);
    TASSIGN(t_ps, kPermS);
    TileU32_256 t_sidx(nw);
    TASSIGN(t_sidx, kSignIdx);
    TileU32_256 t_su32(nw);
    TASSIGN(t_su32, kSignBytes);
    TileI8_1K t_si8(nval);
    TASSIGN(t_si8, kSignBytes);
    TileF16_1K t_sf16(nval);
    TASSIGN(t_sf16, kSignF16);
    TileF32_1K t_sf32(nval);
    TASSIGN(t_sf32, kSignF32);
    TileF32_2D t_wf32_2d(nsub);
    TASSIGN(t_wf32_2d, ub_dec_off);
    TileDbCol t_dbcol(nsub);
    TASSIGN(t_dbcol, kDbF32);

    TANDS(t_s0, t_aux32, 0x7Fu);
    TSHRS(t_s1, t_aux32, 7u);
    TANDS(t_s1, t_s1, 0x7Fu);
    TSHRS(t_s2, t_aux32, 14u);
    TANDS(t_s2, t_s2, 0x7Fu);
    TSHRS(t_s3, t_aux32, 21u);
    TANDS(t_s3, t_s3, 0x7Fu);
    TSHLS(t_sall, t_sall, 1u);
    TADDS(t_sall_p1, t_sall, 1u);
    TGATHER(t_sidx, t_ssrc, t_ps, t_tmp);
    TGATHER(t_su32, t_lut_s, t_sidx, t_tmp);
    TCVT(t_sf16, t_si8, RoundMode::CAST_NONE);
    TMUL(t_gf16, t_gf16, t_sf16);
    TCVT(t_wf32_1d, t_gf16, RoundMode::CAST_NONE);
    TROWEXPANDMUL(t_wf32_2d, t_wf32_2d, t_dbcol);
  }
};

// ---------------------------------------------------------------------------
// 4. Double-buffered 56-core AIV Vectorized GEMV (+ optional fused MACaQ)
// ---------------------------------------------------------------------------
__aicore__ inline void issue_rows_load_u8(__gm__ uint8_t* w_gm,
                                          uint32_t r_start, uint32_t n_rows,
                                          uint32_t row_bytes, uint32_t ub_off,
                                          uint32_t& out_pad) {
  using TileU8 = Tile<TileType::Vec, uint8_t, 1, kMaxRowBytes,
                      BLayout::RowMajor, 1, DYNAMIC>;
  using GlobalU8 = GlobalTensor<uint8_t, Shape<1, 1, 1, 1, DYNAMIC>,
                                pto::Stride<1, 1, 1, 1, 1>>;
  uint64_t byte_start = static_cast<uint64_t>(r_start) * row_bytes;
  uint64_t aligned_start = byte_start & ~31ULL;
  uint32_t pad = static_cast<uint32_t>(byte_start - aligned_start);
  uint32_t total_bytes = n_rows * row_bytes;
  uint32_t load_bytes = (pad + total_bytes + 31u) & ~31u;
  out_pad = pad;
  TileU8 t_w(load_bytes);
  TASSIGN(t_w, ub_off);
  GlobalU8 g_w(w_gm + aligned_start, Shape<1, 1, 1, 1, DYNAMIC>(load_bytes),
               pto::Stride<1, 1, 1, 1, 1>());
  TLOAD(t_w, g_w);
}

__aicore__ inline void issue_row_load_u8(__gm__ uint8_t* w_gm, uint32_t r,
                                         uint32_t row_bytes, uint32_t ub_off,
                                         uint32_t& out_pad) {
  issue_rows_load_u8(w_gm, r, 1u, row_bytes, ub_off, out_pad);
}

#endif

template <typename Format>
__global__ AICORE void pto_block_gemv_kernel(
    __gm__ float* a_gm, __gm__ uint8_t* w_gm, __gm__ uint8_t* lut_gm,
    __gm__ uint8_t* ksigns_gm, __gm__ float* diag_gm, __gm__ float* out_gm,
    uint32_t n, uint32_t k, uint32_t hadamard_block) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__DAV_VEC__)

  uint32_t core = get_block_idx();
  uint32_t rows_per = (n + kNumCores - 1) / kNumCores;
  uint32_t r0 = core * rows_per;
  if (r0 >= n) return;
  uint32_t r1 = r0 + rows_per;
  if (r1 > n) r1 = n;
  uint32_t my_rows = r1 - r0;

  uint32_t n_256 = k / 256u;
  uint32_t row_bytes = n_256 * Format::kBytesPer256;

  using TileX =
      Tile<TileType::Vec, float, 1, kMaxK, BLayout::RowMajor, 1, DYNAMIC>;
  using TileU8 = Tile<TileType::Vec, uint8_t, 1, kMaxRowBytes,
                      BLayout::RowMajor, 1, DYNAMIC>;
  using TileVec1K = Tile<TileType::Vec, float, 1, kChunkMaxVals,
                         BLayout::RowMajor, 1, DYNAMIC>;
  using TileVec1KS = Tile<TileType::Vec, float, 1, kChunkMaxVals,
                          BLayout::RowMajor, 1, kChunkMaxVals>;
  using TileSum = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, 8>;
  using TileOut =
      Tile<TileType::Vec, float, 1, 1024, BLayout::RowMajor, 1, DYNAMIC>;
  using GlobalF32 = GlobalTensor<float, Shape<1, 1, 1, 1, DYNAMIC>,
                                 pto::Stride<1, 1, 1, 1, 1>>;
  using GlobalU8 = GlobalTensor<uint8_t, Shape<1, 1, 1, 1, DYNAMIC>,
                                pto::Stride<1, 1, 1, 1, 1>>;

  // 1. Load x[K] once into UB + optional fused MACaQ (diag + vectorized FWHT)
  TileX t_x(k);
  TASSIGN(t_x, kUbX);
  GlobalF32 g_x(a_gm, Shape<1, 1, 1, 1, DYNAMIC>(k),
                pto::Stride<1, 1, 1, 1, 1>());
  TLOAD(t_x, g_x);
  SYNC_PIPE(PIPE_MTE2, PIPE_V);

  if (diag_gm != nullptr) {
    // Temporarily reuse kUbScratch for diag[K]
    TileX t_d(k);
    TASSIGN(t_d, kUbScratch);
    GlobalF32 g_d(diag_gm, Shape<1, 1, 1, 1, DYNAMIC>(k),
                  pto::Stride<1, 1, 1, 1, 1>());
    TLOAD(t_d, g_d);
    SYNC_PIPE(PIPE_MTE2, PIPE_V);
    TMUL(t_x, t_x, t_d);
  }
  if (hadamard_block >= 32) {
    fwht_vec_ub(kUbX, kUbAcc, k, hadamard_block);
    SYNC_PIPE(PIPE_V, PIPE_S);
  }

  // 2. Initialize format LUTs & gather index tables in UB (after FWHT frees
  // kUbScratch!)
  Format::init_tables(lut_gm, ksigns_gm);

  uint32_t w_ub[2] = {kUbW0, kUbW1};
  uint32_t head_pad[2] = {0, 0};

  // Multi-row batched double-buffered TLOAD + 8-row batched TROWSUM (ZERO
  // PIPE_S in row loop!)
  uint32_t max_batch = (kMaxRowBytes - 64u) / row_bytes;
  if (max_batch > 8u) max_batch = 8u;
  if (max_batch < 1u) max_batch = 1u;

  uint32_t acc_len = (k < kChunkMaxVals) ? k : kChunkMaxVals;
  using TileAcc8 = Tile<TileType::Vec, float, 8, kChunkMaxVals,
                        BLayout::RowMajor, DYNAMIC, DYNAMIC>;
  using TileOut8 =
      Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, DYNAMIC, 1>;
  using TileTmp8 = Tile<TileType::Vec, float, 8, kChunkMaxVals,
                        BLayout::RowMajor, DYNAMIC, DYNAMIC>;

  // Prefetch first batch of rows
  uint32_t first_cnt = (my_rows < max_batch) ? my_rows : max_batch;
  issue_rows_load_u8(w_gm, r0, first_cnt, row_bytes, w_ub[0], head_pad[0]);

  uint32_t batch_idx = 0;
  uint32_t acc_pos = 0;
  uint32_t out_written = 0;

  for (uint32_t row_base = 0; row_base < my_rows;
       row_base += max_batch, ++batch_idx) {
    uint32_t cnt = my_rows - row_base;
    if (cnt > max_batch) cnt = max_batch;
    uint32_t slot = batch_idx & 1u;
    uint32_t next_slot = slot ^ 1u;

    SYNC_PIPE(PIPE_MTE2, PIPE_V);
    if (row_base + cnt < my_rows) {
      uint32_t next_cnt = my_rows - (row_base + cnt);
      if (next_cnt > max_batch) next_cnt = max_batch;
      issue_rows_load_u8(w_gm, r0 + row_base + cnt, next_cnt, row_bytes,
                         w_ub[next_slot], head_pad[next_slot]);
    }

    for (uint32_t j = 0; j < cnt; ++j) {
      uint32_t acc_off = kUbAcc + acc_pos * kChunkMaxVals * sizeof(float);
      TileVec1KS t_acc_zero;
      TASSIGN(t_acc_zero, acc_off);
      TEXPANDS(t_acc_zero, 0.0f);

      uint32_t cur_byte = head_pad[slot] + j * row_bytes;
      uint32_t done_256 = 0;
      while (done_256 < n_256) {
        uint32_t step = n_256 - done_256;
        if (step > kChunkMax256) step = kChunkMax256;
        uint32_t vals = step * 256u;

        Format::decode_chunks(w_ub[slot], cur_byte, step, kUbDec);

        TileVec1K t_dec(vals);
        TileVec1K t_xc(vals);
        TileVec1K t_acc(vals);
        TASSIGN(t_dec, kUbDec);
        TASSIGN(t_xc, kUbX + done_256 * 256u * sizeof(float));
        TASSIGN(t_acc, acc_off);
        TMULA(t_acc, t_dec, t_xc);

        cur_byte += step * Format::kBytesPer256;
        done_256 += step;
      }

      ++acc_pos;
      if (acc_pos == 8u) {
        TileAcc8 t_ar(8u, acc_len);
        TASSIGN(t_ar, kUbAcc);
        TileTmp8 t_tr(8u, acc_len);
        TASSIGN(t_tr, kUbDec);
        TileOut8 t_or(8u);
        TASSIGN(t_or, kUbOut + out_written * sizeof(float));
        TROWSUM(t_or, t_ar, t_tr);
        out_written += 8u;
        acc_pos = 0;
      }
    }
    // Ensure PIPE_V finishes reading w_ub[slot] before next_slot+1 overwrites
    // it
    SYNC_PIPE(PIPE_V, PIPE_MTE2);
  }

  if (acc_pos > 0u) {
    TileAcc8 t_ar(acc_pos, acc_len);
    TASSIGN(t_ar, kUbAcc);
    TileTmp8 t_tr(acc_pos, acc_len);
    TASSIGN(t_tr, kUbDec);
    TileOut8 t_or(acc_pos);
    TASSIGN(t_or, kUbOut + out_written * sizeof(float));
    TROWSUM(t_or, t_ar, t_tr);
  }

  SYNC_PIPE(PIPE_V, PIPE_MTE3);
  TileOut t_out(my_rows);
  TASSIGN(t_out, kUbOut);
  GlobalF32 g_out(out_gm + r0, Shape<1, 1, 1, 1, DYNAMIC>(my_rows),
                  pto::Stride<1, 1, 1, 1, 1>());
  TSTORE(g_out, t_out);

#endif
}

#if defined(__DAV_VEC__)

// ---------------------------------------------------------------------------
// 4b. Fused 56-core AIV Routed MoE GEMV (+ optional fused MACaQ)
//     Runs all top_k active experts in a SINGLE kernel launch!
//     a_stride == 0 -> shared input a[1, K] (gate/up); a_stride == K ->
//     a[top_k, K] (down) diag_stride == 0 -> shared diag[K]; diag_stride == K
//     -> per-expert diag[E, K]
// ---------------------------------------------------------------------------
#endif

template <typename Format>
__global__ AICORE void pto_block_gemv_routed_kernel(
    __gm__ float* a_gm, __gm__ uint8_t* w_gm, __gm__ int32_t* expert_ids_gm,
    __gm__ uint8_t* lut_gm, __gm__ uint8_t* ksigns_gm, __gm__ float* diag_gm,
    __gm__ float* out_gm, uint32_t top_k, uint32_t n, uint32_t k,
    uint32_t hadamard_block, uint32_t a_stride, uint32_t diag_stride) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__DAV_VEC__)
  uint32_t core = get_block_idx();
  uint32_t total_rows = top_k * n;
  uint32_t rows_per = (total_rows + kNumCores - 1) / kNumCores;
  uint32_t g0 = core * rows_per;
  if (g0 >= total_rows) return;
  uint32_t g1 = g0 + rows_per;
  if (g1 > total_rows) g1 = total_rows;
  uint32_t my_rows = g1 - g0;

  uint32_t n_256 = k / 256u;
  uint32_t row_bytes = n_256 * Format::kBytesPer256;
  uint64_t expert_bytes = static_cast<uint64_t>(n) * row_bytes;

  using TileX =
      Tile<TileType::Vec, float, 1, kMaxK, BLayout::RowMajor, 1, DYNAMIC>;
  using TileVec1K = Tile<TileType::Vec, float, 1, kChunkMaxVals,
                         BLayout::RowMajor, 1, DYNAMIC>;
  using TileVec1KS = Tile<TileType::Vec, float, 1, kChunkMaxVals,
                          BLayout::RowMajor, 1, kChunkMaxVals>;
  using TileSum = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, 8>;
  using TileOut =
      Tile<TileType::Vec, float, 1, 1024, BLayout::RowMajor, 1, DYNAMIC>;
  using GlobalF32 = GlobalTensor<float, Shape<1, 1, 1, 1, DYNAMIC>,
                                 pto::Stride<1, 1, 1, 1, 1>>;

  // Load expert_ids[top_k] (top_k <= 64) into scalar registers via GM read
  // Note: top_k is tiny (e.g. 4..16), cached in L2.
  uint32_t cur_slot_e = 0xFFFFFFFFu;
  uint32_t w_ub[2] = {kUbW0, kUbW1};
  uint32_t head_pad[2] = {0, 0};

  // Load & transform x once if both a and diag are shared across experts
  bool x_per_expert =
      (a_stride != 0) || (diag_gm != nullptr && diag_stride != 0);
  if (!x_per_expert) {
    TileX t_x(k);
    TASSIGN(t_x, kUbX);
    GlobalF32 g_x(a_gm, Shape<1, 1, 1, 1, DYNAMIC>(k),
                  pto::Stride<1, 1, 1, 1, 1>());
    TLOAD(t_x, g_x);
    SYNC_PIPE(PIPE_MTE2, PIPE_V);
    if (diag_gm != nullptr) {
      TileX t_d(k);
      TASSIGN(t_d, kUbScratch);
      GlobalF32 g_d(diag_gm, Shape<1, 1, 1, 1, DYNAMIC>(k),
                    pto::Stride<1, 1, 1, 1, 1>());
      TLOAD(t_d, g_d);
      SYNC_PIPE(PIPE_MTE2, PIPE_V);
      TMUL(t_x, t_x, t_d);
    }
    if (hadamard_block >= 32) {
      fwht_vec_ub(kUbX, kUbAcc, k, hadamard_block);
      SYNC_PIPE(PIPE_V, PIPE_S);
    }
    Format::init_tables(lut_gm, ksigns_gm);
  }

  // Helper to get GM row pointer for global row g
  uint32_t e0 = g0 / n;
  uint32_t r0 = g0 - e0 * n;
  int32_t eid0 = expert_ids_gm[e0];

  if (x_per_expert) {
    cur_slot_e = e0;
    TileX t_x(k);
    TASSIGN(t_x, kUbX);
    GlobalF32 g_x(a_gm + static_cast<uint64_t>(e0) * a_stride,
                  Shape<1, 1, 1, 1, DYNAMIC>(k), pto::Stride<1, 1, 1, 1, 1>());
    TLOAD(t_x, g_x);
    SYNC_PIPE(PIPE_MTE2, PIPE_V);
    if (diag_gm != nullptr) {
      TileX t_d(k);
      TASSIGN(t_d, kUbScratch);
      GlobalF32 g_d(diag_gm + static_cast<uint64_t>(eid0) * diag_stride,
                    Shape<1, 1, 1, 1, DYNAMIC>(k),
                    pto::Stride<1, 1, 1, 1, 1>());
      TLOAD(t_d, g_d);
      SYNC_PIPE(PIPE_MTE2, PIPE_V);
      TMUL(t_x, t_x, t_d);
    }
    if (hadamard_block >= 32) {
      fwht_vec_ub(kUbX, kUbAcc, k, hadamard_block);
      SYNC_PIPE(PIPE_V, PIPE_S);
    }
    Format::init_tables(lut_gm, ksigns_gm);
  }

  issue_row_load_u8(w_gm + static_cast<uint64_t>(eid0) * expert_bytes, r0,
                    row_bytes, w_ub[0], head_pad[0]);

  uint32_t r_acc_len = (k < kChunkMaxVals) ? k : kChunkMaxVals;
  uint32_t r_acc_pos = 0;
  uint32_t r_out_written = 0;
  using TileAcc8 = Tile<TileType::Vec, float, 8, kChunkMaxVals,
                        BLayout::RowMajor, DYNAMIC, DYNAMIC>;
  using TileOut8 =
      Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, DYNAMIC, 1>;
  using TileTmp8 = Tile<TileType::Vec, float, 8, kChunkMaxVals,
                        BLayout::RowMajor, DYNAMIC, DYNAMIC>;

  for (uint32_t i = 0; i < my_rows; ++i) {
    uint32_t g = g0 + i;
    uint32_t e_idx = g / n;
    uint32_t slot = i & 1u;
    uint32_t next_slot = slot ^ 1u;

    if (x_per_expert && e_idx != cur_slot_e) {
      cur_slot_e = e_idx;
      int32_t eid = expert_ids_gm[e_idx];
      SYNC_PIPE(PIPE_V, PIPE_MTE2);
      TileX t_x(k);
      TASSIGN(t_x, kUbX);
      GlobalF32 g_x(a_gm + static_cast<uint64_t>(e_idx) * a_stride,
                    Shape<1, 1, 1, 1, DYNAMIC>(k),
                    pto::Stride<1, 1, 1, 1, 1>());
      TLOAD(t_x, g_x);
      SYNC_PIPE(PIPE_MTE2, PIPE_V);
      if (diag_gm != nullptr) {
        TileX t_d(k);
        TASSIGN(t_d, kUbScratch);
        GlobalF32 g_d(diag_gm + static_cast<uint64_t>(eid) * diag_stride,
                      Shape<1, 1, 1, 1, DYNAMIC>(k),
                      pto::Stride<1, 1, 1, 1, 1>());
        TLOAD(t_d, g_d);
        SYNC_PIPE(PIPE_MTE2, PIPE_V);
        TMUL(t_x, t_x, t_d);
      }
      if (hadamard_block >= 32) {
        fwht_vec_ub(kUbX, kUbScratch, k, hadamard_block);
        SYNC_PIPE(PIPE_V, PIPE_S);
      }
      Format::init_tables(lut_gm, ksigns_gm);
    }

    SYNC_PIPE(PIPE_MTE2, PIPE_V);
    if (i + 1 < my_rows) {
      uint32_t gn = g + 1;
      uint32_t en = gn / n;
      uint32_t rn = gn - en * n;
      int32_t eidn = expert_ids_gm[en];
      issue_row_load_u8(w_gm + static_cast<uint64_t>(eidn) * expert_bytes, rn,
                        row_bytes, w_ub[next_slot], head_pad[next_slot]);
    }

    uint32_t r_acc_off = kUbAcc + r_acc_pos * kChunkMaxVals * sizeof(float);
    TileVec1KS t_acc_zero;
    TASSIGN(t_acc_zero, r_acc_off);
    TEXPANDS(t_acc_zero, 0.0f);

    uint32_t cur_byte = head_pad[slot];
    uint32_t done_256 = 0;
    while (done_256 < n_256) {
      uint32_t step = n_256 - done_256;
      if (step > kChunkMax256) step = kChunkMax256;
      uint32_t vals = step * 256u;

      Format::decode_chunks(w_ub[slot], cur_byte, step, kUbDec);

      TileVec1K t_dec(vals);
      TileVec1K t_xc(vals);
      TileVec1K t_acc(vals);
      TASSIGN(t_dec, kUbDec);
      TASSIGN(t_xc, kUbX + done_256 * 256u * sizeof(float));
      TASSIGN(t_acc, r_acc_off);
      TMULA(t_acc, t_dec, t_xc);

      cur_byte += step * Format::kBytesPer256;
      done_256 += step;
    }

    ++r_acc_pos;
    if (r_acc_pos == 8u) {
      TileAcc8 t_ar(8u, r_acc_len);
      TASSIGN(t_ar, kUbAcc);
      TileTmp8 t_tr(8u, r_acc_len);
      TASSIGN(t_tr, kUbDec);
      TileOut8 t_or(8u);
      TASSIGN(t_or, kUbOut + r_out_written * sizeof(float));
      TROWSUM(t_or, t_ar, t_tr);
      r_out_written += 8u;
      r_acc_pos = 0;
    }
    SYNC_PIPE(PIPE_V, PIPE_MTE2);
  }

  if (r_acc_pos > 0u) {
    TileAcc8 t_ar(r_acc_pos, r_acc_len);
    TASSIGN(t_ar, kUbAcc);
    TileTmp8 t_tr(r_acc_pos, r_acc_len);
    TASSIGN(t_tr, kUbDec);
    TileOut8 t_or(r_acc_pos);
    TASSIGN(t_or, kUbOut + r_out_written * sizeof(float));
    TROWSUM(t_or, t_ar, t_tr);
  }

  SYNC_PIPE(PIPE_V, PIPE_MTE3);
  TileOut t_out(my_rows);
  TASSIGN(t_out, kUbOut);
  GlobalF32 g_out(out_gm + g0, Shape<1, 1, 1, 1, DYNAMIC>(my_rows),
                  pto::Stride<1, 1, 1, 1, 1>());
  TSTORE(g_out, t_out);
#endif
}

#if defined(__DAV_VEC__)

// ---------------------------------------------------------------------------
// 5. Vectorized 56-core AIV Dequantize Kernel (FP32 / BF16) for M > 1 prefill
// ---------------------------------------------------------------------------
#endif

template <typename Format, bool kOutBf16>
__global__ AICORE void pto_block_dequant_kernel(__gm__ uint8_t* w_gm,
                                                __gm__ uint8_t* lut_gm,
                                                __gm__ uint8_t* ksigns_gm,
                                                __gm__ void* out_gm, uint32_t n,
                                                uint32_t k) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__DAV_VEC__)

  uint32_t core = get_block_idx();
  uint32_t rows_per = (n + kNumCores - 1) / kNumCores;
  uint32_t r0 = core * rows_per;
  if (r0 >= n) return;
  uint32_t r1 = r0 + rows_per;
  if (r1 > n) r1 = n;

  uint32_t n_256 = k / 256u;
  uint32_t row_bytes = n_256 * Format::kBytesPer256;

  Format::init_tables(lut_gm, ksigns_gm);

  using TileU8 = Tile<TileType::Vec, uint8_t, 1, kMaxRowBytes,
                      BLayout::RowMajor, 1, DYNAMIC>;
  using TileVec1K = Tile<TileType::Vec, float, 1, kChunkMaxVals,
                         BLayout::RowMajor, 1, DYNAMIC>;
  using TileBf1K = Tile<TileType::Vec, bfloat16_t, 1, kChunkMaxVals,
                        BLayout::RowMajor, 1, DYNAMIC>;
  using GlobalU8 = GlobalTensor<uint8_t, Shape<1, 1, 1, 1, DYNAMIC>,
                                pto::Stride<1, 1, 1, 1, 1>>;
  using GlobalF32 = GlobalTensor<float, Shape<1, 1, 1, 1, DYNAMIC>,
                                 pto::Stride<1, 1, 1, 1, 1>>;
  using GlobalBF16 = GlobalTensor<bfloat16_t, Shape<1, 1, 1, 1, DYNAMIC>,
                                  pto::Stride<1, 1, 1, 1, 1>>;

  for (uint32_t r = r0; r < r1; ++r) {
    uint64_t byte_start = static_cast<uint64_t>(r) * row_bytes;
    uint64_t aligned_start = byte_start & ~31ULL;
    uint32_t pad = static_cast<uint32_t>(byte_start - aligned_start);
    uint32_t load_bytes = (pad + row_bytes + 31u) & ~31u;

    TileU8 t_w(load_bytes);
    TASSIGN(t_w, kUbW0);
    GlobalU8 g_w(w_gm + aligned_start, Shape<1, 1, 1, 1, DYNAMIC>(load_bytes),
                 pto::Stride<1, 1, 1, 1, 1>());
    TLOAD(t_w, g_w);
    SYNC_PIPE(PIPE_MTE2, PIPE_V);

    uint32_t cur_byte = pad;
    uint32_t done_256 = 0;
    while (done_256 < n_256) {
      uint32_t step = n_256 - done_256;
      if (step > kChunkMax256) step = kChunkMax256;
      uint32_t vals = step * 256u;

      Format::decode_chunks(kUbW0, cur_byte, step, kUbDec);

      uint64_t out_off = static_cast<uint64_t>(r) * k + done_256 * 256u;
      if constexpr (kOutBf16) {
        TileVec1K t_f(vals);
        TASSIGN(t_f, kUbDec);
        TileBf1K t_b(vals);
        TASSIGN(t_b, kUbAcc);
        TCVT(t_b, t_f, RoundMode::CAST_RINT);
        SYNC_PIPE(PIPE_V, PIPE_MTE3);
        GlobalBF16 g_o(reinterpret_cast<__gm__ bfloat16_t*>(out_gm) + out_off,
                       Shape<1, 1, 1, 1, DYNAMIC>(vals),
                       pto::Stride<1, 1, 1, 1, 1>());
        TSTORE(g_o, t_b);
        SYNC_PIPE(PIPE_MTE3, PIPE_V);
      } else {
        TileVec1K t_f(vals);
        TASSIGN(t_f, kUbDec);
        SYNC_PIPE(PIPE_V, PIPE_MTE3);
        GlobalF32 g_o(reinterpret_cast<__gm__ float*>(out_gm) + out_off,
                      Shape<1, 1, 1, 1, DYNAMIC>(vals),
                      pto::Stride<1, 1, 1, 1, 1>());
        TSTORE(g_o, t_f);
        SYNC_PIPE(PIPE_MTE3, PIPE_V);
      }

      cur_byte += step * Format::kBytesPer256;
      done_256 += step;
    }
    SYNC_PIPE(PIPE_MTE3, PIPE_MTE2);
  }

#endif
}

#if defined(__DAV_VEC__)

#endif  // __DAV_VEC__

// ---------------------------------------------------------------------------
// C Launchers
// ---------------------------------------------------------------------------
#endif  // defined(REGISTER_BASE)

extern "C" {

void pto_launch_macaq_hadamard_bf16(uint32_t blockDim, void* stream, void* x,
                                    void* diag, void* out, uint32_t m,
                                    uint32_t k, uint32_t block_size) {
#if defined(REGISTER_BASE)
  pto_macaq_hadamard_kernel<true><<<blockDim, nullptr, stream>>>(
      x, reinterpret_cast<float*>(diag), out, m, k, block_size);
#else
  (void)blockDim;
  (void)stream;
  (void)x;
  (void)diag;
  (void)out;
  (void)m;
  (void)k;
  (void)block_size;
#endif
}

void pto_launch_macaq_hadamard_f32(uint32_t blockDim, void* stream, void* x,
                                   void* diag, void* out, uint32_t m,
                                   uint32_t k, uint32_t block_size) {
#if defined(REGISTER_BASE)
  pto_macaq_hadamard_kernel<false><<<blockDim, nullptr, stream>>>(
      x, reinterpret_cast<float*>(diag), out, m, k, block_size);
#else
  (void)blockDim;
  (void)stream;
  (void)x;
  (void)diag;
  (void)out;
  (void)m;
  (void)k;
  (void)block_size;
#endif
}

#if defined(REGISTER_BASE)
#define PTO_DEFINE_BLOCK_LAUNCHERS(SUFFIX, FMT_TYPE)                          \
  void pto_launch_block_gemv_##SUFFIX(                                        \
      uint32_t blockDim, void* stream, void* a, void* w, void* lut,           \
      void* ksigns, void* diag, void* out, uint32_t n, uint32_t k,            \
      uint32_t hadamard_block) {                                              \
    pto_block_gemv_kernel<FMT_TYPE><<<blockDim, nullptr, stream>>>(           \
        reinterpret_cast<float*>(a), reinterpret_cast<uint8_t*>(w),           \
        reinterpret_cast<uint8_t*>(lut), reinterpret_cast<uint8_t*>(ksigns),  \
        reinterpret_cast<float*>(diag), reinterpret_cast<float*>(out), n, k,  \
        hadamard_block);                                                      \
  }                                                                           \
  void pto_launch_block_gemv_routed_##SUFFIX(                                 \
      uint32_t blockDim, void* stream, void* a, void* w, void* expert_ids,    \
      void* lut, void* ksigns, void* diag, void* out, uint32_t top_k,         \
      uint32_t n, uint32_t k, uint32_t hadamard_block, uint32_t a_stride,     \
      uint32_t diag_stride) {                                                 \
    pto_block_gemv_routed_kernel<FMT_TYPE><<<blockDim, nullptr, stream>>>(    \
        reinterpret_cast<float*>(a), reinterpret_cast<uint8_t*>(w),           \
        reinterpret_cast<int32_t*>(expert_ids),                               \
        reinterpret_cast<uint8_t*>(lut), reinterpret_cast<uint8_t*>(ksigns),  \
        reinterpret_cast<float*>(diag), reinterpret_cast<float*>(out), top_k, \
        n, k, hadamard_block, a_stride, diag_stride);                         \
  }                                                                           \
  void pto_launch_block_dequant_f32_##SUFFIX(                                 \
      uint32_t blockDim, void* stream, void* w, void* lut, void* ksigns,      \
      void* out, uint32_t n, uint32_t k) {                                    \
    pto_block_dequant_kernel<FMT_TYPE, false><<<blockDim, nullptr, stream>>>( \
        reinterpret_cast<uint8_t*>(w), reinterpret_cast<uint8_t*>(lut),       \
        reinterpret_cast<uint8_t*>(ksigns), out, n, k);                       \
  }                                                                           \
  void pto_launch_block_dequant_bf16_##SUFFIX(                                \
      uint32_t blockDim, void* stream, void* w, void* lut, void* ksigns,      \
      void* out, uint32_t n, uint32_t k) {                                    \
    pto_block_dequant_kernel<FMT_TYPE, true><<<blockDim, nullptr, stream>>>(  \
        reinterpret_cast<uint8_t*>(w), reinterpret_cast<uint8_t*>(lut),       \
        reinterpret_cast<uint8_t*>(ksigns), out, n, k);                       \
  }
#else
#define PTO_DEFINE_BLOCK_LAUNCHERS(SUFFIX, FMT_TYPE)                           \
  void pto_launch_block_gemv_##SUFFIX(uint32_t, void*, void*, void*, void*,    \
                                      void*, void*, void*, uint32_t, uint32_t, \
                                      uint32_t) {}                             \
  void pto_launch_block_gemv_routed_##SUFFIX(                                  \
      uint32_t, void*, void*, void*, void*, void*, void*, void*, void*,        \
      uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) {}           \
  void pto_launch_block_dequant_f32_##SUFFIX(                                  \
      uint32_t, void*, void*, void*, void*, void*, uint32_t, uint32_t) {}      \
  void pto_launch_block_dequant_bf16_##SUFFIX(                                 \
      uint32_t, void*, void*, void*, void*, void*, uint32_t, uint32_t) {}
#endif

PTO_DEFINE_BLOCK_LAUNCHERS(q8_0, FormatQ8_0)
PTO_DEFINE_BLOCK_LAUNCHERS(iq4_nl, FormatIQ4_NL)
PTO_DEFINE_BLOCK_LAUNCHERS(q6_K, FormatQ6_K)
PTO_DEFINE_BLOCK_LAUNCHERS(iq3_xxs, FormatIQ3_XXS)
PTO_DEFINE_BLOCK_LAUNCHERS(iq2_xxs, FormatIQ2_XXS)

#undef PTO_DEFINE_BLOCK_LAUNCHERS

}  // extern "C"
