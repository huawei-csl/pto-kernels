/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
All rights reserved.

See LICENSE in the root of the software repository:
https://github.com/huawei-csl/pto-kernels/
for the full License text.
*/

// Native Ascend 950 (A5) Routed MXFP4 MoE Experts in 100% PTO-ISA
// (<pto/pto-inst.hpp>):
//   - Stage 1 (Mix 1 AIC : 2 AIV, dav-c310): pto_mxfp4_routed_gate_kernel
//   (W1/W3 gate+up, BN=64)
//   - Stage 2 (Vec, dav-c310-vec): pto_mxfp4_routed_swiglu_quant_kernel (TQUANT
//   NV MXFP8)
//   - Stage 3 (Mix 1 AIC : 2 AIV, dav-c310):
//   pto_mxfp4_routed_down_kernel<64/128> (W2 down)
//
// Build recipe:
//   bisheng -xcce --cce-aicore-arch=dav-c310     -DDESKINFER_BUILD_MIX -O2
//   -std=c++17 -fPIC ... -c -o mix.o bisheng -xcce
//   --cce-aicore-arch=dav-c310-vec -DDESKINFER_BUILD_VEC -O2 -std=c++17 -fPIC
//   ... -c -o vec.o bisheng -shared -fPIC --cce-fatobj-link mix.o vec.o -o
//   libpto_pypto_mxfp4_routed.so
#include <cstdint>

#include "kernel_utils.h"

using namespace pto;

#if defined(REGISTER_BASE)

namespace {

constexpr uint32_t kNumCores = 28;
constexpr uint32_t kL1Bytes = 512 * 1024;
constexpr uint32_t kL0ABytes = 64 * 1024;
constexpr uint32_t kL0BBytes = 64 * 1024;
constexpr uint32_t kL0CBytes = 256 * 1024;
constexpr uint32_t kUbBytes = 256 * 1024;

// DeskInfer v3 swiglu-fp4 slot byte offsets (18,800,640 bytes/slot)
constexpr uint64_t kOffW1Weight = 0;
constexpr uint64_t kOffW1Scale = 5898240;
constexpr uint64_t kOffW2Weight = 6266880;
constexpr uint64_t kOffW2Scale = 12165120;
constexpr uint64_t kOffW3Weight = 12533760;
constexpr uint64_t kOffW3Scale = 18432000;

constexpr uint32_t kGateN = 2304;
constexpr uint32_t kGateK = 5120;
constexpr uint32_t kDownN = 5120;
constexpr uint32_t kDownK = 2304;
constexpr uint32_t kHiddenSfaStrideBytes =
    96;  // 32B-aligned, covers 72 E8M0 scale bytes

__aicore__ constexpr uint32_t aligned_up(uint32_t x, uint32_t a) {
  return ((x + a - 1) / a) * a;
}

#if defined(__DAV_CUBE__) || defined(__DAV_VEC__)
template <pipe_t kSrc, pipe_t kDst, uint32_t kCount, uint32_t kBase = 0>
__aicore__ inline void init_flags() {
#pragma unroll
  for (uint32_t i = 0; i < kCount; ++i) {
    set_flag(kSrc, kDst, static_cast<event_t>(kBase + i));
  }
}

template <pipe_t kSrc, pipe_t kDst, uint32_t kCount, uint32_t kBase = 0>
__aicore__ inline void drain_flags() {
#pragma unroll
  for (uint32_t i = 0; i < kCount; ++i) {
    wait_flag(kSrc, kDst, static_cast<event_t>(kBase + i));
  }
}
#endif

// =========================================================================
// PART 1: MIX (1 AIC : 2 AIV) STAGE 1 (GATE+UP) & STAGE 3 (DOWN)
// =========================================================================
#if !defined(DESKINFER_BUILD_VEC)

#if defined(__DAV_VEC__)
// Build 256-byte LUT mapping each 4-bit E2M1 code (repeated 16x) to exact 8-bit
// E4M3FN byte.
__aicore__ inline void build_fp4_to_fp8_lut(__ubuf__ uint8_t* lut) {
  __VEC_SCOPE__ {
    const MaskReg mask = pset_b8(PAT_ALL);
    vector_s8 arange;
    vector_u8 values, mag_mask, sign_mask, zero, half_val, mag, sign;
    vci(arange, static_cast<int8_t>(0), INC_ORDER);
    vbr(mag_mask, static_cast<uint8_t>(0x07));
    vbr(sign_mask, static_cast<uint8_t>(0x08));
    vbr(zero, static_cast<uint8_t>(0x00));
    vbr(half_val, static_cast<uint8_t>(0x30));

    vand(mag, (vector_u8&)arange, mag_mask, mask, MODE_ZEROING);
    vshls(values, mag, 2, mask, MODE_ZEROING);
    vadds(values, values, static_cast<uint8_t>(0x30), mask, MODE_ZEROING);

    MaskReg is_zero, is_one;
    vcmps_eq(is_zero, mag, static_cast<uint8_t>(0), mask);
    vcmps_eq(is_one, mag, static_cast<uint8_t>(1), mask);
    vsel(values, zero, values, is_zero);
    vsel(values, half_val, values, is_one);

    vand(sign, (vector_u8&)arange, sign_mask, mask, MODE_ZEROING);
    vshls(sign, sign, 4, mask, MODE_ZEROING);
    vor(values, values, sign, mask, MODE_ZEROING);
    vsts(values, lut, 0, NORM_B8, mask);
  }
}

// Convert a kColBytes FP4 slice (256 B -> BK=512, or 128 B -> BK=256) from
// row-major UB [kRows, kRowBytes] into [kColBytes/16 col_groups, kRows, 32] FP8
// NZ in UB.
template <uint32_t kRows, uint32_t kRowBytes, uint32_t kColBytes>
__aicore__ inline void deq_fp4_slice_nd2nz(__ubuf__ uint8_t* src,
                                           __ubuf__ uint8_t* lut,
                                           __ubuf__ uint8_t* dst) {
  static_assert(kColBytes == 128 || kColBytes == 256);
  static_assert(kRowBytes % 32 == 0);
  __VEC_SCOPE__ {
    const MaskReg mask = pset_b8(PAT_ALL);
    vector_u8 table;
    vlds(table, lut, 0, NORM);
    __ubuf__ uint8_t* sp = src;
    __ubuf__ uint8_t* dp0 = dst;
    __ubuf__ uint8_t* dp1 = dst + kRows * 256;
    // vsstb stride config: upper 16 bits = block_stride (kRows in 32B units),
    // lower 16 bits = repeat_stride (1 in 32B units -> POST_UPDATE += 32B/row)
    constexpr int32_t kStCfg = static_cast<int32_t>((kRows << 16) | 1u);

    for (uint16_t r = 0; r < static_cast<uint16_t>(kRows); ++r) {
      vector_u8 bytes, high, low_fp8, high_fp8, out0, out1;
      vlds(bytes, sp, static_cast<int32_t>(kRowBytes), NORM, POST_UPDATE);
      vshrs(high, bytes, 4, mask, MODE_ZEROING);
      vselr(low_fp8, table, bytes);
      vselr(high_fp8, table, high);
      vintlv(out0, out1, low_fp8, high_fp8);
      vsstb(out0, dp0, kStCfg, mask, POST_UPDATE);
      if constexpr (kColBytes == 256) {
        vsstb(out1, dp1, kStCfg, mask, POST_UPDATE);
      }
    }
  }
}
#endif

// ---- Gate+Up helpers (no lambdas inside __aicore__) ----
#if defined(__DAV_CUBE__)
template <uint32_t BN, uint32_t kSfK, uintptr_t kL1SfBBase,
          uint32_t kL1SfBStride, uint32_t kSfEventBase>
__aicore__ inline void prefetch_gate_sfb(__gm__ uint8_t* const slots[6],
                                         uint32_t blk_id, uint32_t stage) {
  constexpr uint32_t kNBlocksPerMat = kGateN / BN;
  constexpr uint32_t kBlocksPerExpert = 2 * kNBlocksPerMat;
  using L1SfBTile = Tile<TileType::Mat, float8_e8m0_t, kSfK, BN,
                         BLayout::ColMajor, kSfK, BN, SLayout::ColMajor, 32>;

  const uint32_t e = blk_id / kBlocksPerExpert;
  const uint32_t rem = blk_id - e * kBlocksPerExpert;
  const uint32_t is_w3 = (rem >= kNBlocksPerMat) ? 1u : 0u;
  const uint32_t n_idx = (is_w3 ? (rem - kNBlocksPerMat) : rem) * BN;

  __gm__ float8_e8m0_t* sfb_base =
      reinterpret_cast<__gm__ float8_e8m0_t*>(
          slots[e] + (is_w3 ? kOffW3Scale : kOffW1Scale)) +
      static_cast<uint64_t>(n_idx) * kSfK;

  const event_t sf_ev = static_cast<event_t>(kSfEventBase + stage);
  wait_flag(PIPE_MTE1, PIPE_MTE2, sf_ev);
  L1SfBTile l1_sfb;
  TASSIGN(l1_sfb, kL1SfBBase + stage * kL1SfBStride);
  // DeskInfer v3 slot scales are stored [N, K/64, 2] -> Layout::MX_B_DN with
  // gStride2 = kSfK bytes
  GlobalTensor<float8_e8m0_t, Shape<1, 1, kSfK / 2, BN, 2>,
               pto::Stride<kSfK * BN, kSfK * BN, kSfK, 2, 1>,
               pto::Layout::MX_B_DN>
      g_sfb(sfb_base);
  TLOAD<TLoadL2Hint::NotAllocKeep>(l1_sfb, g_sfb);
  set_flag(PIPE_MTE2, PIPE_MTE1, sf_ev);
}
#endif

#if defined(__DAV_VEC__)
template <uint32_t BN, uint32_t kRows, uint32_t kRowBytes, uintptr_t kUbFp4Base,
          uint32_t kFp4StageBytes>
__aicore__ inline void prefetch_gate_fp4(__gm__ uint8_t* const slots[6],
                                         uint32_t blk_id, uint32_t row_start,
                                         uint32_t stage) {
  constexpr uint32_t kNBlocksPerMat = kGateN / BN;
  constexpr uint32_t kBlocksPerExpert = 2 * kNBlocksPerMat;
  using TileFp4 = Tile<TileType::Vec, uint8_t, kRows, kRowBytes,
                       BLayout::RowMajor, kRows, kRowBytes>;

  const uint32_t e = blk_id / kBlocksPerExpert;
  const uint32_t rem = blk_id - e * kBlocksPerExpert;
  const uint32_t is_w3 = (rem >= kNBlocksPerMat) ? 1u : 0u;
  const uint32_t n_idx =
      (is_w3 ? (rem - kNBlocksPerMat) : rem) * BN + row_start;
  __gm__ uint8_t* w_src = slots[e] + (is_w3 ? kOffW3Weight : kOffW1Weight) +
                          static_cast<uint64_t>(n_idx) * kRowBytes;

  const event_t fp4_ev = static_cast<event_t>(stage);
  wait_flag(PIPE_V, PIPE_MTE2, fp4_ev);
  TileFp4 t_fp4;
  TASSIGN(t_fp4, kUbFp4Base + stage * kFp4StageBytes);
  GlobalTensor<uint8_t, Shape<1, 1, 1, kRows, kRowBytes>,
               pto::Stride<kRows * kRowBytes, kRows * kRowBytes,
                           kRows * kRowBytes, kRowBytes, 1>>
      g_fp4(w_src);
  TLOAD<TLoadL2Hint::NotAllocKeep>(t_fp4, g_fp4);
  set_flag(PIPE_MTE2, PIPE_V, fp4_ev);
}
#endif

// Stage 1: Routed Gate+Up MXFP8 x FP4 GEMV across 1..6 resident experts (Mix
// 1:2).
__global__ __mix__(1, 2) AICORE void pto_mxfp4_routed_gate_kernel(
    __gm__ float8_e4m3_t* gm_a, __gm__ float8_e8m0_t* gm_sfa,
    __gm__ bfloat16_t* gm_gate_up, int32_t count, __gm__ uint8_t* s0,
    __gm__ uint8_t* s1, __gm__ uint8_t* s2, __gm__ uint8_t* s3,
    __gm__ uint8_t* s4, __gm__ uint8_t* s5) {
  __gm__ uint8_t* slots[6] = {s0, s1, s2, s3, s4, s5};

  constexpr uint32_t BN = 64;
  constexpr uint32_t BK = 512;
  constexpr uint32_t MK = 128;
  constexpr uint32_t kL1Stages = 4;
  constexpr uint32_t kL0Stages = 2;
  constexpr uint32_t kL1SfStages = 2;
  constexpr uint32_t kSfK = kGateK / 32;                     // 160 E8M0 bytes
  constexpr uint32_t kSfBK = BK / 32;                        // 16
  constexpr uint32_t kSfMK = MK / 32;                        // 4
  constexpr uint32_t kSubK = BK / MK;                        // 4
  constexpr uint32_t kNumKBlocks = kGateK / BK;              // 10
  constexpr uint32_t kNBlocksPerMat = kGateN / BN;           // 36
  constexpr uint32_t kBlocksPerExpert = 2 * kNBlocksPerMat;  // 72

  constexpr uintptr_t kL1ABase = 0;
  constexpr uint32_t kL1AStride = aligned_up(16 * BK, 512);  // 8 KB
  constexpr uintptr_t kL1SfABase = kL1ABase + kNumKBlocks * kL1AStride;
  constexpr uint32_t kL1SfASize = aligned_up(16 * kSfK, 512);  // 2560 B
  constexpr uintptr_t kL1BBase = kL1SfABase + kL1SfASize;
  constexpr uint32_t kL1BStride = aligned_up(BN * BK, 512);  // 32 KB
  constexpr uintptr_t kL1SfBBase = kL1BBase + kL1Stages * kL1BStride;
  constexpr uint32_t kL1SfBStride = aligned_up(BN * kSfK, 512);  // 10240 B
  static_assert(kL1SfBBase + kL1SfStages * kL1SfBStride <= kL1Bytes,
                "L1 overflow");

  const uint32_t total_blocks = static_cast<uint32_t>(count) * kBlocksPerExpert;
  const uint32_t core_id = get_block_idx();

#if defined(__DAV_CUBE__)
  using L1ATile = Tile<TileType::Mat, float8_e4m3_t, 16, BK, BLayout::ColMajor,
                       1, BK, SLayout::RowMajor, TileConfig::fractalABSize>;
  using L1SfATile = Tile<TileType::Mat, float8_e8m0_t, 16, kSfK,
                         BLayout::RowMajor, 1, kSfK, SLayout::RowMajor, 32>;
  using L1BTile = Tile<TileType::Mat, float8_e4m3_t, BK, BN, BLayout::RowMajor,
                       BK, BN, SLayout::ColMajor, TileConfig::fractalABSize>;
  using L1SfBTile = Tile<TileType::Mat, float8_e8m0_t, kSfK, BN,
                         BLayout::ColMajor, kSfK, BN, SLayout::ColMajor, 32>;

  using L0ATile = TileLeft<float8_e4m3_t, 16, MK, 16, MK>;
  using L0BTile = TileRight<float8_e4m3_t, MK, BN, MK, BN>;
  using L0SfATile = TileLeftScale<float8_e8m0_t, 16, kSfMK, 16, kSfMK>;
  using L0SfBTile = TileRightScale<float8_e8m0_t, kSfMK, BN, kSfMK, BN>;
  using L0CTile = TileAcc<float, 16, BN, 1, BN>;

  constexpr uint32_t kL0AStride = 16 * MK;
  constexpr uint32_t kL0BStride = BN * MK;
  constexpr uint32_t kL0SfAStride = kL0AStride / 16;
  constexpr uint32_t kL0SfBStride = kL0BStride / 16;
  constexpr uint32_t kSfEventBase = 2;

  if (core_id < total_blocks) {
    for (uint32_t kb = 0; kb < kNumKBlocks; ++kb) {
      L1ATile l1_a;
      TASSIGN(l1_a, kL1ABase + kb * kL1AStride);
      GlobalTensor<float8_e4m3_t, Shape<1, 1, 1, 1, BK>,
                   pto::Stride<kGateK, kGateK, kGateK, kGateK, 1>>
          g_a(gm_a + kb * BK);
      TLOAD<TLoadL2Hint::NormalLastVictim>(l1_a, g_a);
    }
    {
      L1SfATile l1_sfa;
      TASSIGN(l1_sfa, kL1SfABase);
      GlobalTensor<float8_e8m0_t, Shape<1, 1, 1, kSfK / 2, 2>,
                   pto::Stride<kSfK, kSfK, 2, 2, 1>, pto::Layout::MX_A_ND>
          g_sfa(gm_sfa);
      TLOAD<TLoadL2Hint::NormalLastVictim>(l1_sfa, g_sfa);
    }
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
  }

  init_flags<PIPE_M, PIPE_MTE1, kL0Stages, 0>();
  init_flags<PIPE_MTE1, PIPE_MTE2, kL1SfStages, kSfEventBase>();
  init_flags<PIPE_FIX, PIPE_M, 1, 0>();
#pragma unroll
  for (uint32_t i = 0; i < kL1Stages; ++i) {
    set_intra_block(PIPE_MTE1, static_cast<uint8_t>(i));
    set_intra_block(PIPE_MTE1, static_cast<uint8_t>(i + 16));
  }

  uint32_t l1_s = 0;
  uint32_t sf_s = 0;
  uint32_t l0_s = 0;

  if (core_id < total_blocks) {
    prefetch_gate_sfb<BN, kSfK, kL1SfBBase, kL1SfBStride, kSfEventBase>(
        slots, core_id, 0);
  }

  for (uint32_t blk = core_id; blk < total_blocks; blk += kNumCores) {
    const uint32_t next_blk = blk + kNumCores;
    const uint32_t next_sf_s = sf_s ^ 1u;
    if (next_blk < total_blocks) {
      prefetch_gate_sfb<BN, kSfK, kL1SfBBase, kL1SfBStride, kSfEventBase>(
          slots, next_blk, next_sf_s);
    }

    const uint32_t e = blk / kBlocksPerExpert;
    const uint32_t rem = blk - e * kBlocksPerExpert;
    const uint32_t is_w3 = (rem >= kNBlocksPerMat) ? 1u : 0u;
    const uint32_t n_idx = (is_w3 ? (rem - kNBlocksPerMat) : rem) * BN;
    __gm__ bfloat16_t* d_base =
        gm_gate_up + (static_cast<uint64_t>(e) * 2 + is_w3) * kGateN + n_idx;

    const event_t sf_ev = static_cast<event_t>(kSfEventBase + sf_s);
    wait_flag(PIPE_MTE2, PIPE_MTE1, sf_ev);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);

    L0CTile l0_c;
    TASSIGN(l0_c, 0);
    L1SfATile l1_sfa;
    TASSIGN(l1_sfa, kL1SfABase);
    L1SfBTile l1_sfb;
    TASSIGN(l1_sfb, kL1SfBBase + sf_s * kL1SfBStride);

    for (uint32_t kb = 0; kb < kNumKBlocks; ++kb) {
      L1ATile l1_a;
      TASSIGN(l1_a, kL1ABase + kb * kL1AStride);
      L1BTile l1_b;
      TASSIGN(l1_b, kL1BBase + l1_s * kL1BStride);

      wait_intra_block(PIPE_MTE1, static_cast<uint8_t>(l1_s));
      wait_intra_block(PIPE_MTE1, static_cast<uint8_t>(l1_s + 16));

#pragma unroll
      for (uint32_t sk = 0; sk < kSubK; ++sk) {
        const event_t l0_ev = static_cast<event_t>(l0_s);
        wait_flag(PIPE_M, PIPE_MTE1, l0_ev);

        L0ATile l0_a;
        TASSIGN(l0_a, l0_s * kL0AStride);
        L0BTile l0_b;
        TASSIGN(l0_b, l0_s * kL0BStride);
        L0SfATile l0_sfa;
        TASSIGN(l0_sfa, l0_s * kL0SfAStride);
        L0SfBTile l0_sfb;
        TASSIGN(l0_sfb, l0_s * kL0SfBStride);

        const uint16_t sf_off = static_cast<uint16_t>(kb * kSfBK + sk * kSfMK);
        TEXTRACT(l0_a, l1_a, 0, sk * MK);
        TEXTRACT(l0_b, l1_b, sk * MK, 0);
        TEXTRACT(l0_sfa, l1_sfa, 0, sf_off);
        TEXTRACT(l0_sfb, l1_sfb, sf_off, 0);
        set_flag(PIPE_MTE1, PIPE_M, l0_ev);
        wait_flag(PIPE_MTE1, PIPE_M, l0_ev);

        if (kb == 0 && sk == 0) {
          TMATMUL_MX(l0_c, l0_a, l0_sfa, l0_b, l0_sfb);
        } else {
          TMATMUL_MX(l0_c, l0_c, l0_a, l0_sfa, l0_b, l0_sfb);
        }
        set_flag(PIPE_M, PIPE_MTE1, l0_ev);
        l0_s ^= 1u;
      }

      set_intra_block(PIPE_MTE1, static_cast<uint8_t>(l1_s));
      set_intra_block(PIPE_MTE1, static_cast<uint8_t>(l1_s + 16));
      l1_s = (l1_s + 1 == kL1Stages) ? 0 : (l1_s + 1);
    }

    set_flag(PIPE_MTE1, PIPE_MTE2, sf_ev);
    sf_s = next_sf_s;

    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    GlobalTensor<bfloat16_t, Shape<1, 1, 1, 1, BN>,
                 pto::Stride<kGateN, kGateN, kGateN, kGateN, 1>>
        g_d(d_base);
    TSTORE(g_d, l0_c);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
  }

  drain_flags<PIPE_FIX, PIPE_M, 1, 0>();
  drain_flags<PIPE_M, PIPE_MTE1, kL0Stages, 0>();
  drain_flags<PIPE_MTE1, PIPE_MTE2, kL1SfStages, kSfEventBase>();
#pragma unroll
  for (uint32_t i = 0; i < kL1Stages; ++i) {
    wait_intra_block(PIPE_MTE1, static_cast<uint8_t>(i));
    wait_intra_block(PIPE_MTE1, static_cast<uint8_t>(i + 16));
  }
#endif

#if defined(__DAV_VEC__)
  const uint32_t aiv_id = get_subblockid();
  constexpr uint32_t kRows = BN / 2;          // 32 rows per AIV
  constexpr uint32_t kRowBytes = kGateK / 2;  // 2560 B/row
  constexpr uint32_t kColBytes = BK / 2;      // 256 B/row/k_blk
  constexpr uint32_t kFp4Stages = 2;
  constexpr uint32_t kNzStages = 2;
  constexpr uint32_t kFp4StageBytes = kRows * kRowBytes;  // 81,920 B (80 KB)
  constexpr uint32_t kNzStageBytes = kRows * BK;          // 16,384 B (16 KB)
  constexpr uintptr_t kUbLutAddr = 0;
  constexpr uintptr_t kUbFp4Base = 256;
  constexpr uintptr_t kUbNzBase = kUbFp4Base + kFp4Stages * kFp4StageBytes;
  static_assert(kUbNzBase + kNzStages * kNzStageBytes <= kUbBytes,
                "UB overflow");

  using UbNzTile =
      Tile<TileType::Vec, float8_e4m3_t, kRows, BK, BLayout::ColMajor, kRows,
           BK, SLayout::RowMajor, TileConfig::fractalABSize>;
  using L1BMatNz = Tile<TileType::Mat, float8_e4m3_t, BN, BK, BLayout::ColMajor,
                        BN, BK, SLayout::RowMajor, TileConfig::fractalABSize>;

  __ubuf__ uint8_t* ub_lut = reinterpret_cast<__ubuf__ uint8_t*>(kUbLutAddr);
  build_fp4_to_fp8_lut(ub_lut);

  init_flags<PIPE_V, PIPE_MTE2, kFp4Stages, 0>();
  init_flags<PIPE_MTE3, PIPE_V, kNzStages, 2>();

  const uint32_t row_start = aiv_id * kRows;
  uint32_t fp4_s = 0;
  uint32_t nz_s = 0;
  uint32_t l1_s = 0;

  if (core_id < total_blocks) {
    prefetch_gate_fp4<BN, kRows, kRowBytes, kUbFp4Base, kFp4StageBytes>(
        slots, core_id, row_start, 0);
  }

  for (uint32_t blk = core_id; blk < total_blocks; blk += kNumCores) {
    const uint32_t next_blk = blk + kNumCores;
    const uint32_t next_fp4_s = fp4_s ^ 1u;
    if (next_blk < total_blocks) {
      prefetch_gate_fp4<BN, kRows, kRowBytes, kUbFp4Base, kFp4StageBytes>(
          slots, next_blk, row_start, next_fp4_s);
    }

    __ubuf__ uint8_t* ub_fp4 = reinterpret_cast<__ubuf__ uint8_t*>(
        kUbFp4Base + fp4_s * kFp4StageBytes);
    const event_t fp4_ev = static_cast<event_t>(fp4_s);
    wait_flag(PIPE_MTE2, PIPE_V, fp4_ev);

    for (uint32_t kb = 0; kb < kNumKBlocks; ++kb) {
      const uintptr_t ub_nz_addr = kUbNzBase + nz_s * kNzStageBytes;
      const event_t nz_ev = static_cast<event_t>(2 + nz_s);

      wait_flag(PIPE_MTE3, PIPE_V, nz_ev);
      deq_fp4_slice_nd2nz<kRows, kRowBytes, kColBytes>(
          ub_fp4 + kb * kColBytes, ub_lut,
          reinterpret_cast<__ubuf__ uint8_t*>(ub_nz_addr));
      if (kb + 1 == kNumKBlocks) {
        set_flag(PIPE_V, PIPE_MTE2, fp4_ev);
      }
      set_flag(PIPE_V, PIPE_MTE3, nz_ev);

      wait_flag(PIPE_V, PIPE_MTE3, nz_ev);
      wait_intra_block(PIPE_MTE3, static_cast<uint8_t>(l1_s));

      UbNzTile t_nz;
      TASSIGN(t_nz, ub_nz_addr);
      L1BMatNz l1_bm;
      TASSIGN(l1_bm, kL1BBase + l1_s * kL1BStride);
      TINSERT(l1_bm, t_nz, static_cast<uint16_t>(row_start), 0);

      set_intra_block(PIPE_MTE3,
                      static_cast<uint8_t>(((aiv_id & 1u) << 4) | l1_s));
      set_flag(PIPE_MTE3, PIPE_V, nz_ev);

      nz_s ^= 1u;
      l1_s = (l1_s + 1 == kL1Stages) ? 0 : (l1_s + 1);
    }

    fp4_s = next_fp4_s;
  }

  drain_flags<PIPE_V, PIPE_MTE2, kFp4Stages, 0>();
  drain_flags<PIPE_MTE3, PIPE_V, kNzStages, 2>();
#pragma unroll
  for (uint32_t i = 0; i < kL1Stages; ++i) {
    set_intra_block(PIPE_MTE3, static_cast<uint8_t>(((aiv_id & 1u) << 4) | i));
  }
#endif
}

// ---- Down helpers (no lambdas inside __aicore__) ----
#if defined(__DAV_CUBE__)
template <uint32_t BN, uint32_t kBKMax, uint32_t kBKTail, uint32_t kSfK,
          uintptr_t kL1ABase, uint32_t kL1ATileStride, uint32_t kL1AChunkStride,
          uintptr_t kL1SfABase, uint32_t kL1SfAStride, uintptr_t kL1SfBBase,
          uint32_t kL1SfBStride, uint32_t kTileEventBase>
__aicore__ inline void prefetch_down_meta(__gm__ float8_e4m3_t* gm_a,
                                          __gm__ float8_e8m0_t* gm_sfa,
                                          __gm__ uint8_t* const slots[6],
                                          uint32_t blk_id, uint32_t stage) {
  constexpr uint32_t kNBlocksPerExpert = kDownN / BN;
  using L1AChunk =
      Tile<TileType::Mat, float8_e4m3_t, 16, kBKMax, BLayout::ColMajor, 1,
           kBKMax, SLayout::RowMajor, TileConfig::fractalABSize>;
  using L1ATail =
      Tile<TileType::Mat, float8_e4m3_t, 16, kBKTail, BLayout::ColMajor, 1,
           kBKTail, SLayout::RowMajor, TileConfig::fractalABSize>;
  using L1SfATile = Tile<TileType::Mat, float8_e8m0_t, 16, kSfK,
                         BLayout::RowMajor, 1, kSfK, SLayout::RowMajor, 32>;
  using L1SfBTile = Tile<TileType::Mat, float8_e8m0_t, kSfK, BN,
                         BLayout::ColMajor, kSfK, BN, SLayout::ColMajor, 32>;

  const uint32_t e = blk_id / kNBlocksPerExpert;
  const uint32_t n_idx = (blk_id - e * kNBlocksPerExpert) * BN;
  __gm__ float8_e4m3_t* a_base = gm_a + static_cast<uint64_t>(e) * kDownK;
  __gm__ float8_e8m0_t* sfa_base =
      gm_sfa + static_cast<uint64_t>(e) * kHiddenSfaStrideBytes;
  __gm__ float8_e8m0_t* sfb_base =
      reinterpret_cast<__gm__ float8_e8m0_t*>(slots[e] + kOffW2Scale) +
      static_cast<uint64_t>(n_idx) * kSfK;

  const uintptr_t l1a_tile = kL1ABase + stage * kL1ATileStride;
  const event_t ev = static_cast<event_t>(kTileEventBase + stage);
  wait_flag(PIPE_MTE1, PIPE_MTE2, ev);

#pragma unroll
  for (uint32_t kb = 0; kb < 4; ++kb) {
    L1AChunk l1_ak;
    TASSIGN(l1_ak, l1a_tile + kb * kL1AChunkStride);
    GlobalTensor<float8_e4m3_t, Shape<1, 1, 1, 1, kBKMax>,
                 pto::Stride<kDownK, kDownK, kDownK, kDownK, 1>>
        g_ak(a_base + kb * kBKMax);
    TLOAD<TLoadL2Hint::NormalLastVictim>(l1_ak, g_ak);
  }
  {
    L1ATail l1_at;
    TASSIGN(l1_at, l1a_tile + 4 * kL1AChunkStride);
    GlobalTensor<float8_e4m3_t, Shape<1, 1, 1, 1, kBKTail>,
                 pto::Stride<kDownK, kDownK, kDownK, kDownK, 1>>
        g_at(a_base + 4 * kBKMax);
    TLOAD<TLoadL2Hint::NormalLastVictim>(l1_at, g_at);
  }
  {
    L1SfATile l1_sfa;
    TASSIGN(l1_sfa, kL1SfABase + stage * kL1SfAStride);
    GlobalTensor<float8_e8m0_t, Shape<1, 1, 1, kSfK / 2, 2>,
                 pto::Stride<kSfK, kSfK, 2, 2, 1>, pto::Layout::MX_A_ND>
        g_sfa(sfa_base);
    TLOAD<TLoadL2Hint::NormalLastVictim>(l1_sfa, g_sfa);
  }
  {
    L1SfBTile l1_sfb;
    TASSIGN(l1_sfb, kL1SfBBase + stage * kL1SfBStride);
    GlobalTensor<float8_e8m0_t, Shape<1, 1, kSfK / 2, BN, 2>,
                 pto::Stride<kSfK * BN, kSfK * BN, kSfK, 2, 1>,
                 pto::Layout::MX_B_DN>
        g_sfb(sfb_base);
    TLOAD<TLoadL2Hint::NotAllocKeep>(l1_sfb, g_sfb);
  }
  set_flag(PIPE_MTE2, PIPE_MTE1, ev);
}
#endif

#if defined(__DAV_VEC__)
template <uint32_t BN, uint32_t kRows, uint32_t kRowBytes, uintptr_t kUbFp4Base,
          uint32_t kFp4StageStride>
__aicore__ inline void prefetch_down_fp4(__gm__ uint8_t* const slots[6],
                                         uint32_t blk_id, uint32_t row_start,
                                         uint32_t stage) {
  constexpr uint32_t kNBlocksPerExpert = kDownN / BN;
  using TileFp4 = Tile<TileType::Vec, uint8_t, kRows, kRowBytes,
                       BLayout::RowMajor, kRows, kRowBytes>;

  const uint32_t e = blk_id / kNBlocksPerExpert;
  const uint32_t n_idx = (blk_id - e * kNBlocksPerExpert) * BN + row_start;
  __gm__ uint8_t* w_src =
      slots[e] + kOffW2Weight + static_cast<uint64_t>(n_idx) * kRowBytes;

  const event_t fp4_ev = static_cast<event_t>(stage);
  wait_flag(PIPE_V, PIPE_MTE2, fp4_ev);
  TileFp4 t_fp4;
  TASSIGN(t_fp4, kUbFp4Base + stage * kFp4StageStride);
  GlobalTensor<uint8_t, Shape<1, 1, 1, kRows, kRowBytes>,
               pto::Stride<kRows * kRowBytes, kRows * kRowBytes,
                           kRows * kRowBytes, kRowBytes, 1>>
      g_fp4(w_src);
  TLOAD<TLoadL2Hint::NotAllocKeep>(t_fp4, g_fp4);
  set_flag(PIPE_MTE2, PIPE_V, fp4_ev);
}
#endif

// Stage 3: Routed Down MXFP8 x FP4 GEMV across 1..6 resident experts (Mix 1:2).
template <uint32_t BN>
__global__ __mix__(1, 2) AICORE
    void pto_mxfp4_routed_down_kernel(__gm__ float8_e4m3_t* gm_a,
                                      __gm__ float8_e8m0_t* gm_sfa,
                                      __gm__ bfloat16_t* gm_out, int32_t count,
                                      __gm__ uint8_t* s0, __gm__ uint8_t* s1,
                                      __gm__ uint8_t* s2, __gm__ uint8_t* s3,
                                      __gm__ uint8_t* s4, __gm__ uint8_t* s5) {
  __gm__ uint8_t* slots[6] = {s0, s1, s2, s3, s4, s5};

  constexpr uint32_t kBKMax = 512;
  constexpr uint32_t kBKTail = 256;
  constexpr uint32_t MK = 128;
  constexpr uint32_t kL1Stages = 4;
  constexpr uint32_t kL0Stages = 2;
  constexpr uint32_t kL1SfStages = 2;
  constexpr uint32_t kSfK = kDownK / 32;   // 72 E8M0 bytes
  constexpr uint32_t kSfBK = kBKMax / 32;  // 16
  constexpr uint32_t kSfMK = MK / 32;      // 4
  constexpr uint32_t kNumKBlocks = 5;      // 4 x 512 + 1 x 256 = 2304
  constexpr uint32_t kNBlocksPerExpert = kDownN / BN;
  static_assert(kDownN % BN == 0);

  constexpr uint32_t kL1AChunkStride = aligned_up(16 * kBKMax, 512);  // 8 KB
  constexpr uint32_t kL1ATileStride =
      aligned_up(4 * kL1AChunkStride + 16 * kBKTail, 512);  // 36864 B
  constexpr uintptr_t kL1ABase = 0;
  constexpr uintptr_t kL1SfABase = kL1ABase + kL1SfStages * kL1ATileStride;
  constexpr uint32_t kL1SfAStride = aligned_up(16 * kSfK, 512);  // 1536 B
  constexpr uintptr_t kL1SfBBase = kL1SfABase + kL1SfStages * kL1SfAStride;
  constexpr uint32_t kL1SfBStride =
      aligned_up(BN * kSfK, 512);  // 4608 or 9216 B
  constexpr uintptr_t kL1BBase = kL1SfBBase + kL1SfStages * kL1SfBStride;
  constexpr uint32_t kL1BStride =
      aligned_up(BN * kBKMax, 512);  // 32 KB or 64 KB
  static_assert(kL1BBase + kL1Stages * kL1BStride <= kL1Bytes, "L1 overflow");

  const uint32_t total_blocks =
      static_cast<uint32_t>(count) * kNBlocksPerExpert;
  const uint32_t core_id = get_block_idx();

#if defined(__DAV_CUBE__)
  using L1AChunk =
      Tile<TileType::Mat, float8_e4m3_t, 16, kBKMax, BLayout::ColMajor, 1,
           kBKMax, SLayout::RowMajor, TileConfig::fractalABSize>;
  using L1ATail =
      Tile<TileType::Mat, float8_e4m3_t, 16, kBKTail, BLayout::ColMajor, 1,
           kBKTail, SLayout::RowMajor, TileConfig::fractalABSize>;
  using L1BChunk =
      Tile<TileType::Mat, float8_e4m3_t, kBKMax, BN, BLayout::RowMajor, kBKMax,
           BN, SLayout::ColMajor, TileConfig::fractalABSize>;
  using L1BTail =
      Tile<TileType::Mat, float8_e4m3_t, kBKTail, BN, BLayout::RowMajor,
           kBKTail, BN, SLayout::ColMajor, TileConfig::fractalABSize>;
  using L1SfATile = Tile<TileType::Mat, float8_e8m0_t, 16, kSfK,
                         BLayout::RowMajor, 1, kSfK, SLayout::RowMajor, 32>;
  using L1SfBTile = Tile<TileType::Mat, float8_e8m0_t, kSfK, BN,
                         BLayout::ColMajor, kSfK, BN, SLayout::ColMajor, 32>;

  using L0ATile = TileLeft<float8_e4m3_t, 16, MK, 16, MK>;
  using L0BTile = TileRight<float8_e4m3_t, MK, BN, MK, BN>;
  using L0SfATile = TileLeftScale<float8_e8m0_t, 16, kSfMK, 16, kSfMK>;
  using L0SfBTile = TileRightScale<float8_e8m0_t, kSfMK, BN, kSfMK, BN>;
  using L0CTile = TileAcc<float, 16, BN, 1, BN>;

  constexpr uint32_t kL0AStride = 16 * MK;
  constexpr uint32_t kL0BStride = BN * MK;
  constexpr uint32_t kL0SfAStride = kL0AStride / 16;
  constexpr uint32_t kL0SfBStride = kL0BStride / 16;
  constexpr uint32_t kTileEventBase = 2;

  init_flags<PIPE_M, PIPE_MTE1, kL0Stages, 0>();
  init_flags<PIPE_MTE1, PIPE_MTE2, kL1SfStages, kTileEventBase>();
  init_flags<PIPE_FIX, PIPE_M, 1, 0>();
#pragma unroll
  for (uint32_t i = 0; i < kL1Stages; ++i) {
    set_intra_block(PIPE_MTE1, static_cast<uint8_t>(i));
    set_intra_block(PIPE_MTE1, static_cast<uint8_t>(i + 16));
  }

  uint32_t l1_s = 0;
  uint32_t tile_s = 0;
  uint32_t l0_s = 0;

  if (core_id < total_blocks) {
    prefetch_down_meta<BN, kBKMax, kBKTail, kSfK, kL1ABase, kL1ATileStride,
                       kL1AChunkStride, kL1SfABase, kL1SfAStride, kL1SfBBase,
                       kL1SfBStride, kTileEventBase>(gm_a, gm_sfa, slots,
                                                     core_id, 0);
  }

  for (uint32_t blk = core_id; blk < total_blocks; blk += kNumCores) {
    const uint32_t next_blk = blk + kNumCores;
    const uint32_t next_tile_s = tile_s ^ 1u;
    if (next_blk < total_blocks) {
      prefetch_down_meta<BN, kBKMax, kBKTail, kSfK, kL1ABase, kL1ATileStride,
                         kL1AChunkStride, kL1SfABase, kL1SfAStride, kL1SfBBase,
                         kL1SfBStride, kTileEventBase>(gm_a, gm_sfa, slots,
                                                       next_blk, next_tile_s);
    }

    const uint32_t e = blk / kNBlocksPerExpert;
    const uint32_t n_idx = (blk - e * kNBlocksPerExpert) * BN;
    __gm__ bfloat16_t* d_base =
        gm_out + static_cast<uint64_t>(e) * kDownN + n_idx;

    const uintptr_t l1a_tile = kL1ABase + tile_s * kL1ATileStride;
    const event_t ev = static_cast<event_t>(kTileEventBase + tile_s);
    wait_flag(PIPE_MTE2, PIPE_MTE1, ev);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);

    L0CTile l0_c;
    TASSIGN(l0_c, 0);
    L1SfATile l1_sfa;
    TASSIGN(l1_sfa, kL1SfABase + tile_s * kL1SfAStride);
    L1SfBTile l1_sfb;
    TASSIGN(l1_sfb, kL1SfBBase + tile_s * kL1SfBStride);

    // 4 full K-blocks (BK=512 -> 4 sub-steps of MK=128)
    for (uint32_t kb = 0; kb < 4; ++kb) {
      L1AChunk l1_a;
      TASSIGN(l1_a, l1a_tile + kb * kL1AChunkStride);
      L1BChunk l1_b;
      TASSIGN(l1_b, kL1BBase + l1_s * kL1BStride);

      wait_intra_block(PIPE_MTE1, static_cast<uint8_t>(l1_s));
      wait_intra_block(PIPE_MTE1, static_cast<uint8_t>(l1_s + 16));

#pragma unroll
      for (uint32_t sk = 0; sk < 4; ++sk) {
        const event_t l0_ev = static_cast<event_t>(l0_s);
        wait_flag(PIPE_M, PIPE_MTE1, l0_ev);

        L0ATile l0_a;
        TASSIGN(l0_a, l0_s * kL0AStride);
        L0BTile l0_b;
        TASSIGN(l0_b, l0_s * kL0BStride);
        L0SfATile l0_sfa;
        TASSIGN(l0_sfa, l0_s * kL0SfAStride);
        L0SfBTile l0_sfb;
        TASSIGN(l0_sfb, l0_s * kL0SfBStride);

        const uint16_t sf_off = static_cast<uint16_t>(kb * kSfBK + sk * kSfMK);
        TEXTRACT(l0_a, l1_a, 0, sk * MK);
        TEXTRACT(l0_b, l1_b, sk * MK, 0);
        TEXTRACT(l0_sfa, l1_sfa, 0, sf_off);
        TEXTRACT(l0_sfb, l1_sfb, sf_off, 0);
        set_flag(PIPE_MTE1, PIPE_M, l0_ev);
        wait_flag(PIPE_MTE1, PIPE_M, l0_ev);

        if (kb == 0 && sk == 0) {
          TMATMUL_MX(l0_c, l0_a, l0_sfa, l0_b, l0_sfb);
        } else {
          TMATMUL_MX(l0_c, l0_c, l0_a, l0_sfa, l0_b, l0_sfb);
        }
        set_flag(PIPE_M, PIPE_MTE1, l0_ev);
        l0_s ^= 1u;
      }

      set_intra_block(PIPE_MTE1, static_cast<uint8_t>(l1_s));
      set_intra_block(PIPE_MTE1, static_cast<uint8_t>(l1_s + 16));
      l1_s = (l1_s + 1 == kL1Stages) ? 0 : (l1_s + 1);
    }

    // Final K-block (BK=256 -> 2 sub-steps of MK=128)
    {
      L1ATail l1_at;
      TASSIGN(l1_at, l1a_tile + 4 * kL1AChunkStride);
      L1BTail l1_bt;
      TASSIGN(l1_bt, kL1BBase + l1_s * kL1BStride);

      wait_intra_block(PIPE_MTE1, static_cast<uint8_t>(l1_s));
      wait_intra_block(PIPE_MTE1, static_cast<uint8_t>(l1_s + 16));

#pragma unroll
      for (uint32_t sk = 0; sk < 2; ++sk) {
        const event_t l0_ev = static_cast<event_t>(l0_s);
        wait_flag(PIPE_M, PIPE_MTE1, l0_ev);

        L0ATile l0_a;
        TASSIGN(l0_a, l0_s * kL0AStride);
        L0BTile l0_b;
        TASSIGN(l0_b, l0_s * kL0BStride);
        L0SfATile l0_sfa;
        TASSIGN(l0_sfa, l0_s * kL0SfAStride);
        L0SfBTile l0_sfb;
        TASSIGN(l0_sfb, l0_s * kL0SfBStride);

        const uint16_t sf_off = static_cast<uint16_t>(4 * kSfBK + sk * kSfMK);
        TEXTRACT(l0_a, l1_at, 0, sk * MK);
        TEXTRACT(l0_b, l1_bt, sk * MK, 0);
        TEXTRACT(l0_sfa, l1_sfa, 0, sf_off);
        TEXTRACT(l0_sfb, l1_sfb, sf_off, 0);
        set_flag(PIPE_MTE1, PIPE_M, l0_ev);
        wait_flag(PIPE_MTE1, PIPE_M, l0_ev);

        TMATMUL_MX(l0_c, l0_c, l0_a, l0_sfa, l0_b, l0_sfb);
        set_flag(PIPE_M, PIPE_MTE1, l0_ev);
        l0_s ^= 1u;
      }

      set_intra_block(PIPE_MTE1, static_cast<uint8_t>(l1_s));
      set_intra_block(PIPE_MTE1, static_cast<uint8_t>(l1_s + 16));
      l1_s = (l1_s + 1 == kL1Stages) ? 0 : (l1_s + 1);
    }

    set_flag(PIPE_MTE1, PIPE_MTE2, ev);
    tile_s = next_tile_s;

    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    GlobalTensor<bfloat16_t, Shape<1, 1, 1, 1, BN>,
                 pto::Stride<kDownN, kDownN, kDownN, kDownN, 1>>
        g_d(d_base);
    TSTORE(g_d, l0_c);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
  }

  drain_flags<PIPE_FIX, PIPE_M, 1, 0>();
  drain_flags<PIPE_M, PIPE_MTE1, kL0Stages, 0>();
  drain_flags<PIPE_MTE1, PIPE_MTE2, kL1SfStages, kTileEventBase>();
#pragma unroll
  for (uint32_t i = 0; i < kL1Stages; ++i) {
    wait_intra_block(PIPE_MTE1, static_cast<uint8_t>(i));
    wait_intra_block(PIPE_MTE1, static_cast<uint8_t>(i + 16));
  }
#endif

#if defined(__DAV_VEC__)
  const uint32_t aiv_id = get_subblockid();
  constexpr uint32_t kRows = BN / 2;          // 32 or 64 rows per AIV
  constexpr uint32_t kRowBytes = kDownK / 2;  // 1152 B/row
  constexpr uint32_t kFp4Stages = 2;
  constexpr uint32_t kNzStages = 2;
  constexpr uint32_t kFp4DataBytes = kRows * kRowBytes;
  constexpr uint32_t kFp4StageStride = kFp4DataBytes + 256;
  constexpr uint32_t kNzStageBytes = kRows * kBKMax;
  constexpr uintptr_t kUbLutAddr = 0;
  constexpr uintptr_t kUbFp4Base = 256;
  constexpr uintptr_t kUbNzBase = kUbFp4Base + kFp4Stages * kFp4StageStride;
  static_assert(kUbNzBase + kNzStages * kNzStageBytes <= kUbBytes,
                "UB overflow");

  using UbNzFull =
      Tile<TileType::Vec, float8_e4m3_t, kRows, kBKMax, BLayout::ColMajor,
           kRows, kBKMax, SLayout::RowMajor, TileConfig::fractalABSize>;
  using UbNzTail =
      Tile<TileType::Vec, float8_e4m3_t, kRows, kBKTail, BLayout::ColMajor,
           kRows, kBKTail, SLayout::RowMajor, TileConfig::fractalABSize>;
  using L1BFull =
      Tile<TileType::Mat, float8_e4m3_t, BN, kBKMax, BLayout::ColMajor, BN,
           kBKMax, SLayout::RowMajor, TileConfig::fractalABSize>;
  using L1BTail =
      Tile<TileType::Mat, float8_e4m3_t, BN, kBKTail, BLayout::ColMajor, BN,
           kBKTail, SLayout::RowMajor, TileConfig::fractalABSize>;

  __ubuf__ uint8_t* ub_lut = reinterpret_cast<__ubuf__ uint8_t*>(kUbLutAddr);
  build_fp4_to_fp8_lut(ub_lut);

  init_flags<PIPE_V, PIPE_MTE2, kFp4Stages, 0>();
  init_flags<PIPE_MTE3, PIPE_V, kNzStages, 2>();

  const uint32_t row_start = aiv_id * kRows;
  uint32_t fp4_s = 0;
  uint32_t nz_s = 0;
  uint32_t l1_s = 0;

  if (core_id < total_blocks) {
    prefetch_down_fp4<BN, kRows, kRowBytes, kUbFp4Base, kFp4StageStride>(
        slots, core_id, row_start, 0);
  }

  for (uint32_t blk = core_id; blk < total_blocks; blk += kNumCores) {
    const uint32_t next_blk = blk + kNumCores;
    const uint32_t next_fp4_s = fp4_s ^ 1u;
    if (next_blk < total_blocks) {
      prefetch_down_fp4<BN, kRows, kRowBytes, kUbFp4Base, kFp4StageStride>(
          slots, next_blk, row_start, next_fp4_s);
    }

    __ubuf__ uint8_t* ub_fp4 = reinterpret_cast<__ubuf__ uint8_t*>(
        kUbFp4Base + fp4_s * kFp4StageStride);
    const event_t fp4_ev = static_cast<event_t>(fp4_s);
    wait_flag(PIPE_MTE2, PIPE_V, fp4_ev);

    for (uint32_t kb = 0; kb < kNumKBlocks; ++kb) {
      const uintptr_t ub_nz_addr = kUbNzBase + nz_s * kNzStageBytes;
      const event_t nz_ev = static_cast<event_t>(2 + nz_s);

      wait_flag(PIPE_MTE3, PIPE_V, nz_ev);
      if (kb < 4) {
        deq_fp4_slice_nd2nz<kRows, kRowBytes, 256>(
            ub_fp4 + kb * 256, ub_lut,
            reinterpret_cast<__ubuf__ uint8_t*>(ub_nz_addr));
      } else {
        deq_fp4_slice_nd2nz<kRows, kRowBytes, 128>(
            ub_fp4 + 1024, ub_lut,
            reinterpret_cast<__ubuf__ uint8_t*>(ub_nz_addr));
        set_flag(PIPE_V, PIPE_MTE2, fp4_ev);
      }
      set_flag(PIPE_V, PIPE_MTE3, nz_ev);

      wait_flag(PIPE_V, PIPE_MTE3, nz_ev);
      wait_intra_block(PIPE_MTE3, static_cast<uint8_t>(l1_s));

      if (kb < 4) {
        UbNzFull t_nz;
        TASSIGN(t_nz, ub_nz_addr);
        L1BFull l1_bm;
        TASSIGN(l1_bm, kL1BBase + l1_s * kL1BStride);
        TINSERT(l1_bm, t_nz, static_cast<uint16_t>(row_start), 0);
      } else {
        UbNzTail t_nz;
        TASSIGN(t_nz, ub_nz_addr);
        L1BTail l1_bm;
        TASSIGN(l1_bm, kL1BBase + l1_s * kL1BStride);
        TINSERT(l1_bm, t_nz, static_cast<uint16_t>(row_start), 0);
      }

      set_intra_block(PIPE_MTE3,
                      static_cast<uint8_t>(((aiv_id & 1u) << 4) | l1_s));
      set_flag(PIPE_MTE3, PIPE_V, nz_ev);

      nz_s ^= 1u;
      l1_s = (l1_s + 1 == kL1Stages) ? 0 : (l1_s + 1);
    }

    fp4_s = next_fp4_s;
  }

  drain_flags<PIPE_V, PIPE_MTE2, kFp4Stages, 0>();
  drain_flags<PIPE_MTE3, PIPE_V, kNzStages, 2>();
#pragma unroll
  for (uint32_t i = 0; i < kL1Stages; ++i) {
    set_intra_block(PIPE_MTE3, static_cast<uint8_t>(((aiv_id & 1u) << 4) | i));
  }
#endif
}

#endif  // !DESKINFER_BUILD_VEC

// =========================================================================
// PART 2: VEC STAGE 2 — Routed Clamped SwiGLU * route_weight -> MXFP8
// (dav-c310-vec)
// =========================================================================
#if !defined(DESKINFER_BUILD_MIX)

__global__ AICORE void pto_mxfp4_routed_swiglu_quant_kernel(
    __gm__ bfloat16_t* gm_gate_up, __gm__ float* gm_weights,
    __gm__ float8_e4m3_t* gm_hidden_fp8, __gm__ float8_e8m0_t* gm_hidden_sfa,
    uint32_t encoded_columns) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__DAV_VEC__)
  const uint32_t e = get_block_idx();
  const uint32_t col = (encoded_columns >> (3u * e)) & 7u;
  const float rw = gm_weights[col];

  constexpr uint32_t kN = kGateN;     // 2304
  constexpr uint32_t kSfN = kN / 32;  // 72

  using TileBf =
      Tile<TileType::Vec, bfloat16_t, 1, kN, BLayout::RowMajor, 1, kN>;
  using TileF32 = Tile<TileType::Vec, float, 1, kN, BLayout::RowMajor, 1, kN>;
  using TileFp8 =
      Tile<TileType::Vec, float8_e4m3_t, 1, kN, BLayout::RowMajor, 1, kN>;
  using TileSf =
      Tile<TileType::Vec, float8_e8m0_t, 1, 96, BLayout::RowMajor, 1, kSfN>;
  using TileMax =
      Tile<TileType::Vec, bfloat16_t, 1, 128, BLayout::RowMajor, 1, 128>;
  using TileScal =
      Tile<TileType::Vec, bfloat16_t, 1, 128, BLayout::RowMajor, 1, 128>;

  TileBf t_gate;
  TASSIGN(t_gate, 0);
  TileBf t_up;
  TASSIGN(t_up, 4608);
  TileF32 t_gf;
  TASSIGN(t_gf, 9216);
  TileF32 t_uf;
  TASSIGN(t_uf, 18432);
  TileF32 t_tmp;
  TASSIGN(t_tmp, 27648);
  TileFp8 t_fp8;
  TASSIGN(t_fp8, 36864);
  TileSf t_sf;
  TASSIGN(t_sf, 39168);
  TileMax t_max;
  TASSIGN(t_max, 39424);
  TileScal t_scal;
  TASSIGN(t_scal, 39680);

  __gm__ bfloat16_t* g_src = gm_gate_up + static_cast<uint64_t>(e) * 2 * kN;
  __gm__ bfloat16_t* u_src = g_src + kN;

  GlobalTensor<bfloat16_t, Shape<1, 1, 1, 1, kN>,
               pto::Stride<kN, kN, kN, kN, 1>>
      g_gate(g_src);
  GlobalTensor<bfloat16_t, Shape<1, 1, 1, 1, kN>,
               pto::Stride<kN, kN, kN, kN, 1>>
      g_up(u_src);
  TLOAD(t_gate, g_gate);
  TLOAD(t_up, g_up);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

  TCVT(t_gf, t_gate, RoundMode::CAST_NONE);
  TCVT(t_uf, t_up, RoundMode::CAST_NONE);

  TMINS(t_gf, t_gf, 10.0f);
  TMINS(t_uf, t_uf, 10.0f);
  TMAXS(t_uf, t_uf, -10.0f);

  TMULS(t_tmp, t_gf, -1.0f);
  TEXP(t_tmp, t_tmp);
  TADDS(t_tmp, t_tmp, 1.0f);
  TDIV(t_tmp, t_gf, t_tmp);
  TMUL(t_tmp, t_tmp, t_uf);
  TMULS(t_tmp, t_tmp, rw);

  TCVT(t_gate, t_tmp, RoundMode::CAST_RINT);
  TQUANT<1, MxQuantAlg::NvMxFp8E4M3>(t_fp8, t_gate, &t_sf, &t_max, &t_scal);

  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

  GlobalTensor<float8_e4m3_t, Shape<1, 1, 1, 1, kN>,
               pto::Stride<kN, kN, kN, kN, 1>>
      g_fp8(gm_hidden_fp8 + static_cast<uint64_t>(e) * kN);
  GlobalTensor<float8_e8m0_t, Shape<1, 1, 1, 1, kSfN>,
               pto::Stride<kSfN, kSfN, kSfN, kSfN, 1>>
      g_sf(gm_hidden_sfa + static_cast<uint64_t>(e) * kHiddenSfaStrideBytes);
  TSTORE(g_fp8, t_fp8);
  TSTORE(g_sf, t_sf);
#endif
}

#endif  // !DESKINFER_BUILD_MIX

}  // namespace

#endif  // defined(REGISTER_BASE)

extern "C" {

void pto_launch_mxfp4_routed_gate(uint32_t blockDim, void* stream, void* a,
                                  void* sfa, void* gate_up, int32_t count,
                                  void* s0, void* s1, void* s2, void* s3,
                                  void* s4, void* s5) {
#if defined(REGISTER_BASE)
  pto_mxfp4_routed_gate_kernel<<<blockDim, nullptr, stream>>>(
      (__gm__ float8_e4m3_t*)a, (__gm__ float8_e8m0_t*)sfa,
      (__gm__ bfloat16_t*)gate_up, count, (__gm__ uint8_t*)s0,
      (__gm__ uint8_t*)s1, (__gm__ uint8_t*)s2, (__gm__ uint8_t*)s3,
      (__gm__ uint8_t*)s4, (__gm__ uint8_t*)s5);
#else
  (void)blockDim;
  (void)stream;
  (void)a;
  (void)sfa;
  (void)gate_up;
  (void)count;
  (void)s0;
  (void)s1;
  (void)s2;
  (void)s3;
  (void)s4;
  (void)s5;
#endif
}

void pto_launch_mxfp4_routed_swiglu_quant(uint32_t blockDim, void* stream,
                                          void* gate_up, void* weights,
                                          void* hidden_fp8, void* hidden_sfa,
                                          uint32_t encoded_columns) {
#if defined(REGISTER_BASE)
  pto_mxfp4_routed_swiglu_quant_kernel<<<blockDim, nullptr, stream>>>(
      (__gm__ bfloat16_t*)gate_up, (__gm__ float*)weights,
      (__gm__ float8_e4m3_t*)hidden_fp8, (__gm__ float8_e8m0_t*)hidden_sfa,
      encoded_columns);
#else
  (void)blockDim;
  (void)stream;
  (void)gate_up;
  (void)weights;
  (void)hidden_fp8;
  (void)hidden_sfa;
  (void)encoded_columns;
#endif
}

void pto_launch_mxfp4_routed_down(uint32_t blockDim, void* stream,
                                  void* hidden_fp8, void* hidden_sfa, void* out,
                                  int32_t count, void* s0, void* s1, void* s2,
                                  void* s3, void* s4, void* s5) {
#if defined(REGISTER_BASE)
  if (count == 1) {
    pto_mxfp4_routed_down_kernel<64><<<blockDim, nullptr, stream>>>(
        (__gm__ float8_e4m3_t*)hidden_fp8, (__gm__ float8_e8m0_t*)hidden_sfa,
        (__gm__ bfloat16_t*)out, count, (__gm__ uint8_t*)s0,
        (__gm__ uint8_t*)s1, (__gm__ uint8_t*)s2, (__gm__ uint8_t*)s3,
        (__gm__ uint8_t*)s4, (__gm__ uint8_t*)s5);
  } else {
    pto_mxfp4_routed_down_kernel<128><<<blockDim, nullptr, stream>>>(
        (__gm__ float8_e4m3_t*)hidden_fp8, (__gm__ float8_e8m0_t*)hidden_sfa,
        (__gm__ bfloat16_t*)out, count, (__gm__ uint8_t*)s0,
        (__gm__ uint8_t*)s1, (__gm__ uint8_t*)s2, (__gm__ uint8_t*)s3,
        (__gm__ uint8_t*)s4, (__gm__ uint8_t*)s5);
  }
#else
  (void)blockDim;
  (void)stream;
  (void)hidden_fp8;
  (void)hidden_sfa;
  (void)out;
  (void)count;
  (void)s0;
  (void)s1;
  (void)s2;
  (void)s3;
  (void)s4;
  (void)s5;
#endif
}

}  // extern "C"
