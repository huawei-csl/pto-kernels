/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
All rights reserved.

See LICENSE in the root of the software repository:
https://github.com/huawei-csl/pto-kernels/
for the full License text.
*/

#include <type_traits>

#include "kernel_utils.h"

using namespace pto;

namespace {

constexpr uint32_t kMaxTile = 128;
constexpr uint32_t kMaxRC = 128;
constexpr uint32_t kReduceChunk = 4096;
// Flush L0C fp32 accumulators to GM int32 well before 2^24 (16,777,216) so
// every integer bin count stays exact even for inputs up to INT32_MAX.
constexpr uint32_t kFlushChunks = 8192;

// Cross-core / intra-block TPipe flag IDs (each TPipe uses FlagID and
// FlagID + 1; kept in 0..3 so flag + 16 never collides on A5).
constexpr uint8_t kFlagV2C = 0;
constexpr uint8_t kFlagC2V = 2;

#if defined(__DAV_CUBE__) || defined(__DAV_VEC__)
#ifdef PTO_NPU_ARCH_A5
constexpr uint8_t kV2CDir = Direction::DIR_V2C_GM;
constexpr uint8_t kC2VDir = Direction::DIR_C2V_GM;
#else
constexpr uint8_t kV2CDir = Direction::DIR_V2C;
constexpr uint8_t kC2VDir = Direction::DIR_C2V;
#endif
#endif

AICORE inline float ToFloat(uint32_t value) {
  return static_cast<float>(static_cast<int32_t>(value));
}

#if defined(__DAV_VEC__)

// UB layout (all offsets 32-byte aligned, sized for kMaxTile = 128,
// kMaxRC = 128, and kReduceChunk = 4096; total < 150 KB < 192 KB).
constexpr uint32_t kUbIn = 0;
constexpr uint32_t kUbValF16 = kUbIn + kMaxTile * sizeof(int32_t);
constexpr uint32_t kUbValF32 = kUbValF16 + kMaxTile * sizeof(half);
constexpr uint32_t kUbScaledF32 = kUbValF32 + kMaxTile * sizeof(float);
constexpr uint32_t kUbHighI32 = kUbScaledF32 + kMaxTile * sizeof(float);
constexpr uint32_t kUbHighF32 = kUbHighI32 + kMaxTile * sizeof(float);
constexpr uint32_t kUbLowF32 = kUbHighF32 + kMaxTile * sizeof(float);
constexpr uint32_t kUbIotaF32 = kUbLowF32 + kMaxTile * sizeof(float);
constexpr uint32_t kUbOnesF16 = kUbIotaF32 + kMaxTile * sizeof(float);
constexpr uint32_t kUbMask = kUbOnesF16 + kMaxTile * sizeof(half);
constexpr uint32_t kUbSelScratchF32 = kUbMask + 32;
constexpr uint32_t kUbSelScratchF16 = kUbSelScratchF32 + 32;
constexpr uint32_t kUbMatSrc = kUbSelScratchF16 + 32;
constexpr uint32_t kUbMatDst = kUbMatSrc + kMaxRC * kMaxTile * sizeof(half);
constexpr uint32_t kUbTransTmp = kUbMatDst + kMaxTile * kMaxRC * sizeof(half);
constexpr uint32_t kUbPartialF32 =
    kUbTransTmp + kMaxRC * kMaxTile * sizeof(half);
constexpr uint32_t kUbPartialI32 = kUbPartialF32 + kReduceChunk * sizeof(float);
constexpr uint32_t kUbAccI32 = kUbPartialI32 + kReduceChunk * sizeof(int32_t);

template <typename InputT, uint32_t R, uint32_t C, uint32_t TileLen>
AICORE inline void RunVecStage(__gm__ InputT* ids, __gm__ half* ws_base,
                               __gm__ float* partials_f32,
                               __gm__ int32_t* partials_i32,
                               __gm__ int32_t* hist_out, uint64_t total_len,
                               uint32_t num_chunks, uint32_t bins,
                               uint32_t block_idx, uint32_t block_num) {
  set_mask_norm();
  set_vector_mask(-1, -1);

  constexpr uint32_t kTotalBins = R * C;
  constexpr uint32_t kChunkLen =
      kTotalBins < kReduceChunk ? kTotalBins : kReduceChunk;

  const uint32_t sub_id = get_subblockid();
  const uint32_t count =
      num_chunks / block_num + (block_idx < (num_chunks % block_num) ? 1u : 0u);
  const uint32_t begin =
      block_idx * (num_chunks / block_num) +
      (block_idx < (num_chunks % block_num) ? block_idx
                                            : (num_chunks % block_num));

  using FlatInShape = pto::Shape<1, 1, 1, 1, DYNAMIC>;
  using FlatInStride = pto::Stride<1, 1, 1, 1, 1>;
  using GlobalIn = pto::GlobalTensor<InputT, FlatInShape, FlatInStride>;
  using InTile =
      Tile<TileType::Vec, InputT, 1, kMaxTile, BLayout::RowMajor, 1, DYNAMIC>;
  using FullInTile =
      Tile<TileType::Vec, InputT, 1, kMaxTile, BLayout::RowMajor, 1, TileLen>;
  using FullF16Tile = Tile<TileType::Vec, half, 1, TileLen>;
  using FullF32Tile = Tile<TileType::Vec, float, 1, TileLen>;
  using FullI32Tile = Tile<TileType::Vec, int32_t, 1, TileLen>;
  using MaskTile = Tile<TileType::Vec, uint8_t, 1, 32>;
  using SelScratchF32 =
      Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, 1>;
  using SelScratchF16 =
      Tile<TileType::Vec, half, 1, 16, BLayout::RowMajor, 1, 1>;

  constexpr uint32_t kRows = R;
  constexpr uint32_t kCols = C;
  using MatRowMajorA = Tile<TileType::Vec, half, kRows, TileLen,
                            BLayout::RowMajor, kRows, TileLen>;
  using MatRowMajorBT = Tile<TileType::Vec, half, kCols, TileLen,
                             BLayout::RowMajor, kCols, TileLen>;
  using MatRowMajorB = Tile<TileType::Vec, half, TileLen, kCols,
                            BLayout::RowMajor, TileLen, kCols>;
  using GlobalA =
      GlobalTensor<half, TileShape2D<half, kRows, TileLen, Layout::ND>,
                   BaseShape2D<half, kRows, TileLen, Layout::ND>>;
  using GlobalB =
      GlobalTensor<half, TileShape2D<half, TileLen, kCols, Layout::ND>,
                   BaseShape2D<half, TileLen, kCols, Layout::ND>>;

  using ChunkF32Tile = Tile<TileType::Vec, float, 1, kChunkLen>;
  using ChunkI32Tile = Tile<TileType::Vec, int32_t, 1, kChunkLen>;
  using ChunkF32Global =
      GlobalTensor<float, TileShape2D<float, 1, kChunkLen, Layout::ND>,
                   BaseShape2D<float, 1, kChunkLen, Layout::ND>>;
  using ChunkI32Global =
      GlobalTensor<int32_t, TileShape2D<int32_t, 1, kChunkLen, Layout::ND>,
                   BaseShape2D<int32_t, 1, kChunkLen, Layout::ND>>;

  FullInTile full_in;
  FullF16Tile val_f16, ones_f16;
  FullF32Tile val_f32, scaled_f32, high_f32, low_f32, iota_f32;
  FullI32Tile high_i32;
  MaskTile mask;
  SelScratchF32 sel_scratch_f32;
  SelScratchF16 sel_scratch_f16;
  MatRowMajorA mat_a;
  MatRowMajorBT mat_bt, trans_tmp;
  MatRowMajorB mat_b;
  ChunkF32Tile partial_f32_ub;
  ChunkI32Tile partial_i32_ub, acc_i32_ub;

  TASSIGN(full_in, kUbIn);
  TASSIGN(val_f16, kUbValF16);
  TASSIGN(val_f32, kUbValF32);
  TASSIGN(scaled_f32, kUbScaledF32);
  TASSIGN(high_i32, kUbHighI32);
  TASSIGN(high_f32, kUbHighF32);
  TASSIGN(low_f32, kUbLowF32);
  TASSIGN(iota_f32, kUbIotaF32);
  TASSIGN(ones_f16, kUbOnesF16);
  TASSIGN(mask, kUbMask);
  TASSIGN(sel_scratch_f32, kUbSelScratchF32);
  TASSIGN(sel_scratch_f16, kUbSelScratchF16);
  TASSIGN(mat_a, kUbMatSrc);
  TASSIGN(mat_bt, kUbMatSrc);
  TASSIGN(mat_b, kUbMatDst);
  TASSIGN(trans_tmp, kUbTransTmp);
  TASSIGN(partial_f32_ub, kUbPartialF32);
  TASSIGN(partial_i32_ub, kUbPartialI32);
  TASSIGN(acc_i32_ub, kUbAccI32);

  TEXPANDS(ones_f16, static_cast<half>(1.0f));
  for (uint32_t j = 0; j < TileLen; ++j) {
    iota_f32.SetValue(j, ToFloat(j));
  }
  kernel_utils::SetWaitFlag<PIPE_S, PIPE_V>(0);

  constexpr uint32_t kSlotElems = (kRows + kCols) * TileLen;
  __gm__ half* block_ws =
      ws_base + static_cast<uint64_t>(block_idx) * 2 * kSlotElems;
  __gm__ float* block_partials_f32 =
      partials_f32 + static_cast<uint64_t>(block_idx) * kTotalBins;
  constexpr float kInvC =
      1.0f / static_cast<float>(static_cast<int32_t>(kCols));
  const float fbins = ToFloat(bins);
  bool has_flushed = false;

  using V2CPipe = TPipe<kFlagV2C, kV2CDir, kSlotElems * sizeof(half), 2>;
  using C2VPipe = TPipe<kFlagC2V, kC2VDir, kTotalBins * sizeof(float), 1>;
  using V2CSlotGlobal = GlobalTensor<half, pto::Shape<1, 1, 1, kRows, TileLen>,
                                     pto::Stride<1, 1, 1, TileLen, 1>>;
  using C2VSlotGlobal = GlobalTensor<float, pto::Shape<1, 1, 1, kRows, kCols>,
                                     pto::Stride<1, 1, 1, kCols, 1>>;

  {
    V2CPipe v2c_pipe(block_ws, 0x0, 0x0);
    C2VPipe c2v_pipe(block_partials_f32, 0x0, 0x0);
    V2CSlotGlobal v2c_slot_gm;
    C2VSlotGlobal c2v_slot_gm;

    for (uint32_t iter = 0; iter < count; ++iter) {
      const uint32_t chunk_idx = begin + iter;
      const uint64_t elem_offset = static_cast<uint64_t>(chunk_idx) * TileLen;
      const uint64_t rem = total_len - elem_offset;
      const uint32_t valid_len =
          rem < TileLen ? static_cast<uint32_t>(rem) : TileLen;

      InTile in_tile(valid_len);
      TASSIGN(in_tile, kUbIn);
      GlobalIn ids_global(ids + elem_offset, {static_cast<int32_t>(valid_len)});
      TLOAD(in_tile, ids_global);
      kernel_utils::SetWaitFlag<PIPE_MTE2, PIPE_V>(0);

      if constexpr (std::is_same_v<InputT, uint8_t>) {
        TCVT(val_f16, full_in, RoundMode::CAST_NONE);
        kernel_utils::PipeBarrierVec();
        TCVT(val_f32, val_f16, RoundMode::CAST_NONE);
      } else if constexpr (std::is_same_v<InputT, int16_t>) {
        TCVT(val_f32, full_in, RoundMode::CAST_NONE);
      } else {
        TCVT(val_f32, full_in, RoundMode::CAST_RINT);
      }
      kernel_utils::PipeBarrierVec();

      if (valid_len < TileLen) {
        TCMPS(mask, iota_f32, ToFloat(valid_len), CmpMode::LT);
        kernel_utils::PipeBarrierVec();
        TSELS(val_f32, mask, val_f32, sel_scratch_f32, -1.0f);
        kernel_utils::PipeBarrierVec();
      }
      if constexpr (!std::is_same_v<InputT, uint8_t>) {
        TCMPS(mask, val_f32, 0.0f, CmpMode::GE);
        kernel_utils::PipeBarrierVec();
        TSELS(val_f32, mask, val_f32, sel_scratch_f32, -1.0f);
        kernel_utils::PipeBarrierVec();
      }
      if (bins < kTotalBins || !std::is_same_v<InputT, uint8_t>) {
        TCMPS(mask, val_f32, fbins, CmpMode::LT);
        kernel_utils::PipeBarrierVec();
        TSELS(val_f32, mask, val_f32, sel_scratch_f32, -1.0f);
        kernel_utils::PipeBarrierVec();
      }

      TMULS(scaled_f32, val_f32, kInvC);
      kernel_utils::PipeBarrierVec();
      TCVT(high_i32, scaled_f32, RoundMode::CAST_FLOOR);
      kernel_utils::PipeBarrierVec();
      TCVT(high_f32, high_i32, RoundMode::CAST_RINT);
      kernel_utils::PipeBarrierVec();

      FullF32Tile& target_f32 = (sub_id == 0) ? high_f32 : low_f32;
      uint32_t target_rows = (sub_id == 0) ? kRows : kCols;
      if (sub_id == 1) {
        TMULS(scaled_f32, high_f32, ToFloat(kCols));
        kernel_utils::PipeBarrierVec();
        TSUB(low_f32, val_f32, scaled_f32);
        kernel_utils::PipeBarrierVec();
        TCMPS(mask, val_f32, 0.0f, CmpMode::GE);
        kernel_utils::PipeBarrierVec();
        TSELS(low_f32, mask, low_f32, sel_scratch_f32, -1.0f);
        kernel_utils::PipeBarrierVec();
      }

      for (uint32_t r = 0; r < target_rows; ++r) {
        FullF16Tile row_f16;
        TASSIGN(row_f16, kUbMatSrc + r * TileLen * sizeof(half));
        TCMPS(mask, target_f32, ToFloat(r), CmpMode::EQ);
        kernel_utils::PipeBarrierVec();
        TSELS(row_f16, mask, ones_f16, sel_scratch_f16,
              static_cast<half>(0.0f));
        kernel_utils::PipeBarrierVec();
      }

      if (sub_id == 1) {
        TTRANS(mat_b, mat_bt, trans_tmp);
        kernel_utils::PipeBarrierVec();
      }

      TALLOC<V2CPipe, V2CSlotGlobal, TileSplitAxis::TILE_UP_DOWN>(v2c_pipe,
                                                                  v2c_slot_gm);
      kernel_utils::SetWaitFlag<PIPE_V, PIPE_MTE3>(0);
      if (sub_id == 0) {
        GlobalA a_gm(v2c_slot_gm.data());
        TSTORE(a_gm, mat_a);
      } else {
        GlobalB b_gm(v2c_slot_gm.data());
        TSTORE(b_gm, mat_b);
      }
      kernel_utils::SetWaitFlag<PIPE_MTE3, PIPE_V>(0);
      TPUSH<V2CPipe, V2CSlotGlobal, TileSplitAxis::TILE_UP_DOWN>(v2c_pipe,
                                                                 v2c_slot_gm);

      const bool is_flush =
          (((iter + 1) % kFlushChunks) == 0) || ((iter + 1) == count);
      if (is_flush) {
        TPOP<C2VPipe, C2VSlotGlobal, TileSplitAxis::TILE_UP_DOWN>(c2v_pipe,
                                                                  c2v_slot_gm);
        if (sub_id == 0) {
          for (uint32_t off = 0; off < kTotalBins; off += kChunkLen) {
            ChunkF32Global pf_gm(block_partials_f32 + off);
            ChunkI32Global pi_gm(partials_i32 +
                                 static_cast<uint64_t>(block_idx) * kTotalBins +
                                 off);
            TLOAD(partial_f32_ub, pf_gm);
            kernel_utils::SetWaitFlag<PIPE_MTE2, PIPE_V>(0);
            TCVT(partial_i32_ub, partial_f32_ub, RoundMode::CAST_RINT);
            kernel_utils::PipeBarrierVec();
            if (has_flushed) {
              TLOAD(acc_i32_ub, pi_gm);
              kernel_utils::SetWaitFlag<PIPE_MTE2, PIPE_V>(0);
              TADD(acc_i32_ub, acc_i32_ub, partial_i32_ub);
              kernel_utils::PipeBarrierVec();
              kernel_utils::SetWaitFlag<PIPE_V, PIPE_MTE3>(0);
              TSTORE(pi_gm, acc_i32_ub);
            } else {
              kernel_utils::SetWaitFlag<PIPE_V, PIPE_MTE3>(0);
              TSTORE(pi_gm, partial_i32_ub);
            }
            kernel_utils::SetWaitFlag<PIPE_MTE3, PIPE_MTE2>(0);
          }
          has_flushed = true;
        }
        TFREE<C2VPipe, C2VSlotGlobal, TileSplitAxis::TILE_UP_DOWN>(c2v_pipe,
                                                                   c2v_slot_gm);
      }
    }
  }

  kernel_utils::SyncAll<true>();

  if (block_idx == 0 && sub_id == 0) {
    for (uint32_t off = 0; off < kTotalBins; off += kChunkLen) {
      TEXPANDS(acc_i32_ub, static_cast<int32_t>(0));
      kernel_utils::PipeBarrierVec();
      for (uint32_t b = 0; b < block_num; ++b) {
        ChunkI32Global pi_gm(partials_i32 +
                             static_cast<uint64_t>(b) * kTotalBins + off);
        TLOAD(partial_i32_ub, pi_gm);
        kernel_utils::SetWaitFlag<PIPE_MTE2, PIPE_V>(0);
        TADD(acc_i32_ub, acc_i32_ub, partial_i32_ub);
        kernel_utils::PipeBarrierVec();
        kernel_utils::SetWaitFlag<PIPE_V, PIPE_MTE2>(0);
      }
      ChunkI32Global out_gm(hist_out + off);
      kernel_utils::SetWaitFlag<PIPE_V, PIPE_MTE3>(0);
      TSTORE(out_gm, acc_i32_ub);
      kernel_utils::SetWaitFlag<PIPE_MTE3, PIPE_V>(0);
    }
  }
}

#endif  // defined(__DAV_VEC__)

#if defined(__DAV_CUBE__)

template <uint32_t R, uint32_t C, uint32_t TileLen>
AICORE inline void RunCubeStage(__gm__ half* ws_base,
                                __gm__ float* partials_f32, uint32_t num_chunks,
                                uint32_t block_idx, uint32_t block_num) {
  const uint32_t count =
      num_chunks / block_num + (block_idx < (num_chunks % block_num) ? 1u : 0u);
  constexpr uint32_t kTotalBins = R * C;

  using GlobalA = GlobalTensor<half, TileShape2D<half, R, TileLen, Layout::ND>,
                               BaseShape2D<half, R, TileLen, Layout::ND>>;
  using GlobalB = GlobalTensor<half, TileShape2D<half, TileLen, C, Layout::ND>,
                               BaseShape2D<half, TileLen, C, Layout::ND>>;
  using GlobalC = GlobalTensor<float, TileShape2D<float, R, C, Layout::ND>,
                               BaseShape2D<float, R, C, Layout::ND>>;

  using TileL1A = Tile<TileType::Mat, half, R, TileLen, BLayout::ColMajor, R,
                       TileLen, SLayout::RowMajor, 512>;
  using TileL1B = Tile<TileType::Mat, half, TileLen, C, BLayout::ColMajor,
                       TileLen, C, SLayout::RowMajor, 512>;
  using TileL0A = TileLeft<half, R, TileLen>;
  using TileL0B = TileRight<half, TileLen, C>;
  using TileL0C = TileAcc<float, R, C>;

  TileL1A a_l1;
  TileL1B b_l1;
  TASSIGN(a_l1, 0x0);
  TASSIGN(b_l1, R * TileLen * sizeof(half));

  TileL0A a_l0;
  TileL0B b_l0;
  TileL0C c_l0;
  TASSIGN(a_l0, 0x0);
  TASSIGN(b_l0, 0x0);
  TASSIGN(c_l0, 0x0);

  constexpr uint32_t kSlotElems = (R + C) * TileLen;
  __gm__ half* block_ws =
      ws_base + static_cast<uint64_t>(block_idx) * 2 * kSlotElems;
  __gm__ float* block_partials_f32 =
      partials_f32 + static_cast<uint64_t>(block_idx) * kTotalBins;

  using V2CPipe = TPipe<kFlagV2C, kV2CDir, kSlotElems * sizeof(half), 2>;
  using C2VPipe = TPipe<kFlagC2V, kC2VDir, kTotalBins * sizeof(float), 1>;
  using V2CSlotGlobal = GlobalTensor<half, pto::Shape<1, 1, 1, R, TileLen>,
                                     pto::Stride<1, 1, 1, TileLen, 1>>;
  using C2VSlotGlobal = GlobalTensor<float, pto::Shape<1, 1, 1, R, C>,
                                     pto::Stride<1, 1, 1, C, 1>>;

  V2CPipe v2c_pipe(block_ws, 0x0, 0x0);
  C2VPipe c2v_pipe(block_partials_f32, 0x0, 0x0);
  V2CSlotGlobal v2c_slot_gm;
  C2VSlotGlobal c2v_slot_gm;

  for (uint32_t iter = 0; iter < count; ++iter) {
    TPOP<V2CPipe, V2CSlotGlobal, TileSplitAxis::TILE_UP_DOWN>(v2c_pipe,
                                                              v2c_slot_gm);

    GlobalA a_gm(v2c_slot_gm.data());
    GlobalB b_gm(v2c_slot_gm.data() + R * TileLen);

    TLOAD(a_l1, a_gm);
    TLOAD(b_l1, b_gm);
    kernel_utils::SetWaitFlag<PIPE_MTE2, PIPE_MTE1>(0);
    TFREE<V2CPipe, V2CSlotGlobal, TileSplitAxis::TILE_UP_DOWN>(v2c_pipe,
                                                               v2c_slot_gm);

    TMOV(a_l0, a_l1);
    TMOV(b_l0, b_l1);
    kernel_utils::SetWaitFlag<PIPE_MTE1, PIPE_M>(0);

    if ((iter % kFlushChunks) == 0) {
      TMATMUL(c_l0, a_l0, b_l0);
    } else {
      TMATMUL_ACC(c_l0, c_l0, a_l0, b_l0);
    }
    pipe_barrier(PIPE_ALL);

    const bool is_flush =
        (((iter + 1) % kFlushChunks) == 0) || ((iter + 1) == count);
    if (is_flush) {
      TALLOC<C2VPipe, C2VSlotGlobal, TileSplitAxis::TILE_UP_DOWN>(c2v_pipe,
                                                                  c2v_slot_gm);
      kernel_utils::SetWaitFlag<PIPE_M, PIPE_FIX>(0);
      GlobalC c_gm(c2v_slot_gm.data());
      TSTORE(c_gm, c_l0);
      TPUSH<C2VPipe, C2VSlotGlobal, TileSplitAxis::TILE_UP_DOWN>(c2v_pipe,
                                                                 c2v_slot_gm);
    }
  }
}

#endif  // defined(__DAV_CUBE__)

template <typename InputT, uint32_t R, uint32_t C, uint32_t TileLen>
AICORE inline void RunHistogramCube(__gm__ InputT* ids, __gm__ half* ws_base,
                                    __gm__ float* partials_f32,
                                    __gm__ int32_t* partials_i32,
                                    __gm__ int32_t* hist_out,
                                    uint64_t total_len, uint32_t num_chunks,
                                    uint32_t bins) {
  const uint32_t block_idx = get_block_idx();
  const uint32_t block_num = get_block_num();

#if defined(__DAV_CUBE__)
  (void)ids;
  (void)partials_i32;
  (void)hist_out;
  (void)total_len;
  (void)bins;
  RunCubeStage<R, C, TileLen>(ws_base, partials_f32, num_chunks, block_idx,
                              block_num);
#elif defined(__DAV_VEC__)
  RunVecStage<InputT, R, C, TileLen>(ids, ws_base, partials_f32, partials_i32,
                                     hist_out, total_len, num_chunks, bins,
                                     block_idx, block_num);
#endif
}

template <typename InputT, uint32_t R, uint32_t C>
AICORE inline void DispatchTile(__gm__ InputT* ids, __gm__ half* ws_base,
                                __gm__ float* partials_f32,
                                __gm__ int32_t* partials_i32,
                                __gm__ int32_t* hist_out, uint64_t total_len,
                                uint32_t num_chunks, uint32_t bins,
                                uint32_t tile) {
  switch (tile) {
    case 16:
      RunHistogramCube<InputT, R, C, 16>(ids, ws_base, partials_f32,
                                         partials_i32, hist_out, total_len,
                                         num_chunks, bins);
      break;
    case 32:
      RunHistogramCube<InputT, R, C, 32>(ids, ws_base, partials_f32,
                                         partials_i32, hist_out, total_len,
                                         num_chunks, bins);
      break;
    case 64:
      RunHistogramCube<InputT, R, C, 64>(ids, ws_base, partials_f32,
                                         partials_i32, hist_out, total_len,
                                         num_chunks, bins);
      break;
    case 128:
      RunHistogramCube<InputT, R, C, 128>(ids, ws_base, partials_f32,
                                          partials_i32, hist_out, total_len,
                                          num_chunks, bins);
      break;
  }
}

template <typename InputT>
AICORE inline void DispatchFractal(__gm__ InputT* ids, __gm__ half* ws_base,
                                   __gm__ float* partials_f32,
                                   __gm__ int32_t* partials_i32,
                                   __gm__ int32_t* hist_out, uint64_t total_len,
                                   uint32_t num_chunks, uint32_t bins,
                                   uint32_t rows, uint32_t cols,
                                   uint32_t tile) {
  if (rows == 16 && cols == 16) {
    DispatchTile<InputT, 16, 16>(ids, ws_base, partials_f32, partials_i32,
                                 hist_out, total_len, num_chunks, bins, tile);
  } else if (rows == 16 && cols == 32) {
    DispatchTile<InputT, 16, 32>(ids, ws_base, partials_f32, partials_i32,
                                 hist_out, total_len, num_chunks, bins, tile);
  } else if (rows == 32 && cols == 32) {
    DispatchTile<InputT, 32, 32>(ids, ws_base, partials_f32, partials_i32,
                                 hist_out, total_len, num_chunks, bins, tile);
  } else if (rows == 32 && cols == 64) {
    DispatchTile<InputT, 32, 64>(ids, ws_base, partials_f32, partials_i32,
                                 hist_out, total_len, num_chunks, bins, tile);
  } else if (rows == 64 && cols == 64) {
    DispatchTile<InputT, 64, 64>(ids, ws_base, partials_f32, partials_i32,
                                 hist_out, total_len, num_chunks, bins, tile);
  } else if (rows == 64 && cols == 128) {
    DispatchTile<InputT, 64, 128>(ids, ws_base, partials_f32, partials_i32,
                                  hist_out, total_len, num_chunks, bins, tile);
  } else if (rows == 128 && cols == 128) {
    DispatchTile<InputT, 128, 128>(ids, ws_base, partials_f32, partials_i32,
                                   hist_out, total_len, num_chunks, bins, tile);
  }
}

}  // namespace

extern "C" __global__ AICORE void histogram_cube_u8(
    __gm__ void* ids, __gm__ void* ws_base, __gm__ void* partials_f32,
    __gm__ void* partials_i32, __gm__ void* hist_out, uint64_t total_len,
    uint32_t num_chunks, uint32_t bins, uint32_t rows, uint32_t cols,
    uint32_t tile) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  DispatchFractal<uint8_t>(
      (__gm__ uint8_t*)ids, (__gm__ half*)ws_base, (__gm__ float*)partials_f32,
      (__gm__ int32_t*)partials_i32, (__gm__ int32_t*)hist_out, total_len,
      num_chunks, bins, rows, cols, tile);
}

extern "C" __global__ AICORE void histogram_cube_i16(
    __gm__ void* ids, __gm__ void* ws_base, __gm__ void* partials_f32,
    __gm__ void* partials_i32, __gm__ void* hist_out, uint64_t total_len,
    uint32_t num_chunks, uint32_t bins, uint32_t rows, uint32_t cols,
    uint32_t tile) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  DispatchFractal<int16_t>(
      (__gm__ int16_t*)ids, (__gm__ half*)ws_base, (__gm__ float*)partials_f32,
      (__gm__ int32_t*)partials_i32, (__gm__ int32_t*)hist_out, total_len,
      num_chunks, bins, rows, cols, tile);
}

extern "C" __global__ AICORE void histogram_cube_i32(
    __gm__ void* ids, __gm__ void* ws_base, __gm__ void* partials_f32,
    __gm__ void* partials_i32, __gm__ void* hist_out, uint64_t total_len,
    uint32_t num_chunks, uint32_t bins, uint32_t rows, uint32_t cols,
    uint32_t tile) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  DispatchFractal<int32_t>(
      (__gm__ int32_t*)ids, (__gm__ half*)ws_base, (__gm__ float*)partials_f32,
      (__gm__ int32_t*)partials_i32, (__gm__ int32_t*)hist_out, total_len,
      num_chunks, bins, rows, cols, tile);
}

extern "C" void pto_launch_histogram_cube_u8(
    uint32_t blockDim, void* stream, void* ids, void* ws_base,
    void* partials_f32, void* partials_i32, void* hist_out, uint64_t total_len,
    uint32_t num_chunks, uint32_t bins, uint32_t rows, uint32_t cols,
    uint32_t tile) {
  histogram_cube_u8<<<blockDim, nullptr, stream>>>(
      (__gm__ void*)ids, (__gm__ void*)ws_base, (__gm__ void*)partials_f32,
      (__gm__ void*)partials_i32, (__gm__ void*)hist_out, total_len, num_chunks,
      bins, rows, cols, tile);
}

extern "C" void pto_launch_histogram_cube_i16(
    uint32_t blockDim, void* stream, void* ids, void* ws_base,
    void* partials_f32, void* partials_i32, void* hist_out, uint64_t total_len,
    uint32_t num_chunks, uint32_t bins, uint32_t rows, uint32_t cols,
    uint32_t tile) {
  histogram_cube_i16<<<blockDim, nullptr, stream>>>(
      (__gm__ void*)ids, (__gm__ void*)ws_base, (__gm__ void*)partials_f32,
      (__gm__ void*)partials_i32, (__gm__ void*)hist_out, total_len, num_chunks,
      bins, rows, cols, tile);
}

extern "C" void pto_launch_histogram_cube_i32(
    uint32_t blockDim, void* stream, void* ids, void* ws_base,
    void* partials_f32, void* partials_i32, void* hist_out, uint64_t total_len,
    uint32_t num_chunks, uint32_t bins, uint32_t rows, uint32_t cols,
    uint32_t tile) {
  histogram_cube_i32<<<blockDim, nullptr, stream>>>(
      (__gm__ void*)ids, (__gm__ void*)ws_base, (__gm__ void*)partials_f32,
      (__gm__ void*)partials_i32, (__gm__ void*)hist_out, total_len, num_chunks,
      bins, rows, cols, tile);
}
