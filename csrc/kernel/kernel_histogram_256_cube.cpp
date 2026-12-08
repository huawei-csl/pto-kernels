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

constexpr uint32_t kRadix = 16;
constexpr uint32_t kBins = kRadix * kRadix;
constexpr uint32_t kMaxTile = 128;
// Flush L0C fp32 accumulators to UB int32 well before 2^24 (16,777,216) so
// every integer bin count stays exact even for inputs up to INT32_MAX.
constexpr uint32_t kFlushChunks = 8192;

// Cross-core / intra-block sync flag IDs (kept in 0..7 so flag + 16 never
// collides on A5).
constexpr uint16_t kFlagSlotReady0 = 0;
constexpr uint16_t kFlagSlotReady1 = 1;
constexpr uint16_t kFlagSlotDone0 = 2;
constexpr uint16_t kFlagSlotDone1 = 3;
constexpr uint16_t kFlagFlushReady = 4;
constexpr uint16_t kFlagFlushDone = 5;

AICORE inline float ToFloat(uint32_t value) {
  return static_cast<float>(static_cast<int32_t>(value));
}

template <pipe_t Pipe>
AICORE inline void SignalVecToCube(uint16_t flag) {
#if __CCE_AICORE__ == 220
  kernel_utils::SetCrossFlag<Pipe>(flag);
#else
  pipe_barrier(PIPE_ALL);
  set_intra_block(Pipe, flag);
#endif
}

AICORE inline void WaitVecAtCube(uint16_t flag) {
#if __CCE_AICORE__ == 220
  wait_flag_dev(flag);
#else
  kernel_utils::WaitBothVecOnA5<PIPE_MTE2>(flag);
  pipe_barrier(PIPE_ALL);
#endif
}

template <pipe_t Pipe>
AICORE inline void SignalCubeToVec(uint16_t flag) {
#if __CCE_AICORE__ == 220
  kernel_utils::SetCrossFlag<Pipe>(flag);
#else
  pipe_barrier(PIPE_ALL);
  kernel_utils::SignalBothVecOnA5<Pipe>(flag);
#endif
}

template <pipe_t Pipe>
AICORE inline void WaitCubeAtVec(uint16_t flag) {
#if __CCE_AICORE__ == 220
  wait_flag_dev(flag);
#else
  wait_intra_block(Pipe, flag);
  pipe_barrier(PIPE_ALL);
#endif
}

#if defined(__DAV_VEC__)

// UB layout (all offsets 32-byte aligned, sized for kMaxTile = 128).
constexpr uint32_t kUbInU8 = 0;
constexpr uint32_t kUbValF16 = kUbInU8 + kMaxTile * sizeof(uint8_t);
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
constexpr uint32_t kUbMatDst = kUbMatSrc + kRadix * kMaxTile * sizeof(half);
constexpr uint32_t kUbTransTmp = kUbMatDst + kMaxTile * kRadix * sizeof(half);
constexpr uint32_t kUbPartialF32 =
    kUbTransTmp + kRadix * kMaxTile * sizeof(half);
constexpr uint32_t kUbPartialI32 = kUbPartialF32 + kBins * sizeof(float);
constexpr uint32_t kUbAccI32 = kUbPartialI32 + kBins * sizeof(int32_t);

template <uint32_t TileLen>
AICORE inline void RunVecStage(__gm__ uint8_t* ids, __gm__ half* ws_base,
                               __gm__ float* partials_f32,
                               __gm__ int32_t* partials_i32,
                               __gm__ int32_t* hist_out, uint64_t total_len,
                               uint32_t num_chunks, uint32_t block_idx,
                               uint32_t block_num) {
  set_mask_norm();
  set_vector_mask(-1, -1);

  const uint32_t sub_id = get_subblockid();
  const uint32_t count =
      num_chunks / block_num + (block_idx < (num_chunks % block_num) ? 1u : 0u);
  const uint32_t begin =
      block_idx * (num_chunks / block_num) +
      (block_idx < (num_chunks % block_num) ? block_idx
                                            : (num_chunks % block_num));

  using FlatU8Shape = pto::Shape<1, 1, 1, 1, DYNAMIC>;
  using FlatU8Stride = pto::Stride<1, 1, 1, 1, 1>;
  using GlobalU8 = pto::GlobalTensor<uint8_t, FlatU8Shape, FlatU8Stride>;
  using InU8Tile =
      Tile<TileType::Vec, uint8_t, 1, kMaxTile, BLayout::RowMajor, 1, DYNAMIC>;
  using FullU8Tile =
      Tile<TileType::Vec, uint8_t, 1, kMaxTile, BLayout::RowMajor, 1, TileLen>;
  using FullF16Tile = Tile<TileType::Vec, half, 1, TileLen>;
  using FullF32Tile = Tile<TileType::Vec, float, 1, TileLen>;
  using FullI32Tile = Tile<TileType::Vec, int32_t, 1, TileLen>;
  using MaskTile = Tile<TileType::Vec, uint8_t, 1, 32>;
  using SelScratchF32 =
      Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, 1>;
  using SelScratchF16 =
      Tile<TileType::Vec, half, 1, 16, BLayout::RowMajor, 1, 1>;

  using MatRowMajorA = Tile<TileType::Vec, half, kRadix, TileLen,
                            BLayout::RowMajor, kRadix, TileLen>;
  using MatRowMajorB = Tile<TileType::Vec, half, TileLen, kRadix,
                            BLayout::RowMajor, TileLen, kRadix>;
  using GlobalA =
      GlobalTensor<half, TileShape2D<half, kRadix, TileLen, Layout::ND>,
                   BaseShape2D<half, kRadix, TileLen, Layout::ND>>;
  using GlobalB =
      GlobalTensor<half, TileShape2D<half, TileLen, kRadix, Layout::ND>,
                   BaseShape2D<half, TileLen, kRadix, Layout::ND>>;

  using BinsF32Tile = Tile<TileType::Vec, float, 1, kBins>;
  using BinsI32Tile = Tile<TileType::Vec, int32_t, 1, kBins>;
  using BinsF32Global =
      GlobalTensor<float, TileShape2D<float, 1, kBins, Layout::ND>,
                   BaseShape2D<float, 1, kBins, Layout::ND>>;
  using BinsI32Global =
      GlobalTensor<int32_t, TileShape2D<int32_t, 1, kBins, Layout::ND>,
                   BaseShape2D<int32_t, 1, kBins, Layout::ND>>;

  FullU8Tile full_u8;
  FullF16Tile val_f16, ones_f16;
  FullF32Tile val_f32, scaled_f32, high_f32, low_f32, iota_f32;
  FullI32Tile high_i32;
  MaskTile mask;
  SelScratchF32 sel_scratch_f32;
  SelScratchF16 sel_scratch_f16;
  MatRowMajorA mat_src, trans_tmp;
  MatRowMajorB mat_dst;
  BinsF32Tile partial_f32_ub;
  BinsI32Tile partial_i32_ub, acc_i32_ub;

  TASSIGN(full_u8, kUbInU8);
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
  TASSIGN(mat_src, kUbMatSrc);
  TASSIGN(mat_dst, kUbMatDst);
  TASSIGN(trans_tmp, kUbTransTmp);
  TASSIGN(partial_f32_ub, kUbPartialF32);
  TASSIGN(partial_i32_ub, kUbPartialI32);
  TASSIGN(acc_i32_ub, kUbAccI32);

  // Initialize constants once per block.
  TEXPANDS(ones_f16, static_cast<half>(1.0f));
  if (sub_id == 0) {
    TEXPANDS(acc_i32_ub, static_cast<int32_t>(0));
  }
  for (uint32_t j = 0; j < TileLen; ++j) {
    iota_f32.SetValue(j, ToFloat(j));
  }
  kernel_utils::SetWaitFlag<PIPE_S, PIPE_V>(0);

  constexpr uint32_t kSlotElems = 2 * kRadix * TileLen;
  __gm__ half* block_ws =
      ws_base + static_cast<uint64_t>(block_idx) * 2 * kSlotElems;

  for (uint32_t iter = 0; iter < count; ++iter) {
    const uint32_t chunk_idx = begin + iter;
    const uint64_t elem_offset = static_cast<uint64_t>(chunk_idx) * TileLen;
    const uint64_t rem = total_len - elem_offset;
    const uint32_t valid_len =
        rem < TileLen ? static_cast<uint32_t>(rem) : TileLen;

    InU8Tile in_u8(valid_len);
    TASSIGN(in_u8, kUbInU8);
    GlobalU8 ids_global(ids + elem_offset, {static_cast<int32_t>(valid_len)});
    TLOAD(in_u8, ids_global);
    kernel_utils::SetWaitFlag<PIPE_MTE2, PIPE_V>(0);

    TCVT(val_f16, full_u8, RoundMode::CAST_NONE);
    kernel_utils::PipeBarrierVec();
    TCVT(val_f32, val_f16, RoundMode::CAST_NONE);
    kernel_utils::PipeBarrierVec();
    TMULS(scaled_f32, val_f32, 0.0625f);
    kernel_utils::PipeBarrierVec();
    TCVT(high_i32, scaled_f32, RoundMode::CAST_FLOOR);
    kernel_utils::PipeBarrierVec();
    TCVT(high_f32, high_i32, RoundMode::CAST_RINT);
    kernel_utils::PipeBarrierVec();

    FullF32Tile& target_f32 = (sub_id == 0) ? high_f32 : low_f32;
    if (sub_id == 1) {
      TMULS(scaled_f32, high_f32, 16.0f);
      kernel_utils::PipeBarrierVec();
      TSUB(low_f32, val_f32, scaled_f32);
      kernel_utils::PipeBarrierVec();
    }

    if (valid_len < TileLen) {
      TCMPS(mask, iota_f32, ToFloat(valid_len), CmpMode::LT);
      kernel_utils::PipeBarrierVec();
      TSELS(target_f32, mask, target_f32, sel_scratch_f32, -1.0f);
      kernel_utils::PipeBarrierVec();
    }

    // Build 16 x TileLen one-hot matrix in mat_src.
    for (uint32_t r = 0; r < kRadix; ++r) {
      FullF16Tile row_f16;
      TASSIGN(row_f16, kUbMatSrc + r * TileLen * sizeof(half));
      TCMPS(mask, target_f32, ToFloat(r), CmpMode::EQ);
      kernel_utils::PipeBarrierVec();
      TSELS(row_f16, mask, ones_f16, sel_scratch_f16, static_cast<half>(0.0f));
      kernel_utils::PipeBarrierVec();
    }

    if (sub_id == 1) {
      TTRANS(mat_dst, mat_src, trans_tmp);
      kernel_utils::PipeBarrierVec();
    }

    const uint32_t slot = iter & 1u;
    if (iter >= 2) {
      WaitCubeAtVec<PIPE_MTE3>(slot == 0 ? kFlagSlotDone0 : kFlagSlotDone1);
    }

    __gm__ half* slot_ptr = block_ws + slot * kSlotElems;
    kernel_utils::SetWaitFlag<PIPE_V, PIPE_MTE3>(0);
    if (sub_id == 0) {
      GlobalA a_gm(slot_ptr);
      TSTORE(a_gm, mat_src);
    } else {
      GlobalB b_gm(slot_ptr + kRadix * TileLen);
      TSTORE(b_gm, mat_dst);
    }
    kernel_utils::SetWaitFlag<PIPE_MTE3, PIPE_V>(0);
    SignalVecToCube<PIPE_MTE3>(slot == 0 ? kFlagSlotReady0 : kFlagSlotReady1);

    const bool is_flush =
        (((iter + 1) % kFlushChunks) == 0) || ((iter + 1) == count);
    if (is_flush) {
      WaitCubeAtVec<PIPE_MTE2>(kFlagFlushReady);
      if (sub_id == 0) {
        BinsF32Global pf_gm(partials_f32 +
                            static_cast<uint64_t>(block_idx) * kBins);
        TLOAD(partial_f32_ub, pf_gm);
        kernel_utils::SetWaitFlag<PIPE_MTE2, PIPE_V>(0);
        TCVT(partial_i32_ub, partial_f32_ub, RoundMode::CAST_RINT);
        kernel_utils::PipeBarrierVec();
        TADD(acc_i32_ub, acc_i32_ub, partial_i32_ub);
        kernel_utils::PipeBarrierVec();
      }
      if ((iter + 1) < count) {
        SignalVecToCube<PIPE_MTE2>(kFlagFlushDone);
      }
    }
  }

  if (count > 0 && sub_id == 0) {
    BinsI32Global pi_gm(partials_i32 +
                        static_cast<uint64_t>(block_idx) * kBins);
    kernel_utils::SetWaitFlag<PIPE_V, PIPE_MTE3>(0);
    TSTORE(pi_gm, acc_i32_ub);
  }

  kernel_utils::SyncAll<true>();

  if (block_idx == 0 && sub_id == 0) {
    TEXPANDS(acc_i32_ub, static_cast<int32_t>(0));
    kernel_utils::PipeBarrierVec();
    for (uint32_t b = 0; b < block_num; ++b) {
      BinsI32Global pi_gm(partials_i32 + static_cast<uint64_t>(b) * kBins);
      TLOAD(partial_i32_ub, pi_gm);
      kernel_utils::SetWaitFlag<PIPE_MTE2, PIPE_V>(0);
      TADD(acc_i32_ub, acc_i32_ub, partial_i32_ub);
      kernel_utils::PipeBarrierVec();
      kernel_utils::SetWaitFlag<PIPE_V, PIPE_MTE2>(0);
    }
    BinsI32Global out_gm(hist_out);
    kernel_utils::SetWaitFlag<PIPE_V, PIPE_MTE3>(0);
    TSTORE(out_gm, acc_i32_ub);
  }
}

#endif  // defined(__DAV_VEC__)

#if defined(__DAV_CUBE__)

template <uint32_t TileLen>
AICORE inline void RunCubeStage(__gm__ half* ws_base,
                                __gm__ float* partials_f32, uint32_t num_chunks,
                                uint32_t block_idx, uint32_t block_num) {
  const uint32_t count =
      num_chunks / block_num + (block_idx < (num_chunks % block_num) ? 1u : 0u);

  using GlobalA =
      GlobalTensor<half, TileShape2D<half, kRadix, TileLen, Layout::ND>,
                   BaseShape2D<half, kRadix, TileLen, Layout::ND>>;
  using GlobalB =
      GlobalTensor<half, TileShape2D<half, TileLen, kRadix, Layout::ND>,
                   BaseShape2D<half, TileLen, kRadix, Layout::ND>>;
  using GlobalC =
      GlobalTensor<float, TileShape2D<float, kRadix, kRadix, Layout::ND>,
                   BaseShape2D<float, kRadix, kRadix, Layout::ND>>;

  using TileL1A = Tile<TileType::Mat, half, kRadix, TileLen, BLayout::ColMajor,
                       kRadix, TileLen, SLayout::RowMajor, 512>;
  using TileL1B = Tile<TileType::Mat, half, TileLen, kRadix, BLayout::ColMajor,
                       TileLen, kRadix, SLayout::RowMajor, 512>;
  using TileL0A = TileLeft<half, kRadix, TileLen>;
  using TileL0B = TileRight<half, TileLen, kRadix>;
  using TileL0C = TileAcc<float, kRadix, kRadix>;

  TileL1A a_l1;
  TileL1B b_l1;
  TASSIGN(a_l1, 0x0);
  TASSIGN(b_l1, kRadix * TileLen * sizeof(half));

  TileL0A a_l0;
  TileL0B b_l0;
  TileL0C c_l0;
  TASSIGN(a_l0, 0x0);
  TASSIGN(b_l0, 0x0);
  TASSIGN(c_l0, 0x0);

  constexpr uint32_t kSlotElems = 2 * kRadix * TileLen;
  __gm__ half* block_ws =
      ws_base + static_cast<uint64_t>(block_idx) * 2 * kSlotElems;
  GlobalC c_gm(partials_f32 + static_cast<uint64_t>(block_idx) * kBins);

  for (uint32_t iter = 0; iter < count; ++iter) {
    const uint32_t slot = iter & 1u;
    WaitVecAtCube(slot == 0 ? kFlagSlotReady0 : kFlagSlotReady1);

    __gm__ half* slot_ptr = block_ws + slot * kSlotElems;
    GlobalA a_gm(slot_ptr);
    GlobalB b_gm(slot_ptr + kRadix * TileLen);

    TLOAD(a_l1, a_gm);
    TLOAD(b_l1, b_gm);
    kernel_utils::SetWaitFlag<PIPE_MTE2, PIPE_MTE1>(0);
    if (iter + 2 < count) {
      SignalCubeToVec<PIPE_MTE2>(slot == 0 ? kFlagSlotDone0 : kFlagSlotDone1);
    }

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
      kernel_utils::SetWaitFlag<PIPE_M, PIPE_FIX>(0);
      TSTORE(c_gm, c_l0);
      SignalCubeToVec<PIPE_FIX>(kFlagFlushReady);
      if ((iter + 1) < count) {
        WaitVecAtCube(kFlagFlushDone);
      }
    }
  }
}

#endif  // defined(__DAV_CUBE__)

template <uint32_t TileLen>
AICORE inline void RunHistogram256Cube(
    __gm__ uint8_t* ids, __gm__ half* ws_base, __gm__ float* partials_f32,
    __gm__ int32_t* partials_i32, __gm__ int32_t* hist_out, uint64_t total_len,
    uint32_t num_chunks, uint64_t ffts_addr) {
  set_ffts_base_addr(ffts_addr);
  const uint32_t block_idx = get_block_idx();
  const uint32_t block_num = get_block_num();

#if defined(__DAV_CUBE__)
  (void)ids;
  (void)partials_i32;
  (void)hist_out;
  (void)total_len;
  RunCubeStage<TileLen>(ws_base, partials_f32, num_chunks, block_idx,
                        block_num);
#elif defined(__DAV_VEC__)
  RunVecStage<TileLen>(ids, ws_base, partials_f32, partials_i32, hist_out,
                       total_len, num_chunks, block_idx, block_num);
#endif
}

}  // namespace

extern "C" __global__ AICORE void histogram_256_cube(
    __gm__ void* ffts_addr, __gm__ void* ids, __gm__ void* ws_base,
    __gm__ void* partials_f32, __gm__ void* partials_i32, __gm__ void* hist_out,
    uint64_t total_len, uint32_t num_chunks, uint32_t tile) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  const uint64_t ffts = reinterpret_cast<uint64_t>(ffts_addr);
  switch (tile) {
    case 16:
      RunHistogram256Cube<16>(
          (__gm__ uint8_t*)ids, (__gm__ half*)ws_base,
          (__gm__ float*)partials_f32, (__gm__ int32_t*)partials_i32,
          (__gm__ int32_t*)hist_out, total_len, num_chunks, ffts);
      break;
    case 32:
      RunHistogram256Cube<32>(
          (__gm__ uint8_t*)ids, (__gm__ half*)ws_base,
          (__gm__ float*)partials_f32, (__gm__ int32_t*)partials_i32,
          (__gm__ int32_t*)hist_out, total_len, num_chunks, ffts);
      break;
    case 64:
      RunHistogram256Cube<64>(
          (__gm__ uint8_t*)ids, (__gm__ half*)ws_base,
          (__gm__ float*)partials_f32, (__gm__ int32_t*)partials_i32,
          (__gm__ int32_t*)hist_out, total_len, num_chunks, ffts);
      break;
    case 128:
      RunHistogram256Cube<128>(
          (__gm__ uint8_t*)ids, (__gm__ half*)ws_base,
          (__gm__ float*)partials_f32, (__gm__ int32_t*)partials_i32,
          (__gm__ int32_t*)hist_out, total_len, num_chunks, ffts);
      break;
  }
}

extern "C" void pto_launch_histogram_256_cube(
    uint32_t blockDim, void* stream, void* ffts_addr, void* ids, void* ws_base,
    void* partials_f32, void* partials_i32, void* hist_out, uint64_t total_len,
    uint32_t num_chunks, uint32_t tile) {
  histogram_256_cube<<<blockDim, nullptr, stream>>>(
      (__gm__ void*)ffts_addr, (__gm__ void*)ids, (__gm__ void*)ws_base,
      (__gm__ void*)partials_f32, (__gm__ void*)partials_i32,
      (__gm__ void*)hist_out, total_len, num_chunks, tile);
}
