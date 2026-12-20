/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
All rights reserved.

See LICENSE in the root of the software repository:
https://github.com/huawei-csl/pto-kernels/
for the full License text.
*/

// ============================================================================
// kernel_wy_fast.cpp — WY representation for GatedDeltaNet chunk recurrence
//
// Computes the WY update matrices U and W for each chunk of C tokens:
//   U = A2 @ V     where A2 = A * beta_2d        (beta-scaled attention)
//   W = A1 @ K     where A1 = A * (exp(g)*beta)_2d (gate+beta-scaled attention)
//
// Inputs:
//   K    [total_tokens, Hg, D] half — key vectors (BSND; stride Hg*D)
//   V    [total_tokens, H,  D] half — value vectors (BSND; stride H*D)
//   Beta [H, total_tokens]    half — decay factor per value head
//   (pre-transposed) G    [H, total_tokens]    float — gate values per value
//   head (pre-transposed) A    [total_tokens, H, C] half — triangular attention
//   matrix (BSND; stride H*C)
//
// Outputs:
//   W    [total_tokens, H, D] half — W = A1 @ K
//   U    [total_tokens, H, D] half — U = A2 @ V
//
// Architecture: Vec-then-Cube cooperative kernel using cross-core FFTS sync.
//   Vec core: compute A2 = A*beta_2d and A1 = A*(exp(g)*beta)_2d, store to
//   workspace Cube core: load workspaces, GEMM U = A2 @ V and W = A1 @ K, store
//   to GM
//
// Cross-core sync flags:
//   Vec→Cube: flag 2 (A2 workspace ready), flag 1 (A1 workspace ready)
//   Cube→Vec: flag 3 (U done, A2 slot free), flag 4 (W done, A1 slot free)
// ============================================================================

#include "kernel_utils.h"
using namespace pto;
using namespace kernel_utils;

// ── Compile-time configuration (overridable at build time via -D flags) ──
#ifndef GDN_H
#define GDN_H 16
#endif

#ifndef GDN_HG
#define GDN_HG GDN_H
#endif

#ifndef GDN_D
#define GDN_D 128
#endif

#ifndef GDN_C
#define GDN_C 128
#endif

#ifdef __CCE_AICORE__

namespace {

template <typename T, int Rows, int Cols, int RowValid = Rows,
          int ColValid = Cols>
using TileMatL1 = pto::Tile<pto::TileType::Mat, T, Rows, Cols,
                            pto::BLayout::ColMajor, RowValid, ColValid,
                            pto::SLayout::RowMajor, 512, pto::PadValue::Zero>;

template <typename T, int Rows, int Cols, int RowValid = Rows,
          int ColValid = Cols>
using TileMatL1ZN = pto::Tile<pto::TileType::Mat, T, Rows, Cols,
                              pto::BLayout::RowMajor, RowValid, ColValid,
                              pto::SLayout::ColMajor, 512, pto::PadValue::Zero>;

template <typename T, int Rows, int Cols, int RowValid = Rows,
          int ColValid = Cols>
using TileMatL0A = pto::Tile<pto::TileType::Left, T, Rows, Cols,
                             GetOuterLayout(true), RowValid, ColValid,
                             pto::SLayout::RowMajor, 512, pto::PadValue::Zero>;

template <typename T, int Rows, int Cols, int RowValid = Rows,
          int ColValid = Cols>
using TileMatL0B = pto::Tile<pto::TileType::Right, T, Rows, Cols,
                             GetOuterLayout(false), RowValid, ColValid,
                             pto::SLayout::ColMajor, 512, pto::PadValue::Zero>;

template <typename T, int Rows, int Cols, int RowValid = Rows,
          int ColValid = Cols, pto::PadValue PadVal = pto::PadValue::Null>
using TileUbDataND =
    pto::Tile<pto::TileType::Vec, T, Rows, Cols, pto::BLayout::RowMajor,
              RowValid, ColValid, pto::SLayout::NoneBox, 512, PadVal>;

template <typename T, int Rows, int Cols, int RowValid = Rows,
          int ColValid = Cols, pto::PadValue PadVal = pto::PadValue::Null>
using TileUbDataDN =
    pto::Tile<pto::TileType::Vec, T, Rows, Cols, pto::BLayout::ColMajor,
              RowValid, ColValid, pto::SLayout::NoneBox, 512, PadVal>;

using GmShape2D = pto::Shape<1, 1, 1, pto::DYNAMIC, pto::DYNAMIC>;
using GmStride2D = pto::Stride<1, 1, 1, pto::DYNAMIC, 1>;

template <typename T>
using GmTensor2D = pto::GlobalTensor<T, GmShape2D, GmStride2D>;

template <typename T, int32_t Rows, int32_t Cols>
using DynMatL1 = pto::Tile<pto::TileType::Mat, T, Rows, Cols,
                           pto::BLayout::ColMajor, pto::DYNAMIC, pto::DYNAMIC,
                           pto::SLayout::RowMajor, 512, pto::PadValue::Zero>;

template <typename T, int32_t Rows, int32_t Cols,
          pto::PadValue PadVal = pto::PadValue::Null>
using DynVecTile =
    pto::Tile<pto::TileType::Vec, T, Rows, Cols, pto::BLayout::RowMajor,
              pto::DYNAMIC, pto::DYNAMIC, pto::SLayout::NoneBox, 512, PadVal>;

template <typename T, int32_t Rows, int32_t Cols>
using DynAccTile = pto::TileAcc<T, Rows, Cols, pto::DYNAMIC, pto::DYNAMIC>;

// K-sliced matmul helper: C = A @ B (optionally transposed).
// Splits K into 128-wide L0 blocks, accumulates into C.
template <typename T1, typename T2, uint32_t M, uint32_t N, uint32_t K,
          uint32_t validM = M, uint32_t validN = N, uint32_t validK = K,
          uint32_t K_tail, bool transpose_A = false, bool transpose_B = false>
AICORE PTO_INLINE void gemm_v0(
    std::conditional_t<transpose_A, TileMatL1<T1, K, M, validK, validM>,
                       TileMatL1<T1, M, K, validM, validK>>& A,
    std::conditional_t<transpose_B, TileMatL1<T1, N, K, validN, validK>,
                       TileMatL1<T1, K, N, validK, validN>>& B,
    pto::TileAcc<T2, M, N, validM, validN>& C, bool clear) {
  constexpr uint32_t kL0Size = 128;
  const uint32_t kL0split = (K + kL0Size - 1) / kL0Size;

  auto war_event_id = (event_t)(((int)EVENT_ID0 + 1) % 8);
  set_flag(PIPE_MTE2, PIPE_MTE1, war_event_id);
  wait_flag(PIPE_MTE2, PIPE_MTE1, war_event_id);

  for (uint32_t kL0Idx = 0; kL0Idx < kL0split; ++kL0Idx) {
    const bool initflag = clear && (kL0Idx == 0);
    const bool is_tail_block = (kL0Idx == kL0split - 1);

    if (is_tail_block) {
      TileMatL0A<T1, M, K_tail, M, K_tail> l0a;
      TileMatL0B<T1, K_tail, N, K_tail, N> l0b;
      pto::TASSIGN(l0a, 0x0);
      pto::TASSIGN(l0b, 0x0);

      set_flag(PIPE_M, PIPE_MTE1, war_event_id);
      wait_flag(PIPE_M, PIPE_MTE1, war_event_id);

      if constexpr (!transpose_A) {
        pto::TEXTRACT(l0a, A, 0, kL0Idx * K_tail);
      } else {
        TileMatL1ZN<T1, M, K, validM, validK> A_t;
        pto::TRESHAPE(A_t, A);
        pto::TEXTRACT(l0a, A_t, 0, kL0Idx * K_tail);
      }

      if constexpr (!transpose_B) {
        pto::TEXTRACT(l0b, B, kL0Idx * K_tail, 0);
      } else {
        TileMatL1ZN<T1, K, N, validK, validN> B_t;
        pto::TRESHAPE(B_t, B);
        pto::TEXTRACT(l0b, B_t, kL0Idx * K_tail, 0);
      }

      set_flag(PIPE_MTE1, PIPE_M, war_event_id);
      wait_flag(PIPE_MTE1, PIPE_M, war_event_id);

      if (initflag) {
        pto::TMATMUL(C, l0a, l0b);
      } else {
        pto::TMATMUL_ACC(C, C, l0a, l0b);
      }
    } else {
      TileMatL0A<T1, M, kL0Size, M, kL0Size> l0a;
      TileMatL0B<T1, kL0Size, N, kL0Size, N> l0b;
      pto::TASSIGN(l0a, 0x0);
      pto::TASSIGN(l0b, 0x0);

      set_flag(PIPE_M, PIPE_MTE1, war_event_id);
      wait_flag(PIPE_M, PIPE_MTE1, war_event_id);

      set_flag(PIPE_FIX, PIPE_M, war_event_id);
      wait_flag(PIPE_FIX, PIPE_M, war_event_id);

      if constexpr (!transpose_A) {
        pto::TEXTRACT(l0a, A, 0, kL0Idx * kL0Size);
      } else {
        TileMatL1ZN<T1, M, K, validM, validK> A_t;
        pto::TRESHAPE(A_t, A);
        pto::TEXTRACT(l0a, A_t, 0, kL0Idx * kL0Size);
      }

      if constexpr (!transpose_B) {
        pto::TEXTRACT(l0b, B, kL0Idx * kL0Size, 0);
      } else {
        TileMatL1ZN<T1, K, N, validK, validN> B_t;
        pto::TRESHAPE(B_t, B);
        pto::TEXTRACT(l0b, B_t, kL0Idx * kL0Size, 0);
      }

      set_flag(PIPE_MTE1, PIPE_M, war_event_id);
      wait_flag(PIPE_MTE1, PIPE_M, war_event_id);

      if (initflag) {
        pto::TMATMUL(C, l0a, l0b);
      } else {
        pto::TMATMUL_ACC(C, C, l0a, l0b);
      }

      set_flag(PIPE_MTE1, PIPE_MTE2, war_event_id);
      wait_flag(PIPE_MTE1, PIPE_MTE2, war_event_id);
    }
  }

  set_flag(PIPE_MTE1, PIPE_MTE2, war_event_id);
  wait_flag(PIPE_MTE1, PIPE_MTE2, war_event_id);

  set_flag(PIPE_M, PIPE_FIX, war_event_id);
  wait_flag(PIPE_M, PIPE_FIX, war_event_id);
}

}  // namespace

#endif  // __CCE_AICORE__

template <int32_t NumHeads, int32_t NumKeyHeads, int32_t HiddenSize,
          int32_t ChunkSize>
AICORE void wy_fast_kernel(__gm__ half* K_handle, __gm__ half* V_handle,
                           __gm__ half* Beta_handle, __gm__ float* G_handle,
                           __gm__ half* A_handle,
                           __gm__ half* workspace_a1_handle,
                           __gm__ half* workspace_a2_handle,
                           __gm__ half* W_handle, __gm__ half* U_handle,
                           __gm__ int32_t* cu_seqlens, int64_t batch_size,
                           int64_t seq_len, int64_t total_tokens) {
  // WY recompute:
  //   A2[:, j] = A[:, j] * beta_j
  //   A1[:, j] = A[:, j] * exp(g_j) * beta_j
  //   U = A2 @ V,   W = A1 @ K
  constexpr int32_t HalfChunk = ChunkSize / 2;
  constexpr uint32_t KTail = (HiddenSize % 128 == 0) ? 128 : (HiddenSize % 128);

  constexpr int32_t H = NumHeads;
  constexpr int32_t Hg = NumKeyHeads;
  static_assert(Hg > 0 && H % Hg == 0,
                "NumHeads must be divisible by NumKeyHeads");
  constexpr int32_t GROUP = H / Hg;
  constexpr int32_t BSND_V_STRIDE = H * HiddenSize;
  constexpr int32_t BSND_QK_STRIDE = Hg * HiddenSize;

  constexpr int32_t GHeadTileCols = ((NumHeads + 7) / 8) * 8;
  constexpr int32_t BetaHeadTileCols = ((NumHeads + 15) / 16) * 16;

  // ── UB address map ───────────────────────────────────────────────────
  constexpr int32_t BetaHalfUbAddr = 0;
  constexpr int32_t A1HalfUbAddr = 256;
  constexpr int32_t BetaUbAddr = 16640;
  constexpr int32_t BetaRUbAddr = 17152;
  constexpr int32_t Beta2dUbAddr = 17664;
  constexpr int32_t TmpUbAddr = 50432;
  constexpr int32_t A1UbAddr = 75008;
  constexpr int32_t A2UbAddr = 107776;
  constexpr int32_t A2HalfUbAddr = 140544;
  constexpr int32_t GUbAddr = 156928;
  constexpr int32_t GRUbAddr = 157440;
  constexpr int32_t G2dUbAddr = 157952;

  constexpr int32_t GBlockUbAddr = TmpUbAddr;
  constexpr int32_t BetaBlockUbAddr = TmpUbAddr;

  constexpr int32_t WsA1Size = ChunkSize * ChunkSize;
  constexpr int32_t WsA2Size = ChunkSize * ChunkSize;

  auto cid = get_block_idx();
  auto vid = get_subblockid();

  int64_t num_seqs = batch_size;

  // ── Vec UB tile declarations ──────────────────────────────────────────
  TileUbDataND<half, 1, ChunkSize, 1, ChunkSize, pto::PadValue::Zero>
      beta_ub_half;
  TASSIGN(beta_ub_half, BetaHalfUbAddr);
  TileUbDataND<half, HalfChunk, ChunkSize, HalfChunk, ChunkSize,
               pto::PadValue::Zero>
      a1_ub_half;
  TASSIGN(a1_ub_half, A1HalfUbAddr);
  TileUbDataND<float, 1, ChunkSize, 1, ChunkSize> beta_ub;
  TASSIGN(beta_ub, BetaUbAddr);
  TileUbDataND<float, 1, ChunkSize, 1, ChunkSize> beta_r_ub;
  TASSIGN(beta_r_ub, BetaRUbAddr);
  TileUbDataND<float, HalfChunk, ChunkSize, HalfChunk, ChunkSize> beta_2d_ub;
  TASSIGN(beta_2d_ub, Beta2dUbAddr);
  TileUbDataND<uint8_t, 1, 24576, 1, 24576> tmp_ub;
  TASSIGN(tmp_ub, TmpUbAddr);
  TileUbDataND<float, HalfChunk, ChunkSize, HalfChunk, ChunkSize> a1_ub;
  TASSIGN(a1_ub, A1UbAddr);
  TileUbDataND<float, HalfChunk, ChunkSize, HalfChunk, ChunkSize> a2_ub;
  TASSIGN(a2_ub, A2UbAddr);
  TileUbDataND<half, HalfChunk, ChunkSize, HalfChunk, ChunkSize> a2_ub_half;
  TASSIGN(a2_ub_half, A2HalfUbAddr);
  TileUbDataND<float, 1, ChunkSize, 1, ChunkSize, pto::PadValue::Zero> g_ub;
  TASSIGN(g_ub, GUbAddr);
  TileUbDataND<float, 1, ChunkSize, 1, ChunkSize> g_r_ub;
  TASSIGN(g_r_ub, GRUbAddr);
  TileUbDataND<float, HalfChunk, ChunkSize, HalfChunk, ChunkSize> g_2d_ub;
  TASSIGN(g_2d_ub, G2dUbAddr);

  // ── Cube L1 tile declarations ─────────────────────────────────────────
  TileMatL1<half, ChunkSize, HiddenSize, ChunkSize, HiddenSize> k_l1;
  TASSIGN(k_l1, 0);
  TileMatL1<half, ChunkSize, HiddenSize, ChunkSize, HiddenSize> v_l1;
  TASSIGN(v_l1, 32768);
  TileMatL1<half, ChunkSize, ChunkSize, ChunkSize, ChunkSize> a2_l1;
  TASSIGN(a2_l1, 65536);
  TileAcc<float, ChunkSize, HiddenSize, ChunkSize, HiddenSize> u_l0;
  TASSIGN(u_l0, 0);
  TileMatL1<half, ChunkSize, ChunkSize, ChunkSize, ChunkSize> a1_l1;
  TASSIGN(a1_l1, 98304);
  TileAcc<float, ChunkSize, HiddenSize, ChunkSize, HiddenSize> w_l0;
  TASSIGN(w_l0, 65536);

  int64_t total_work = 0;
  if (cu_seqlens == nullptr) {
    int64_t chunks_per_seq = (seq_len + ChunkSize - 1) / ChunkSize;
    total_work = num_seqs * chunks_per_seq * NumHeads;
  }

// =====================================================================
// VEC PHASE: Build A2 = A*beta_2d and A1 = A*(exp(g)*beta)_2d in workspace
// =====================================================================
#if defined(__DAV_VEC__)
  set_mask_norm();
  set_vector_mask(-1, -1);

  if (cu_seqlens == nullptr) {
    bool first_iter = true;
    int64_t gi = 0;
    for (int64_t seq_idx = 0; seq_idx < num_seqs; ++seq_idx) {
      int64_t bos = seq_idx * seq_len;
      int64_t slen = seq_len;
      int64_t nc = (slen + ChunkSize - 1) / ChunkSize;

      for (int64_t ci = 0; ci < nc; ++ci) {
        for (int32_t head_idx = 0; head_idx < NumHeads; ++head_idx) {
          if (gi % static_cast<int64_t>(block_num) ==
              static_cast<int64_t>(cid)) {
            int64_t chunk_start = ci * ChunkSize;
            int64_t remaining = slen - chunk_start;
            int32_t valid_rows = static_cast<int32_t>(
                remaining < ChunkSize ? remaining : ChunkSize);
            int64_t chunk_token_start = bos + chunk_start;
            int32_t local_rows =
                valid_rows - static_cast<int32_t>(vid) * HalfChunk;
            if (local_rows < 0) local_rows = 0;
            if (local_rows > HalfChunk) local_rows = HalfChunk;

            // Load Beta [1 × valid_rows] from [H, total_tokens]
            {
              GmShape2D beta_shape(1, valid_rows);
              GmStride2D beta_stride(1);
              GmTensor2D<half> beta_global(
                  Beta_handle + static_cast<int64_t>(head_idx) * total_tokens +
                      chunk_token_start,
                  beta_shape, beta_stride);
              DynVecTile<half, 1, ChunkSize, pto::PadValue::Zero> beta_load(
                  1, valid_rows);
              TASSIGN(beta_load, BetaHalfUbAddr);
              TLOAD(beta_load, beta_global);
            }

            // Load A sub-block [local_rows × C] from [total_tokens, H, C]
            if (local_rows > 0) {
              int64_t a_gm_offset =
                  ((chunk_token_start + static_cast<int64_t>(vid) * HalfChunk) *
                       NumHeads +
                   head_idx) *
                  static_cast<int64_t>(ChunkSize);
              GmShape2D a_shape(local_rows, ChunkSize);
              GmStride2D a_stride(NumHeads * ChunkSize);
              GmTensor2D<half> a_global(A_handle + a_gm_offset, a_shape,
                                        a_stride);
              DynVecTile<half, HalfChunk, ChunkSize, pto::PadValue::Zero>
                  a_load(local_rows, ChunkSize);
              TASSIGN(a_load, A1HalfUbAddr);
              TLOAD(a_load, a_global);
            } else {
              // Empty lower-half tail: zero-fill so Cube sees valid padding
              TEXPANDS(a1_ub, 0.0f);
              PipeBarrierVec();
              TCVT(a1_ub_half, a1_ub, pto::RoundMode::CAST_NONE);
            }

            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            if (valid_rows != ChunkSize ||
                (local_rows > 0 && local_rows != HalfChunk)) {
              if (valid_rows != ChunkSize) {
                DynVecTile<half, 1, ChunkSize, pto::PadValue::Zero> beta_load(
                    1, valid_rows);
                TASSIGN(beta_load, BetaHalfUbAddr);
                TFILLPAD_INPLACE(beta_ub_half, beta_load);
              }
              if (local_rows > 0 && local_rows != HalfChunk) {
                DynVecTile<half, HalfChunk, ChunkSize, pto::PadValue::Zero>
                    a_load(local_rows, ChunkSize);
                TASSIGN(a_load, A1HalfUbAddr);
                TFILLPAD_INPLACE(a1_ub_half, a_load);
              }
              PipeBarrierVec();
            }

            // A2 = A * beta_2d   (beta broadcast along columns)
            TCVT(beta_ub, beta_ub_half, pto::RoundMode::CAST_NONE);
            PipeBarrierVec();
            TMOV(beta_r_ub, beta_ub);
            PipeBarrierVec();
            TCOLEXPAND(beta_2d_ub, beta_r_ub);

            TCVT(a1_ub, a1_ub_half, pto::RoundMode::CAST_NONE);
            TMUL(a2_ub, a1_ub, beta_2d_ub);
            TCVT(a2_ub_half, a2_ub, pto::RoundMode::CAST_NONE);

            if (!first_iter) {
#if __CCE_AICORE__ == 220
              wait_flag_dev(3);
#else
              wait_intra_block(PIPE_MTE3, 3);
#endif
            }
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            {
              GmShape2D a2_shape(HalfChunk, ChunkSize);
              GmStride2D a2_stride(ChunkSize);
              GmTensor2D<half> workspace_a2_global(
                  workspace_a2_handle + static_cast<int64_t>(cid) * WsA2Size +
                      static_cast<int64_t>(vid) * HalfChunk * ChunkSize,
                  a2_shape, a2_stride);
              TSTORE(workspace_a2_global, a2_ub_half);
            }
            pipe_barrier(PIPE_ALL);
            // Signal Cube: A2 workspace ready (flag 2)
            // ffts_cross_core_sync(PIPE_MTE3, 1 | (2 << 4) | (2 << 8));
#if __CCE_AICORE__ == 220
            SetCrossFlag<PIPE_MTE3>(2);
#else
            set_intra_block(PIPE_MTE3, 2);
#endif

            // Load G [1 × valid_rows] from [H, total_tokens]
            {
              GmShape2D g_shape(1, valid_rows);
              GmStride2D g_stride(1);
              GmTensor2D<float> g_global(
                  G_handle + static_cast<int64_t>(head_idx) * total_tokens +
                      chunk_token_start,
                  g_shape, g_stride);
              DynVecTile<float, 1, ChunkSize, pto::PadValue::Zero> g_load(
                  1, valid_rows);
              TASSIGN(g_load, GUbAddr);
              TLOAD(g_load, g_global);
              set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
              wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
              if (valid_rows != ChunkSize) {
                TFILLPAD_INPLACE(g_ub, g_load);
                PipeBarrierVec();
              }
            }

            // A1 = A * (exp(g)*beta)_2d
            TEXP(g_ub, g_ub);
            PipeBarrierVec();
            TMUL(g_ub, g_ub, beta_ub);
            PipeBarrierVec();
            TMOV(g_r_ub, g_ub);
            PipeBarrierVec();
            TCOLEXPAND(g_2d_ub, g_r_ub);
            TMUL(a1_ub, a1_ub, g_2d_ub);
            TCVT(a1_ub_half, a1_ub, pto::RoundMode::CAST_NONE);

            if (!first_iter) {
#if __CCE_AICORE__ == 220
              wait_flag_dev(4);
#else
              wait_intra_block(PIPE_MTE3, 4);
#endif
            }
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            {
              GmShape2D a1_shape(HalfChunk, ChunkSize);
              GmStride2D a1_stride(ChunkSize);
              GmTensor2D<half> workspace_a1_global(
                  workspace_a1_handle + static_cast<int64_t>(cid) * WsA1Size +
                      static_cast<int64_t>(vid) * HalfChunk * ChunkSize,
                  a1_shape, a1_stride);
              TSTORE(workspace_a1_global, a1_ub_half);
            }
            pipe_barrier(PIPE_ALL);
            // Signal Cube: A1 workspace ready (flag 1)
            // ffts_cross_core_sync(PIPE_MTE3, 1 | (2 << 4) | (1 << 8));
#if __CCE_AICORE__ == 220
            SetCrossFlag<PIPE_MTE3>(1);
#else
            set_intra_block(PIPE_MTE3, 1);
#endif

            first_iter = false;
          }
          gi++;
        }
      }
    }
  } else {
    // ── Variable-length sequence path ────────────────────────────────────
    int64_t gi = 0;
    bool first_iter_v = true;
    for (int64_t si = 0; si < num_seqs; ++si) {
      int64_t bos = static_cast<int64_t>(cu_seqlens[si]);
      int64_t eos = static_cast<int64_t>(cu_seqlens[si + 1]);
      int64_t slen = eos - bos;
      int64_t nc = (slen + ChunkSize - 1) / ChunkSize;

      for (int64_t ci = 0; ci < nc; ++ci) {
        for (int32_t h = 0; h < NumHeads; ++h) {
          if (gi % static_cast<int64_t>(block_num) ==
              static_cast<int64_t>(cid)) {
            int64_t chunk_start = ci * ChunkSize;
            int64_t remaining = slen - chunk_start;
            int32_t valid_rows = static_cast<int32_t>(
                remaining < ChunkSize ? remaining : ChunkSize);
            int64_t chunk_token_start = bos + chunk_start;
            int32_t local_rows =
                valid_rows - static_cast<int32_t>(vid) * HalfChunk;
            if (local_rows < 0) local_rows = 0;
            if (local_rows > HalfChunk) local_rows = HalfChunk;
            int32_t head_idx = h;

            // Load Beta
            {
              GmShape2D beta_shape(1, valid_rows);
              GmStride2D beta_stride(1);
              GmTensor2D<half> beta_global(
                  Beta_handle + static_cast<int64_t>(head_idx) * total_tokens +
                      chunk_token_start,
                  beta_shape, beta_stride);
              DynVecTile<half, 1, ChunkSize, pto::PadValue::Zero> beta_load(
                  1, valid_rows);
              TASSIGN(beta_load, BetaHalfUbAddr);
              TLOAD(beta_load, beta_global);
            }

            // Load A sub-block
            if (local_rows > 0) {
              int64_t a_gm_offset =
                  ((chunk_token_start + static_cast<int64_t>(vid) * HalfChunk) *
                       NumHeads +
                   head_idx) *
                  static_cast<int64_t>(ChunkSize);
              GmShape2D a_shape(local_rows, ChunkSize);
              GmStride2D a_stride(NumHeads * ChunkSize);
              GmTensor2D<half> a_global(A_handle + a_gm_offset, a_shape,
                                        a_stride);
              DynVecTile<half, HalfChunk, ChunkSize, pto::PadValue::Zero>
                  a_load(local_rows, ChunkSize);
              TASSIGN(a_load, A1HalfUbAddr);
              TLOAD(a_load, a_global);
            } else {
              TEXPANDS(a1_ub, 0.0f);
              PipeBarrierVec();
              TCVT(a1_ub_half, a1_ub, pto::RoundMode::CAST_NONE);
            }

            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            if (valid_rows != ChunkSize ||
                (local_rows > 0 && local_rows != HalfChunk)) {
              if (valid_rows != ChunkSize) {
                DynVecTile<half, 1, ChunkSize, pto::PadValue::Zero> beta_load(
                    1, valid_rows);
                TASSIGN(beta_load, BetaHalfUbAddr);
                TFILLPAD_INPLACE(beta_ub_half, beta_load);
              }
              if (local_rows > 0 && local_rows != HalfChunk) {
                DynVecTile<half, HalfChunk, ChunkSize, pto::PadValue::Zero>
                    a_load(local_rows, ChunkSize);
                TASSIGN(a_load, A1HalfUbAddr);
                TFILLPAD_INPLACE(a1_ub_half, a_load);
              }
              PipeBarrierVec();
            }

            // A2 = A * beta_2d
            TCVT(beta_ub, beta_ub_half, pto::RoundMode::CAST_NONE);
            PipeBarrierVec();
            TMOV(beta_r_ub, beta_ub);
            PipeBarrierVec();
            TCOLEXPAND(beta_2d_ub, beta_r_ub);

            TCVT(a1_ub, a1_ub_half, pto::RoundMode::CAST_NONE);
            TMUL(a2_ub, a1_ub, beta_2d_ub);
            TCVT(a2_ub_half, a2_ub, pto::RoundMode::CAST_NONE);

            if (!first_iter_v) {
#if __CCE_AICORE__ == 220
              wait_flag_dev(3);
#else
              wait_intra_block(PIPE_MTE3, 3);
#endif
            }
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            {
              GmShape2D a2_shape(HalfChunk, ChunkSize);
              GmStride2D a2_stride(ChunkSize);
              GmTensor2D<half> workspace_a2_global(
                  workspace_a2_handle + static_cast<int64_t>(cid) * WsA2Size +
                      static_cast<int64_t>(vid) * HalfChunk * ChunkSize,
                  a2_shape, a2_stride);
              TSTORE(workspace_a2_global, a2_ub_half);
            }
            pipe_barrier(PIPE_ALL);
            // ffts_cross_core_sync(PIPE_MTE3, 1 | (2 << 4) | (2 << 8));
#if __CCE_AICORE__ == 220
            SetCrossFlag<PIPE_MTE3>(2);
#else
            set_intra_block(PIPE_MTE3, 2);
#endif

            // Load G
            {
              GmShape2D g_shape(1, valid_rows);
              GmStride2D g_stride(1);
              GmTensor2D<float> g_global(
                  G_handle + static_cast<int64_t>(head_idx) * total_tokens +
                      chunk_token_start,
                  g_shape, g_stride);
              DynVecTile<float, 1, ChunkSize, pto::PadValue::Zero> g_load(
                  1, valid_rows);
              TASSIGN(g_load, GUbAddr);
              TLOAD(g_load, g_global);
              set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
              wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
              if (valid_rows != ChunkSize) {
                TFILLPAD_INPLACE(g_ub, g_load);
                PipeBarrierVec();
              }
            }

            // A1 = A * (exp(g)*beta)_2d
            TEXP(g_ub, g_ub);
            PipeBarrierVec();
            TMUL(g_ub, g_ub, beta_ub);
            PipeBarrierVec();
            TMOV(g_r_ub, g_ub);
            PipeBarrierVec();
            TCOLEXPAND(g_2d_ub, g_r_ub);
            TMUL(a1_ub, a1_ub, g_2d_ub);
            TCVT(a1_ub_half, a1_ub, pto::RoundMode::CAST_NONE);

            if (!first_iter_v) {
#if __CCE_AICORE__ == 220
              wait_flag_dev(4);
#else
              wait_intra_block(PIPE_MTE3, 4);
#endif
            }
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            {
              GmShape2D a1_shape(HalfChunk, ChunkSize);
              GmStride2D a1_stride(ChunkSize);
              GmTensor2D<half> workspace_a1_global(
                  workspace_a1_handle + static_cast<int64_t>(cid) * WsA1Size +
                      static_cast<int64_t>(vid) * HalfChunk * ChunkSize,
                  a1_shape, a1_stride);
              TSTORE(workspace_a1_global, a1_ub_half);
            }
            pipe_barrier(PIPE_ALL);
            // ffts_cross_core_sync(PIPE_MTE3, 1 | (2 << 4) | (1 << 8));
#if __CCE_AICORE__ == 220
            SetCrossFlag<PIPE_MTE3>(1);
#else
            set_intra_block(PIPE_MTE3, 1);
#endif
            first_iter_v = false;
          }
          gi++;
        }
      }
    }
  }
#endif

// =====================================================================
// CUBE PHASE: U = A2 @ V and W = A1 @ K using Vec-prepared workspaces
// =====================================================================
#if defined(__DAV_CUBE__)
  if (cu_seqlens == nullptr) {
    int64_t gi = 0;
    for (int64_t seq_idx = 0; seq_idx < num_seqs; ++seq_idx) {
      int64_t bos = seq_idx * seq_len;
      int64_t slen = seq_len;
      int64_t nc = (slen + ChunkSize - 1) / ChunkSize;

      for (int64_t ci = 0; ci < nc; ++ci) {
        for (int32_t head_idx = 0; head_idx < NumHeads; ++head_idx) {
          if (gi % static_cast<int64_t>(block_num) ==
              static_cast<int64_t>(cid)) {
            int64_t chunk_start = ci * ChunkSize;
            int64_t remaining = slen - chunk_start;
            int32_t valid_rows = static_cast<int32_t>(
                remaining < ChunkSize ? remaining : ChunkSize);
            int64_t chunk_token_start = bos + chunk_start;

            int32_t head_g = head_idx / GROUP;
            int64_t k_off = (chunk_token_start * static_cast<int64_t>(Hg) +
                             static_cast<int64_t>(head_g)) *
                            static_cast<int64_t>(HiddenSize);
            int64_t v_off = (chunk_token_start * static_cast<int64_t>(H) +
                             static_cast<int64_t>(head_idx)) *
                            static_cast<int64_t>(HiddenSize);

            // Load K and V from BSND GM layout
            {
              GmShape2D k_shape(valid_rows, HiddenSize);
              GmStride2D k_stride(BSND_QK_STRIDE);
              GmTensor2D<half> k_global(K_handle + k_off, k_shape, k_stride);
              DynMatL1<half, ChunkSize, HiddenSize> k_l1_load(valid_rows,
                                                              HiddenSize);
              TASSIGN(k_l1_load, 0);
              TLOAD(k_l1_load, k_global);
              if (valid_rows != ChunkSize) {
                TFILLPAD(k_l1_load, k_l1_load);
              }
            }
            {
              GmShape2D v_shape(valid_rows, HiddenSize);
              GmStride2D v_stride(BSND_V_STRIDE);
              GmTensor2D<half> v_global(V_handle + v_off, v_shape, v_stride);
              DynMatL1<half, ChunkSize, HiddenSize> v_l1_load(valid_rows,
                                                              HiddenSize);
              TASSIGN(v_l1_load, 32768);
              TLOAD(v_l1_load, v_global);
              if (valid_rows != ChunkSize) {
                TFILLPAD(v_l1_load, v_l1_load);
              }
            }

            // Cube Waits Vec: A2 ready (flag 2), then GEMM U = A2 @ V
            // The wait must block MTE2: the consuming op is the GM->L1 TLOAD.
#if __CCE_AICORE__ == 220
            wait_flag_dev(2);
#else
            WaitBothVecOnA5<PIPE_MTE2>(2);
            pipe_barrier(PIPE_ALL);
#endif
            {
              GmShape2D a2_shape(ChunkSize, ChunkSize);
              GmStride2D a2_stride(ChunkSize);
              GmTensor2D<half> workspace_a2_global(
                  workspace_a2_handle + static_cast<int64_t>(cid) * WsA2Size,
                  a2_shape, a2_stride);
              TLOAD(a2_l1, workspace_a2_global);
            }

            set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
            gemm_v0<half, float, ChunkSize, HiddenSize, ChunkSize, ChunkSize,
                    HiddenSize, ChunkSize, KTail, false, false>(a2_l1, v_l1,
                                                                u_l0, true);

            {
              GmShape2D u_shape(valid_rows, HiddenSize);
              GmStride2D u_stride(BSND_V_STRIDE);
              GmTensor2D<half> u_global(U_handle + v_off, u_shape, u_stride);
              DynAccTile<float, ChunkSize, HiddenSize> u_store(valid_rows,
                                                               HiddenSize);
              TASSIGN(u_store, 0);
              TSTORE(u_global, u_store);
            }
            // Cube Signal Vec: A2 slot free (flag 3)
            // ffts_cross_core_sync(PIPE_FIX, 1 | (2 << 4) | (3 << 8));
#if __CCE_AICORE__ == 220
            SetCrossFlag<PIPE_FIX>(3);
#else
            SignalBothVecOnA5<PIPE_FIX>(3);
#endif

            // Cube Waits Vec: A1 ready (flag 1), then GEMM W = A1 @ K
            // The wait must block MTE2: the consuming op is the GM->L1 TLOAD.
#if __CCE_AICORE__ == 220
            wait_flag_dev(1);
#else
            WaitBothVecOnA5<PIPE_MTE2>(1);
            pipe_barrier(PIPE_ALL);
#endif
            {
              GmShape2D a1_shape(ChunkSize, ChunkSize);
              GmStride2D a1_stride(ChunkSize);
              GmTensor2D<half> workspace_a1_global(
                  workspace_a1_handle + static_cast<int64_t>(cid) * WsA1Size,
                  a1_shape, a1_stride);
              TLOAD(a1_l1, workspace_a1_global);
            }

            set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
            gemm_v0<half, float, ChunkSize, HiddenSize, ChunkSize, ChunkSize,
                    HiddenSize, ChunkSize, KTail, false, false>(a1_l1, k_l1,
                                                                w_l0, true);

            {
              GmShape2D w_shape(valid_rows, HiddenSize);
              GmStride2D w_stride(BSND_V_STRIDE);
              GmTensor2D<half> w_global(W_handle + v_off, w_shape, w_stride);
              DynAccTile<float, ChunkSize, HiddenSize> w_store(valid_rows,
                                                               HiddenSize);
              TASSIGN(w_store, 65536);
              TSTORE(w_global, w_store);
            }
            // Cube Signal Vec: A1 slot free (flag 4)
#if __CCE_AICORE__ == 220
            SetCrossFlag<PIPE_FIX>(4);
#else
            SignalBothVecOnA5<PIPE_FIX>(4);
#endif
          }
          gi++;
        }
      }
    }
  } else {
    // ── Variable-length sequence path ────────────────────────────────────
    int64_t gi = 0;
    for (int64_t si = 0; si < num_seqs; ++si) {
      int64_t bos = static_cast<int64_t>(cu_seqlens[si]);
      int64_t eos = static_cast<int64_t>(cu_seqlens[si + 1]);
      int64_t slen = eos - bos;
      int64_t nc = (slen + ChunkSize - 1) / ChunkSize;

      for (int64_t ci = 0; ci < nc; ++ci) {
        for (int32_t h = 0; h < NumHeads; ++h) {
          if (gi % static_cast<int64_t>(block_num) ==
              static_cast<int64_t>(cid)) {
            int64_t chunk_start = ci * ChunkSize;
            int64_t remaining = slen - chunk_start;
            int32_t valid_rows = static_cast<int32_t>(
                remaining < ChunkSize ? remaining : ChunkSize);
            int64_t chunk_token_start = bos + chunk_start;
            int32_t head_idx = h;

            int32_t head_g = head_idx / GROUP;
            int64_t k_off = (chunk_token_start * static_cast<int64_t>(Hg) +
                             static_cast<int64_t>(head_g)) *
                            static_cast<int64_t>(HiddenSize);
            int64_t v_off = (chunk_token_start * static_cast<int64_t>(H) +
                             static_cast<int64_t>(head_idx)) *
                            static_cast<int64_t>(HiddenSize);

            {
              GmShape2D k_shape(valid_rows, HiddenSize);
              GmStride2D k_stride(BSND_QK_STRIDE);
              GmTensor2D<half> k_global(K_handle + k_off, k_shape, k_stride);
              DynMatL1<half, ChunkSize, HiddenSize> k_l1_load(valid_rows,
                                                              HiddenSize);
              TASSIGN(k_l1_load, 0);
              TLOAD(k_l1_load, k_global);
              if (valid_rows != ChunkSize) {
                TFILLPAD(k_l1_load, k_l1_load);
              }
            }
            {
              GmShape2D v_shape(valid_rows, HiddenSize);
              GmStride2D v_stride(BSND_V_STRIDE);
              GmTensor2D<half> v_global(V_handle + v_off, v_shape, v_stride);
              DynMatL1<half, ChunkSize, HiddenSize> v_l1_load(valid_rows,
                                                              HiddenSize);
              TASSIGN(v_l1_load, 32768);
              TLOAD(v_l1_load, v_global);
              if (valid_rows != ChunkSize) {
                TFILLPAD(v_l1_load, v_l1_load);
              }
            }

            // Cube Waits Vec: A2 ready (flag 2), then GEMM U = A2 @ V
            // The wait must block MTE2: the consuming op is the GM->L1 TLOAD.
#if __CCE_AICORE__ == 220
            wait_flag_dev(2);
            pipe_barrier(PIPE_ALL);
#else
            WaitBothVecOnA5<PIPE_MTE2>(2);
            pipe_barrier(PIPE_ALL);
#endif
            {
              GmShape2D a2_shape(ChunkSize, ChunkSize);
              GmStride2D a2_stride(ChunkSize);
              GmTensor2D<half> workspace_a2_global(
                  workspace_a2_handle + static_cast<int64_t>(cid) * WsA2Size,
                  a2_shape, a2_stride);
              TLOAD(a2_l1, workspace_a2_global);
            }

            set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
            gemm_v0<half, float, ChunkSize, HiddenSize, ChunkSize, ChunkSize,
                    HiddenSize, ChunkSize, KTail, false, false>(a2_l1, v_l1,
                                                                u_l0, true);

            {
              GmShape2D u_shape(valid_rows, HiddenSize);
              GmStride2D u_stride(BSND_V_STRIDE);
              GmTensor2D<half> u_global(U_handle + v_off, u_shape, u_stride);
              DynAccTile<float, ChunkSize, HiddenSize> u_store(valid_rows,
                                                               HiddenSize);
              TASSIGN(u_store, 0);
              TSTORE(u_global, u_store);
            }
            // ffts_cross_core_sync(PIPE_FIX, 1 | (2 << 4) | (3 << 8));
#if __CCE_AICORE__ == 220
            SetCrossFlag<PIPE_FIX>(3);
#else
            SignalBothVecOnA5<PIPE_FIX>(3);
#endif

            // Cube Waits Vec: A1 ready (flag 1), then GEMM W = A1 @ K
            // The wait must block MTE2: the consuming op is the GM->L1 TLOAD.
#if __CCE_AICORE__ == 220
            wait_flag_dev(1);
            pipe_barrier(PIPE_ALL);
#else
            WaitBothVecOnA5<PIPE_MTE2>(1);
            pipe_barrier(PIPE_ALL);
#endif
            {
              GmShape2D a1_shape(ChunkSize, ChunkSize);
              GmStride2D a1_stride(ChunkSize);
              GmTensor2D<half> workspace_a1_global(
                  workspace_a1_handle + static_cast<int64_t>(cid) * WsA1Size,
                  a1_shape, a1_stride);
              TLOAD(a1_l1, workspace_a1_global);
            }

            set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
            gemm_v0<half, float, ChunkSize, HiddenSize, ChunkSize, ChunkSize,
                    HiddenSize, ChunkSize, KTail, false, false>(a1_l1, k_l1,
                                                                w_l0, true);

            {
              GmShape2D w_shape(valid_rows, HiddenSize);
              GmStride2D w_stride(BSND_V_STRIDE);
              GmTensor2D<half> w_global(W_handle + v_off, w_shape, w_stride);
              DynAccTile<float, ChunkSize, HiddenSize> w_store(valid_rows,
                                                               HiddenSize);
              TASSIGN(w_store, 65536);
              TSTORE(w_global, w_store);
            }
            // Signal both Vecs: A1 slot free (flag 4)
            // ffts_cross_core_sync(PIPE_FIX, 1 | (2 << 4) | (4 << 8));
#if __CCE_AICORE__ == 220
            SetCrossFlag<PIPE_FIX>(4);
#else
            SignalBothVecOnA5<PIPE_FIX>(4);
#endif
          }
          gi++;
        }
      }
    }
  }
#endif
}

// ── Device kernel entry point ─────────────────────────────────────────
extern "C" __global__ AICORE void gdn_wy_fast(
    __gm__ uint8_t* K_handle, __gm__ uint8_t* V_handle,
    __gm__ uint8_t* Beta_handle, __gm__ uint8_t* G_handle,
    __gm__ uint8_t* A_handle, __gm__ uint8_t* workspace_a1_handle,
    __gm__ uint8_t* workspace_a2_handle, __gm__ uint8_t* W_handle,
    __gm__ uint8_t* U_handle, __gm__ uint8_t* cu_seqlens, int64_t batch_size,
    int64_t seq_len, int64_t total_tokens) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  wy_fast_kernel<GDN_H, GDN_HG, GDN_D, GDN_C>(
      reinterpret_cast<__gm__ half*>(K_handle),
      reinterpret_cast<__gm__ half*>(V_handle),
      reinterpret_cast<__gm__ half*>(Beta_handle),
      reinterpret_cast<__gm__ float*>(G_handle),
      reinterpret_cast<__gm__ half*>(A_handle),
      reinterpret_cast<__gm__ half*>(workspace_a1_handle),
      reinterpret_cast<__gm__ half*>(workspace_a2_handle),
      reinterpret_cast<__gm__ half*>(W_handle),
      reinterpret_cast<__gm__ half*>(U_handle),
      reinterpret_cast<__gm__ int32_t*>(cu_seqlens), batch_size, seq_len,
      total_tokens);
}

// Host-callable launch shims: the `<<<>>>` syntax is only
// understood by the kernel compiler, so the launch lives here
// rather than in the host wrappers under csrc/host/.
extern "C" void pto_launch_gdn_wy_fast(
    uint32_t blockDim, void* stream, void* K_handle, void* V_handle,
    void* Beta_handle, void* G_handle, void* A_handle,
    void* workspace_a1_handle, void* workspace_a2_handle, void* W_handle,
    void* U_handle, void* cu_seqlens, int64_t batch_size, int64_t seq_len,
    int64_t total_tokens) {
  gdn_wy_fast<<<blockDim, nullptr, stream>>>(
      (__gm__ uint8_t*)K_handle, (__gm__ uint8_t*)V_handle,
      (__gm__ uint8_t*)Beta_handle, (__gm__ uint8_t*)G_handle,
      (__gm__ uint8_t*)A_handle, (__gm__ uint8_t*)workspace_a1_handle,
      (__gm__ uint8_t*)workspace_a2_handle, (__gm__ uint8_t*)W_handle,
      (__gm__ uint8_t*)U_handle, (__gm__ uint8_t*)cu_seqlens, batch_size,
      seq_len, total_tokens);
}
