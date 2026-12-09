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

#include <cstdint>
#include <optional>
#include <string>

#include "utils.h"

extern "C" {
void pto_launch_macaq_hadamard_bf16(uint32_t blockDim, void* stream, void* x,
                                    void* diag, void* out, uint32_t m,
                                    uint32_t k, uint32_t block_size);
void pto_launch_macaq_hadamard_f32(uint32_t blockDim, void* stream, void* x,
                                   void* diag, void* out, uint32_t m,
                                   uint32_t k, uint32_t block_size);

#define PTO_DECL_BLOCK_LAUNCHERS(SUFFIX)                                   \
  void pto_launch_block_gemv_##SUFFIX(                                     \
      uint32_t blockDim, void* stream, void* a, void* w, void* lut,        \
      void* ksigns, void* diag, void* out, uint32_t n, uint32_t k,         \
      uint32_t hadamard_block);                                            \
  void pto_launch_block_gemv_routed_##SUFFIX(                              \
      uint32_t blockDim, void* stream, void* a, void* w, void* expert_ids, \
      void* lut, void* ksigns, void* diag, void* out, uint32_t top_k,      \
      uint32_t n, uint32_t k, uint32_t hadamard_block, uint32_t a_stride,  \
      uint32_t diag_stride);                                               \
  void pto_launch_block_dequant_f32_##SUFFIX(                              \
      uint32_t blockDim, void* stream, void* w, void* lut, void* ksigns,   \
      void* out, uint32_t n, uint32_t k);                                  \
  void pto_launch_block_dequant_bf16_##SUFFIX(                             \
      uint32_t blockDim, void* stream, void* w, void* lut, void* ksigns,   \
      void* out, uint32_t n, uint32_t k);

PTO_DECL_BLOCK_LAUNCHERS(q8_0)
PTO_DECL_BLOCK_LAUNCHERS(iq4_nl)
PTO_DECL_BLOCK_LAUNCHERS(q6_K)
PTO_DECL_BLOCK_LAUNCHERS(iq3_xxs)
PTO_DECL_BLOCK_LAUNCHERS(iq2_xxs)

#undef PTO_DECL_BLOCK_LAUNCHERS
}  // extern "C"

namespace pto_isa_ops {

namespace detail {

inline uint32_t block_bytes_per_256(const std::string& fmt) {
  if (fmt == "q8_0") return 8 * 34;
  if (fmt == "iq4_nl") return 8 * 18;
  if (fmt == "q6_K") return 210;
  if (fmt == "iq3_xxs") return 98;
  if (fmt == "iq2_xxs") return 66;
  TORCH_CHECK(false, "block_quant: unsupported format '", fmt,
              "' (supported: q8_0, iq4_nl, q6_K, iq3_xxs, iq2_xxs)");
}

inline void check_hadamard_block(int64_t block_size, bool allow_zero) {
  const bool valid = (allow_zero && block_size == 0) || block_size == 32 ||
                     block_size == 64 || block_size == 128 || block_size == 256;
  TORCH_CHECK(valid, "block_quant: hadamard block_size must be in ",
              allow_zero ? "{0, 32, 64, 128, 256}" : "{32, 64, 128, 256}",
              ", got ", block_size);
}

}  // namespace detail

/**
 * @brief MACaQ online activation transform: optional diagonal multiply +
 *        block-wise normalized Walsh-Hadamard transform (Stockham FWHT on
 *        PIPE_V).
 *
 * @param [in] x Contiguous 2D NPU tensor [M, K] (bfloat16 or float32),
 *               K <= 16384 and K % block_size == 0.
 * @param [in] diag Optional contiguous 1D float32 NPU tensor [K].
 * @param [in] block_size Hadamard block size in {32, 64, 128, 256}.
 * @return at::Tensor Transformed tensor with same shape and dtype as x.
 */
inline at::Tensor run_macaq_hadamard(const at::Tensor& x,
                                     const std::optional<at::Tensor>& diag,
                                     int64_t block_size = 32) {
  TORCH_CHECK(x.device().type() == DEVICE_TYPE,
              "macaq_hadamard: x must be on NPU");
  TORCH_CHECK(x.dim() == 2 && x.is_contiguous(),
              "macaq_hadamard: x must be contiguous 2D [M, K]");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kFloat,
              "macaq_hadamard: x must be bfloat16 or float32");
  detail::check_hadamard_block(block_size, /*allow_zero=*/false);

  const int64_t m = x.size(0);
  const int64_t k = x.size(1);
  TORCH_CHECK(m > 0 && k > 0 && k <= 16384 && (k % block_size) == 0,
              "macaq_hadamard: invalid shape [", m, ", ", k,
              "] for block_size=", block_size);

  void* diag_ptr = nullptr;
  if (diag.has_value() && diag->defined()) {
    TORCH_CHECK(diag->device().type() == DEVICE_TYPE &&
                    diag->scalar_type() == at::kFloat &&
                    diag->is_contiguous() && diag->numel() == k,
                "macaq_hadamard: diag must be contiguous float32 [K] on NPU");
    diag_ptr = diag->data_ptr();
  }

  at::Tensor out = at::empty_like(x);
  const uint32_t block_dim = 56;
  const uint32_t um = static_cast<uint32_t>(m);
  const uint32_t uk = static_cast<uint32_t>(k);
  const uint32_t ubs = static_cast<uint32_t>(block_size);
  if (x.scalar_type() == at::kBFloat16) {
    EXEC_KERNEL_CMD(macaq_hadamard_bf16, block_dim, x, diag_ptr, out, um, uk,
                    ubs);
  } else {
    EXEC_KERNEL_CMD(macaq_hadamard_f32, block_dim, x, diag_ptr, out, um, uk,
                    ubs);
  }
  return out;
}

/**
 * @brief GGML block-quantized GEMV (M=1) on Ascend 950 PIPE_V with optional
 *        fused MACaQ diagonal + Hadamard activation transform.
 */
inline at::Tensor run_block_gemv(const at::Tensor& a, const at::Tensor& w,
                                 const std::string& fmt, const at::Tensor& lut,
                                 const at::Tensor& ksigns,
                                 const std::optional<at::Tensor>& diag,
                                 int64_t hadamard_block = 0) {
  TORCH_CHECK(
      a.device().type() == DEVICE_TYPE && w.device().type() == DEVICE_TYPE,
      "block_gemv: a and w must be on NPU");
  TORCH_CHECK(a.dim() == 2 && a.size(0) == 1 && a.scalar_type() == at::kFloat &&
                  a.is_contiguous(),
              "block_gemv: a must be contiguous float32 [1, K]");
  TORCH_CHECK(w.dim() == 2 && w.scalar_type() == at::kByte && w.is_contiguous(),
              "block_gemv: w must be contiguous uint8 [N, row_bytes]");
  detail::check_hadamard_block(hadamard_block, /*allow_zero=*/true);

  const uint32_t b256 = detail::block_bytes_per_256(fmt);
  const int64_t k = a.size(1);
  const int64_t n = w.size(0);
  TORCH_CHECK(k > 0 && k <= 16384 && (k % 256) == 0,
              "block_gemv: K must be a multiple of 256 (<= 16384), got ", k);
  TORCH_CHECK(w.size(1) == (k / 256) * static_cast<int64_t>(b256),
              "block_gemv: w.size(1) mismatch for ", fmt);

  void* diag_ptr = nullptr;
  if (diag.has_value() && diag->defined()) {
    TORCH_CHECK(diag->device().type() == DEVICE_TYPE &&
                    diag->scalar_type() == at::kFloat &&
                    diag->is_contiguous() && diag->numel() == k,
                "block_gemv: diag must be contiguous float32 [K] on NPU");
    diag_ptr = diag->data_ptr();
  }

  at::Tensor out = at::empty({1, n}, a.options());
  const uint32_t block_dim = 56;
  const uint32_t un = static_cast<uint32_t>(n);
  const uint32_t uk = static_cast<uint32_t>(k);
  const uint32_t uhb = static_cast<uint32_t>(hadamard_block);

  if (fmt == "q8_0") {
    EXEC_KERNEL_CMD(block_gemv_q8_0, block_dim, a, w, lut, ksigns, diag_ptr,
                    out, un, uk, uhb);
  } else if (fmt == "iq4_nl") {
    EXEC_KERNEL_CMD(block_gemv_iq4_nl, block_dim, a, w, lut, ksigns, diag_ptr,
                    out, un, uk, uhb);
  } else if (fmt == "q6_K") {
    EXEC_KERNEL_CMD(block_gemv_q6_K, block_dim, a, w, lut, ksigns, diag_ptr,
                    out, un, uk, uhb);
  } else if (fmt == "iq3_xxs") {
    EXEC_KERNEL_CMD(block_gemv_iq3_xxs, block_dim, a, w, lut, ksigns, diag_ptr,
                    out, un, uk, uhb);
  } else if (fmt == "iq2_xxs") {
    EXEC_KERNEL_CMD(block_gemv_iq2_xxs, block_dim, a, w, lut, ksigns, diag_ptr,
                    out, un, uk, uhb);
  }
  return out;
}

/**
 * @brief Fused 56-core routed MoE projection over `top_k` block-quantized
 *        experts in one kernel launch.
 */
inline at::Tensor run_block_gemv_routed(
    const at::Tensor& a, const at::Tensor& w, const at::Tensor& expert_ids,
    const std::string& fmt, const at::Tensor& lut, const at::Tensor& ksigns,
    const std::optional<at::Tensor>& diag, int64_t hadamard_block = 0) {
  TORCH_CHECK(a.device().type() == DEVICE_TYPE &&
                  w.device().type() == DEVICE_TYPE &&
                  expert_ids.device().type() == DEVICE_TYPE,
              "block_gemv_routed: tensors must be on NPU");
  TORCH_CHECK(
      w.dim() == 3 && w.scalar_type() == at::kByte && w.is_contiguous(),
      "block_gemv_routed: w must be contiguous uint8 [E, N, row_bytes]");
  TORCH_CHECK(expert_ids.dim() == 1 && expert_ids.scalar_type() == at::kInt &&
                  expert_ids.is_contiguous(),
              "block_gemv_routed: expert_ids must be contiguous int32 [top_k]");
  TORCH_CHECK(
      a.scalar_type() == at::kFloat && a.is_contiguous() &&
          (a.dim() == 1 || a.dim() == 2),
      "block_gemv_routed: a must be contiguous float32 [K] or [top_k, K]");
  detail::check_hadamard_block(hadamard_block, /*allow_zero=*/true);

  const uint32_t b256 = detail::block_bytes_per_256(fmt);
  const int64_t top_k = expert_ids.size(0);
  const int64_t n = w.size(1);
  const int64_t k = a.size(-1);
  TORCH_CHECK(k > 0 && k <= 16384 && (k % 256) == 0,
              "block_gemv_routed: K must be a multiple of 256 (<= 16384)");
  TORCH_CHECK(w.size(2) == (k / 256) * static_cast<int64_t>(b256),
              "block_gemv_routed: w.size(2) mismatch for ", fmt);

  const uint32_t a_stride =
      (a.dim() == 2 && a.size(0) == top_k) ? static_cast<uint32_t>(k) : 0u;
  void* diag_ptr = nullptr;
  uint32_t diag_stride = 0;
  if (diag.has_value() && diag->defined()) {
    TORCH_CHECK(diag->device().type() == DEVICE_TYPE &&
                    diag->scalar_type() == at::kFloat && diag->is_contiguous(),
                "block_gemv_routed: diag must be contiguous float32 on NPU");
    diag_ptr = diag->data_ptr();
    if (diag->dim() == 2) {
      diag_stride = static_cast<uint32_t>(k);
    }
  }

  at::Tensor out = at::empty({top_k, n}, a.options());
  const uint32_t block_dim = 56;
  const uint32_t utk = static_cast<uint32_t>(top_k);
  const uint32_t un = static_cast<uint32_t>(n);
  const uint32_t uk = static_cast<uint32_t>(k);
  const uint32_t uhb = static_cast<uint32_t>(hadamard_block);

  if (fmt == "q8_0") {
    EXEC_KERNEL_CMD(block_gemv_routed_q8_0, block_dim, a, w, expert_ids, lut,
                    ksigns, diag_ptr, out, utk, un, uk, uhb, a_stride,
                    diag_stride);
  } else if (fmt == "iq4_nl") {
    EXEC_KERNEL_CMD(block_gemv_routed_iq4_nl, block_dim, a, w, expert_ids, lut,
                    ksigns, diag_ptr, out, utk, un, uk, uhb, a_stride,
                    diag_stride);
  } else if (fmt == "q6_K") {
    EXEC_KERNEL_CMD(block_gemv_routed_q6_K, block_dim, a, w, expert_ids, lut,
                    ksigns, diag_ptr, out, utk, un, uk, uhb, a_stride,
                    diag_stride);
  } else if (fmt == "iq3_xxs") {
    EXEC_KERNEL_CMD(block_gemv_routed_iq3_xxs, block_dim, a, w, expert_ids, lut,
                    ksigns, diag_ptr, out, utk, un, uk, uhb, a_stride,
                    diag_stride);
  } else if (fmt == "iq2_xxs") {
    EXEC_KERNEL_CMD(block_gemv_routed_iq2_xxs, block_dim, a, w, expert_ids, lut,
                    ksigns, diag_ptr, out, utk, un, uk, uhb, a_stride,
                    diag_stride);
  }
  return out;
}

/**
 * @brief Dequantize GGML block-quantized weight matrix [N, row_bytes] to
 *        float32 or bfloat16 [N, K].
 */
inline at::Tensor run_block_dequant(const at::Tensor& w, const std::string& fmt,
                                    const at::Tensor& lut,
                                    const at::Tensor& ksigns,
                                    bool out_bf16 = false) {
  TORCH_CHECK(w.device().type() == DEVICE_TYPE,
              "block_dequant: w must be on NPU");
  TORCH_CHECK(w.dim() == 2 && w.scalar_type() == at::kByte && w.is_contiguous(),
              "block_dequant: w must be contiguous uint8 [N, row_bytes]");
  const uint32_t b256 = detail::block_bytes_per_256(fmt);
  TORCH_CHECK((w.size(1) % static_cast<int64_t>(b256)) == 0,
              "block_dequant: w.size(1) must be divisible by ", b256);

  const int64_t n = w.size(0);
  const int64_t k = (w.size(1) / static_cast<int64_t>(b256)) * 256;
  at::Tensor out = at::empty(
      {n, k}, w.options().dtype(out_bf16 ? at::kBFloat16 : at::kFloat));
  const uint32_t block_dim = 56;
  const uint32_t un = static_cast<uint32_t>(n);
  const uint32_t uk = static_cast<uint32_t>(k);

  if (out_bf16) {
    if (fmt == "q8_0") {
      EXEC_KERNEL_CMD(block_dequant_bf16_q8_0, block_dim, w, lut, ksigns, out,
                      un, uk);
    } else if (fmt == "iq4_nl") {
      EXEC_KERNEL_CMD(block_dequant_bf16_iq4_nl, block_dim, w, lut, ksigns, out,
                      un, uk);
    } else if (fmt == "q6_K") {
      EXEC_KERNEL_CMD(block_dequant_bf16_q6_K, block_dim, w, lut, ksigns, out,
                      un, uk);
    } else if (fmt == "iq3_xxs") {
      EXEC_KERNEL_CMD(block_dequant_bf16_iq3_xxs, block_dim, w, lut, ksigns,
                      out, un, uk);
    } else if (fmt == "iq2_xxs") {
      EXEC_KERNEL_CMD(block_dequant_bf16_iq2_xxs, block_dim, w, lut, ksigns,
                      out, un, uk);
    }
  } else {
    if (fmt == "q8_0") {
      EXEC_KERNEL_CMD(block_dequant_f32_q8_0, block_dim, w, lut, ksigns, out,
                      un, uk);
    } else if (fmt == "iq4_nl") {
      EXEC_KERNEL_CMD(block_dequant_f32_iq4_nl, block_dim, w, lut, ksigns, out,
                      un, uk);
    } else if (fmt == "q6_K") {
      EXEC_KERNEL_CMD(block_dequant_f32_q6_K, block_dim, w, lut, ksigns, out,
                      un, uk);
    } else if (fmt == "iq3_xxs") {
      EXEC_KERNEL_CMD(block_dequant_f32_iq3_xxs, block_dim, w, lut, ksigns, out,
                      un, uk);
    } else if (fmt == "iq2_xxs") {
      EXEC_KERNEL_CMD(block_dequant_f32_iq2_xxs, block_dim, w, lut, ksigns, out,
                      un, uk);
    }
  }
  return out;
}

}  // namespace pto_isa_ops
