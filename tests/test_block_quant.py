import pytest
import torch

from pto_kernels import (
    pto_block_dequant,
    pto_block_gemv,
    pto_block_gemv_routed,
    pto_macaq_hadamard,
)


def _is_a5() -> bool:
    return torch.npu.is_available() and torch.npu.get_device_name(0).startswith(
        "Ascend950"
    )


def _ref_macaq_hadamard(
    x: torch.Tensor, diag: torch.Tensor | None, block_size: int
) -> torch.Tensor:
    y = x.float()
    if diag is not None:
        y = y * diag.float()
    shape = y.shape
    h = y.reshape(-1, block_size)
    stride = 1
    while stride < block_size:
        h = h.view(-1, block_size // (2 * stride), 2, stride)
        a, b = h[:, :, 0, :], h[:, :, 1, :]
        h = torch.stack((a + b, a - b), dim=2).reshape(-1, block_size)
        stride *= 2
    return (h * (block_size**-0.5)).reshape(shape).to(x.dtype)


_BYTES_PER_256 = {
    "q8_0": 8 * 34,
    "iq4_nl": 8 * 18,
    "q6_K": 210,
    "iq3_xxs": 98,
    "iq2_xxs": 66,
}


def _make_valid_blocks(fmt: str, n: int, k: int) -> torch.Tensor:
    b256 = _BYTES_PER_256[fmt]
    w = torch.randint(0, 256, (n, (k // 256) * b256), dtype=torch.uint8)
    # Set finite FP16 scales (0x3400 = 0.25) to avoid random NaN/Inf FP16 headers.
    view = w.view(-1, b256)
    scale_bytes = torch.tensor([0x00, 0x34], dtype=torch.uint8)
    if fmt == "q8_0":
        view.view(-1, 34)[:, 0:2] = scale_bytes
    elif fmt == "iq4_nl":
        view.view(-1, 18)[:, 0:2] = scale_bytes
    elif fmt == "q6_K":
        view[:, 208:210] = scale_bytes
    else:
        view[:, 0:2] = scale_bytes
    return w


@pytest.mark.skipif(not _is_a5(), reason="Requires Ascend 950 (A5 / REGISTER_BASE)")
@pytest.mark.parametrize("block_size", [32, 64, 128, 256])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_pto_macaq_hadamard_matches_reference(npu_device, block_size, dtype):
    torch.manual_seed(0)
    x = torch.randn(4, 1024, dtype=dtype, device=npu_device)
    diag = (torch.randint(0, 2, (1024,), dtype=torch.float32) * 2 - 1).to(npu_device)

    actual = pto_macaq_hadamard(x, diag, block_size)
    expected = _ref_macaq_hadamard(x.cpu(), diag.cpu(), block_size)
    atol = 1e-4 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(
        actual.cpu().float(), expected.float(), atol=atol, rtol=1e-3
    )


@pytest.mark.skipif(not _is_a5(), reason="Requires Ascend 950 (A5 / REGISTER_BASE)")
@pytest.mark.parametrize("fmt", ["q8_0", "iq4_nl", "q6_K", "iq3_xxs", "iq2_xxs"])
def test_pto_block_gemv_and_routed_match_reference(npu_device, fmt):
    torch.manual_seed(1)
    n, k = 128, 1024
    w = _make_valid_blocks(fmt, n, k).to(npu_device)
    a = torch.randn(1, k, dtype=torch.float32, device=npu_device)

    deq = pto_block_dequant(w, fmt, out_bf16=False)
    ref_gemv = a.cpu() @ deq.cpu().T
    out_gemv = pto_block_gemv(a, w, fmt)
    torch.testing.assert_close(out_gemv.cpu(), ref_gemv, atol=1e-3, rtol=1e-3)

    e_total = 4
    w_all = torch.stack(
        [_make_valid_blocks(fmt, n, k) for _ in range(e_total)], dim=0
    ).to(npu_device)
    expert_ids = torch.tensor([2, 0, 3], dtype=torch.int32, device=npu_device)
    out_routed = pto_block_gemv_routed(a.squeeze(0), w_all, expert_ids, fmt)
    for idx, eid in enumerate([2, 0, 3]):
        ref_e = pto_block_gemv(a, w_all[eid], fmt)
        torch.testing.assert_close(
            out_routed[idx].cpu(), ref_e.squeeze(0).cpu(), atol=1e-4, rtol=1e-4
        )


@pytest.mark.skipif(not _is_a5(), reason="Requires Ascend 950 (A5 / REGISTER_BASE)")
def test_pto_macaq_hadamard_rejects_invalid_block_size(npu_device):
    x = torch.randn(2, 128, dtype=torch.float32, device=npu_device)
    with pytest.raises(RuntimeError, match="block_size"):
        pto_macaq_hadamard(x, None, 16)
