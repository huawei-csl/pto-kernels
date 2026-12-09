import pytest
import torch

from pto_kernels import pto_engram_dequant


def _is_a5() -> bool:
    return torch.npu.is_available() and torch.npu.get_device_name(0).startswith(
        "Ascend950"
    )


def _ref_engram_dequant(
    rows_fp8: torch.Tensor, scales_u8: torch.Tensor
) -> torch.Tensor:
    vals = rows_fp8.cpu().to(torch.float32).view(-1, 32)
    exp = scales_u8.cpu().to(torch.int32).reshape(-1, 1)
    bits = torch.where(exp == 0, torch.tensor(0x00400000, dtype=torch.int32), exp << 23)
    bits = torch.where(exp == 255, torch.tensor(0x7FC00000, dtype=torch.int32), bits)
    scales = bits.view(torch.float32)
    return (vals * scales).view_as(rows_fp8).to(torch.bfloat16)


@pytest.mark.skipif(not _is_a5(), reason="Requires Ascend 950 (A5 / REGISTER_BASE)")
@pytest.mark.parametrize("num_rows,cols", [(1, 256), (16, 256), (64, 512), (7, 2048)])
def test_pto_engram_dequant_matches_reference(npu_device, num_rows, cols):
    torch.manual_seed(42)
    x_f32 = torch.randn(num_rows, cols, dtype=torch.float32)
    rows_fp8 = x_f32.to(torch.float8_e4m3fn).to(npu_device)
    scales_u8 = torch.randint(
        120, 134, (num_rows, cols // 32), dtype=torch.uint8, device=npu_device
    )

    actual = pto_engram_dequant(rows_fp8, scales_u8)
    expected = _ref_engram_dequant(rows_fp8, scales_u8)

    assert actual.shape == (num_rows, cols)
    assert actual.dtype == torch.bfloat16
    assert torch.equal(actual.cpu(), expected)


@pytest.mark.skipif(not _is_a5(), reason="Requires Ascend 950 (A5 / REGISTER_BASE)")
def test_pto_engram_dequant_rejects_unaligned_cols(npu_device):
    rows_fp8 = torch.zeros((2, 48), dtype=torch.float8_e4m3fn, device=npu_device)
    scales_u8 = torch.zeros((2, 2), dtype=torch.uint8, device=npu_device)
    with pytest.raises(RuntimeError, match="multiple of 32"):
        pto_engram_dequant(rows_fp8, scales_u8)
