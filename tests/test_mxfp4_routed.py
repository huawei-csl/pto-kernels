import pytest
import torch
import torch_npu  # noqa

from pto_kernels import pto_mxfp4_routed_moe


def _is_a5() -> bool:
    return torch.npu.is_available() and torch.npu.get_device_name(0).startswith(
        "Ascend950"
    )


_E2M1_TABLE = torch.tensor(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ],
    dtype=torch.float32,
)


def _dequant_mxfp4(w_u8: torch.Tensor, s_u8: torch.Tensor) -> torch.Tensor:
    lo = _E2M1_TABLE[(w_u8 & 0x0F).long()]
    hi = _E2M1_TABLE[(w_u8 >> 4).long()]
    vals = torch.stack((lo, hi), dim=-1).reshape(w_u8.size(0), -1, 32)
    scales = (2.0 ** (s_u8.to(torch.int32) - 127)).unsqueeze(-1)
    return (vals * scales).reshape(w_u8.size(0), -1)


def _quant_mxfp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    blk = x.float().view(-1, 32)
    amax = blk.abs().amax(dim=-1).clamp(min=1e-4)
    exp = torch.ceil(torch.log2(amax / 448.0)).to(torch.int32)
    s_u8 = (exp + 127).clamp(1, 254).to(torch.uint8)
    scale = (2.0 ** (s_u8.to(torch.int32) - 127)).unsqueeze(-1)
    q = (blk / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.view_as(x), s_u8.view(x.size(0), -1)


def _make_slot() -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    slot = torch.zeros(18800640, dtype=torch.uint8)
    w1 = torch.randint(0, 256, (2304, 2560), dtype=torch.uint8)
    s1 = torch.full((2304, 160), 124, dtype=torch.uint8)
    w2 = torch.randint(0, 256, (5120, 1152), dtype=torch.uint8)
    s2 = torch.full((5120, 72), 124, dtype=torch.uint8)
    w3 = torch.randint(0, 256, (2304, 2560), dtype=torch.uint8)
    s3 = torch.full((2304, 160), 124, dtype=torch.uint8)
    slot[0:5898240].copy_(w1.view(-1))
    slot[5898240:6266880].copy_(s1.view(-1))
    slot[6266880:12165120].copy_(w2.view(-1))
    slot[12165120:12533760].copy_(s2.view(-1))
    slot[12533760:18432000].copy_(w3.view(-1))
    slot[18432000:18800640].copy_(s3.view(-1))
    return slot, (w1, s1, w2, s2, w3, s3)


@pytest.mark.skipif(not _is_a5(), reason="Requires Ascend 950 (A5 / REGISTER_BASE)")
@pytest.mark.parametrize("count", [1, 2, 6])
def test_pto_mxfp4_routed_moe_matches_reference(npu_device, count):
    torch.manual_seed(7)
    x = torch.randn(1, 5120, dtype=torch.bfloat16)
    a_fp8, a_s = _quant_mxfp8(x)
    a_deq = (
        a_fp8.float().view(1, -1, 32)
        * (2.0 ** (a_s.to(torch.int32) - 127)).unsqueeze(-1)
    ).view(1, 5120)

    slots_npu, raw_experts = [], []
    for _ in range(count):
        slot, raw = _make_slot()
        slots_npu.append(slot.to(npu_device))
        raw_experts.append(raw)

    rw = torch.linspace(0.1, 0.6, 6, dtype=torch.float32).view(1, 6)
    cols = list(range(count))

    actual = pto_mxfp4_routed_moe(
        a_fp8.to(npu_device), a_s.to(npu_device), slots_npu, rw.to(npu_device), cols
    ).cpu()
    assert actual.shape == (count, 5120)
    assert actual.dtype == torch.bfloat16

    for i, (w1, s1, w2, s2, w3, s3) in enumerate(raw_experts):
        g = (
            (a_deq @ _dequant_mxfp4(w1, s1).T)
            .to(torch.bfloat16)
            .float()
            .clamp(max=10.0)
        )
        u = (
            (a_deq @ _dequant_mxfp4(w3, s3).T)
            .to(torch.bfloat16)
            .float()
            .clamp(-10.0, 10.0)
        )
        h = (torch.nn.functional.silu(g) * u * rw[0, cols[i]]).to(torch.bfloat16)
        h_fp8, h_s = _quant_mxfp8(h)
        h_deq = (
            h_fp8.float().view(1, -1, 32)
            * (2.0 ** (h_s.to(torch.int32) - 127)).unsqueeze(-1)
        ).view(1, 2304)
        ref = (h_deq @ _dequant_mxfp4(w2, s2).T).to(torch.bfloat16).squeeze(0)
        cos = torch.nn.functional.cosine_similarity(
            actual[i].float(), ref.float(), dim=0
        ).item()
        assert cos > 0.999, f"expert {i} cosine similarity too low: {cos}"
