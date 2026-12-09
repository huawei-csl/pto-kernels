# --------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# All rights reserved.
# See LICENSE in the root of the software repository:
# https://github.com/huawei-csl/pto-kernels/
# for the full License text.
# --------------------------------------------------------------------------------

import pytest
import torch
from pto_kernels import pto_histogram_cube


def reference_histogram(ids: torch.Tensor, bins: int) -> torch.Tensor:
    host = ids.cpu().to(torch.int64)
    valid = host[(host >= 0) & (host < bins)]
    return torch.bincount(valid, minlength=bins).to(torch.int32)


@pytest.mark.parametrize("tile", [16, 32, 64, 128])
@pytest.mark.parametrize(
    "length",
    [0, 1, 15, 16, 17, 63, 64, 127, 128, 129, 255, 256, 513, 4096, 10003],
)
def test_pto_histogram_cube_uint8_256(length: int, tile: int):
    gen = torch.Generator(device="cpu").manual_seed(42 + length + tile)
    ids = torch.randint(0, 256, (length,), dtype=torch.uint8, generator=gen)
    actual = pto_histogram_cube(ids.npu(), bins=256, tile=tile)
    expected = reference_histogram(ids, 256)

    assert actual.device.type == "npu"
    assert actual.dtype == torch.int32
    assert actual.shape == (256,)
    assert torch.equal(actual.cpu(), expected)


@pytest.mark.parametrize(
    "bins",
    [1, 17, 256, 300, 512, 1000, 1024, 2048, 4096, 5000, 8192, 10000, 16384],
)
@pytest.mark.parametrize("dtype", [torch.int16, torch.int32])
def test_pto_histogram_cube_all_fractals(bins: int, dtype: torch.dtype):
    gen = torch.Generator(device="cpu").manual_seed(100 + bins)
    ids = torch.randint(0, bins, (10003,), dtype=dtype, generator=gen)
    actual = pto_histogram_cube(ids.npu(), bins=bins, tile=128)
    expected = reference_histogram(ids, bins)

    assert actual.shape == (bins,)
    assert actual.dtype == torch.int32
    assert torch.equal(actual.cpu(), expected)


def test_pto_histogram_cube_ignores_out_of_range():
    ids = torch.tensor(
        [-100, -1, 0, 5, 255, 256, 511, 512, 16384, 1 << 25],
        dtype=torch.int32,
    )
    actual = pto_histogram_cube(ids.npu(), bins=512, tile=16)
    expected = reference_histogram(ids, 512)
    assert torch.equal(actual.cpu(), expected)


@pytest.mark.parametrize("fill_val", [0, 1, 255, 511, 4095, 16383])
def test_pto_histogram_cube_constant_values(fill_val: int):
    bins = 16384
    ids = torch.full((5003,), fill_val, dtype=torch.int32)
    actual = pto_histogram_cube(ids.npu(), bins=bins)
    expected = reference_histogram(ids, bins)
    assert torch.equal(actual.cpu(), expected)


def test_pto_histogram_cube_non_contiguous_view():
    base = torch.randint(0, 1024, (4096,), dtype=torch.int32).npu()
    ids = base[3::2]
    actual = pto_histogram_cube(ids, bins=1024)
    expected = reference_histogram(ids, 1024)
    assert torch.equal(actual.cpu(), expected)


def test_pto_histogram_cube_is_deterministic():
    ids = torch.randint(0, 4096, (25000,), dtype=torch.int32).npu()
    first = pto_histogram_cube(ids, bins=4096).cpu()
    for _ in range(5):
        again = pto_histogram_cube(ids, bins=4096).cpu()
        assert torch.equal(first, again)


def test_pto_histogram_cube_flush_boundary():
    # Exceeds kFlushChunks (8192) * 16 * 20 cores to exercise periodic L0C flush.
    length = 2_700_000
    gen = torch.Generator(device="cpu").manual_seed(12345)
    ids = torch.randint(0, 256, (length,), dtype=torch.uint8, generator=gen)
    actual = pto_histogram_cube(ids.npu(), bins=256, tile=16)
    expected = reference_histogram(ids, 256)
    assert torch.equal(actual.cpu(), expected)


def test_pto_histogram_cube_rejects_invalid_inputs():
    with pytest.raises((RuntimeError, ValueError)):
        pto_histogram_cube(torch.zeros(128, dtype=torch.uint8))  # CPU

    with pytest.raises((RuntimeError, ValueError)):
        pto_histogram_cube(torch.zeros(128, dtype=torch.float16).npu())

    with pytest.raises((RuntimeError, ValueError)):
        pto_histogram_cube(torch.zeros((4, 32), dtype=torch.uint8).npu())

    with pytest.raises((RuntimeError, ValueError)):
        pto_histogram_cube(torch.zeros(128, dtype=torch.int32).npu(), bins=0)

    with pytest.raises((RuntimeError, ValueError)):
        pto_histogram_cube(torch.zeros(128, dtype=torch.int32).npu(), bins=16385)

    with pytest.raises((RuntimeError, ValueError)):
        pto_histogram_cube(torch.zeros(128, dtype=torch.uint8).npu(), tile=48)
