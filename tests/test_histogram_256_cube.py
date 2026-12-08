# --------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# All rights reserved.
# See LICENSE in the root of the software repository:
# https://github.com/huawei-csl/pto-kernels/
# for the full License text.
# --------------------------------------------------------------------------------

import pytest
import torch
from pto_kernels import pto_histogram_256_cube


def reference_histogram_256(ids: torch.Tensor) -> torch.Tensor:
    return torch.bincount(ids.cpu().to(torch.int64), minlength=256).to(torch.int32)


@pytest.mark.parametrize("tile", [16, 32, 64, 128])
@pytest.mark.parametrize(
    "length",
    [
        0,
        1,
        15,
        16,
        17,
        63,
        64,
        127,
        128,
        129,
        255,
        256,
        513,
        4096,
        10003,
        100003,
    ],
)
def test_pto_histogram_256_cube_matches_bincount(length: int, tile: int):
    gen = torch.Generator(device="cpu").manual_seed(42 + length + tile)
    ids = torch.randint(0, 256, (length,), dtype=torch.uint8, generator=gen)
    actual = pto_histogram_256_cube(ids.npu(), tile=tile)
    expected = reference_histogram_256(ids)

    assert actual.device.type == "npu"
    assert actual.dtype == torch.int32
    assert actual.shape == (256,)
    assert torch.equal(actual.cpu(), expected)


@pytest.mark.parametrize("fill_val", [0, 1, 15, 16, 127, 128, 255])
def test_pto_histogram_256_cube_constant_values(fill_val: int):
    ids = torch.full((5003,), fill_val, dtype=torch.uint8)
    actual = pto_histogram_256_cube(ids.npu())
    expected = reference_histogram_256(ids)
    assert torch.equal(actual.cpu(), expected)


def test_pto_histogram_256_cube_uniform_all_bins():
    ids = torch.arange(256, dtype=torch.uint8).repeat(37)
    actual = pto_histogram_256_cube(ids.npu())
    expected = torch.full((256,), 37, dtype=torch.int32)
    assert torch.equal(actual.cpu(), expected)


def test_pto_histogram_256_cube_non_contiguous_view():
    base = torch.randint(0, 256, (4096,), dtype=torch.uint8).npu()
    ids = base[3::2]
    actual = pto_histogram_256_cube(ids)
    expected = reference_histogram_256(ids)
    assert torch.equal(actual.cpu(), expected)


def test_pto_histogram_256_cube_is_deterministic():
    ids = torch.randint(0, 256, (25000,), dtype=torch.uint8).npu()
    first = pto_histogram_256_cube(ids).cpu()
    for _ in range(5):
        again = pto_histogram_256_cube(ids).cpu()
        assert torch.equal(first, again)


def test_pto_histogram_256_cube_flush_boundary():
    # Exceeds kFlushChunks (8192) * 16 * 20 cores to exercise periodic L0C flush.
    length = 2_700_000
    gen = torch.Generator(device="cpu").manual_seed(12345)
    ids = torch.randint(0, 256, (length,), dtype=torch.uint8, generator=gen)
    actual = pto_histogram_256_cube(ids.npu(), tile=16)
    expected = reference_histogram_256(ids)
    assert torch.equal(actual.cpu(), expected)


def test_pto_histogram_256_cube_rejects_invalid_inputs():
    with pytest.raises((RuntimeError, ValueError)):
        pto_histogram_256_cube(torch.zeros(128, dtype=torch.uint8))  # CPU

    with pytest.raises((RuntimeError, ValueError)):
        pto_histogram_256_cube(torch.zeros(128, dtype=torch.int32).npu())

    with pytest.raises((RuntimeError, ValueError)):
        pto_histogram_256_cube(torch.zeros((4, 32), dtype=torch.uint8).npu())

    with pytest.raises((RuntimeError, ValueError)):
        pto_histogram_256_cube(torch.zeros(128, dtype=torch.uint8).npu(), tile=48)
