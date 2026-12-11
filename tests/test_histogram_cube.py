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


def check_histogram(x, bins, hist_range=None, **kwargs):
    x = x.npu()
    counts, edges = pto_histogram_cube(x, bins, range=hist_range, **kwargs)
    # CPU torch.histogram lacks fp16 support. Round the oracle's edges to
    # the input dtype before using them to bin the fp16 samples.
    host = x.cpu().float()
    expected = torch.histogram(host, bins, range=hist_range)
    if x.dtype == torch.float16:
        rounded = expected.bin_edges.half().float()
        expected = torch.histogram(host, bins=rounded)
    assert counts.device == edges.device == x.device
    assert counts.dtype == edges.dtype == x.dtype
    torch.testing.assert_close(counts.cpu(), expected.hist.to(x.dtype), rtol=0, atol=0)
    torch.testing.assert_close(edges.cpu(), expected.bin_edges.to(x.dtype))


@pytest.mark.parametrize("tile", [16, 32, 64, 128])
@pytest.mark.parametrize(
    "length",
    [0, 1, 15, 16, 17, 63, 64, 127, 128, 129, 255, 256, 513, 4096, 10003],
)
def test_pto_histogram_cube_fp16_256(length: int, tile: int):
    gen = torch.Generator(device="cpu").manual_seed(42 + length + tile)
    ids = torch.randint(0, 256, (length,), dtype=torch.float16, generator=gen)
    check_histogram(ids, 256, (0, 256), tile=tile)


@pytest.mark.parametrize(
    "bins",
    [1, 17, 256, 300, 512, 1000, 1024, 2048, 4096, 5000, 8192, 10000, 16384],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_pto_histogram_cube_all_fractals(bins: int, dtype: torch.dtype):
    gen = torch.Generator(device="cpu").manual_seed(100 + bins)
    ids = torch.randint(0, bins, (10003,), dtype=dtype, generator=gen)
    ids[-1] = bins
    check_histogram(ids, bins, (0, bins), tile=128)


def test_pto_histogram_cube_ignores_out_of_range():
    ids = torch.tensor(
        [-100, -1, 0, 5, 255, 256, 511, 512, 16384, 1 << 25],
        dtype=torch.float32,
    )
    check_histogram(ids, 512, (0, 512), tile=16)


@pytest.mark.parametrize("fill_val", [0, 1, 255, 511, 4095, 16383])
def test_pto_histogram_cube_constant_values(fill_val: int):
    bins = 16384
    ids = torch.full((5003,), fill_val, dtype=torch.float32)
    check_histogram(ids, bins)


def test_pto_histogram_cube_non_contiguous_view():
    base = torch.arange(256, dtype=torch.float16).reshape(16, 16).npu()
    check_histogram(base[1::2].T, 13)


@pytest.mark.parametrize("values", [torch.empty(0), torch.tensor(2.5)])
@pytest.mark.parametrize("hist_range", [None, (2.5, 2.5)])
def test_pto_histogram_cube_scalar_and_empty(values, hist_range):
    check_histogram(values, 7, hist_range)


def test_pto_histogram_cube_bin_edges_and_outliers():
    values = torch.tensor([-2, -1, -0.75, -0.5, 0, 0.5, 1, 2, torch.nan])
    check_histogram(values, 4, (-1, 1))


def test_pto_histogram_cube_casts_final_count_to_input_dtype():
    check_histogram(torch.ones(5003, dtype=torch.float16), 1, (0, 2))


def test_pto_histogram_cube_default_bins():
    x = torch.tensor([1.0, 2.0, 3.0])
    hist, bin_edges = pto_histogram_cube(input=x.npu())
    expected = torch.histogram(x)
    torch.testing.assert_close(hist.cpu(), expected[0])
    torch.testing.assert_close(bin_edges.cpu(), expected[1])


def test_pto_histogram_cube_is_deterministic():
    ids = torch.randint(0, 4096, (25000,), dtype=torch.float32).npu()
    first = pto_histogram_cube(ids, bins=4096)[0].cpu()
    for _ in range(5):
        again = pto_histogram_cube(ids, bins=4096)[0].cpu()
        assert torch.equal(first, again)


def test_pto_histogram_cube_flush_boundary():
    # Exceeds kFlushChunks (8192) * 16 * 20 cores to exercise periodic L0C flush.
    length = 2_700_000
    gen = torch.Generator(device="cpu").manual_seed(12345)
    ids = torch.randint(0, 256, (length,), dtype=torch.float16, generator=gen)
    check_histogram(ids, 256, (0, 256), tile=16)


def test_pto_histogram_cube_rejects_invalid_inputs():
    with pytest.raises((RuntimeError, ValueError)):
        pto_histogram_cube(torch.zeros(128, dtype=torch.float32))  # CPU

    with pytest.raises((RuntimeError, ValueError)):
        pto_histogram_cube(torch.zeros(128, dtype=torch.bool).npu())

    with pytest.raises((RuntimeError, ValueError)):
        pto_histogram_cube(torch.zeros(4).npu(), bins=4, range=(2, 1))

    with pytest.raises((RuntimeError, ValueError)):
        pto_histogram_cube(torch.zeros(128, dtype=torch.float32).npu(), bins=0)

    with pytest.raises((RuntimeError, ValueError)):
        pto_histogram_cube(torch.zeros(128, dtype=torch.float32).npu(), bins=16385)

    with pytest.raises((RuntimeError, ValueError)):
        pto_histogram_cube(torch.zeros(128, dtype=torch.float32).npu(), tile=48)


@pytest.mark.parametrize("bounds", [(0,), (0, 1, 2), (0, torch.inf)])
def test_pto_histogram_cube_rejects_invalid_range(bounds):
    with pytest.raises(RuntimeError):
        pto_histogram_cube(torch.zeros(4).npu(), bins=4, range=bounds)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_pto_histogram_cube_fractional_range(dtype):
    x = torch.linspace(-1.5, 2.75, 4097).to(dtype).reshape(17, 241)
    check_histogram(x, 73, (-1.125, 2.375))
