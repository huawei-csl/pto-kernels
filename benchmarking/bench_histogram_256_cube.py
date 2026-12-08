# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# All rights reserved. See LICENSE in the root of the repository.

"""Compare pto_histogram (vector, 256 bins) with pto_histogram_256_cube (cube).

Example (with the extension built and installed):
    python benchmarking/bench_histogram_256_cube.py --device npu:0

Three arms are timed across input lengths:

* ``pto_histogram``          -- ``pto_histogram(x_fp16, 256, (0.0, 256.0))``
  on the vector cores.
* ``pto_histogram_256_cube`` -- ``pto_histogram_256_cube(ids_u8, tile=...)``
  on the cube + vector cores.
* ``bincount``               -- ``torch.bincount(ids_u8.to(torch.int64), minlength=256)``
  as the PyTorch NPU baseline.

Timings use NPU events via ``utils.do_bench`` and cover all device work in each
call. Bandwidth counts input bytes of ``ids_u8`` (1 byte/element) for
``pto_histogram_256_cube`` and ``x_fp16`` (2 bytes/element) for
``pto_histogram``.
"""

import argparse
import csv
import os
from pathlib import Path

import torch
import torch_npu  # noqa: F401  # pylint: disable=unused-import

from utils import do_bench


BINS = 256
VALID_TILES = (16, 32, 64, 128)


def positive_int(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def tile_size(value):
    value = positive_int(value)
    if value not in VALID_TILES:
        raise argparse.ArgumentTypeError(f"must be one of {VALID_TILES}")
    return value


def bench(args):
    from pto_kernels import pto_histogram, pto_histogram_256_cube

    torch.npu.set_device(args.device)
    torch.npu.config.allow_internal_format = False
    torch.manual_seed(args.seed)

    rows = []
    print(
        f"Times: NPU event latency (tile={args.tile}, flush_mode={args.flush_mode}). "
        "Speedup = pto_histogram us / pto_histogram_256_cube us."
    )
    print(
        f"{'numel':>10} {'vec_hist us':>12} {'cube_hist us':>13} "
        f"{'bincount us':>12} {'vs_vec':>8} {'vs_bc':>8} {'cube GB/s':>10}"
    )

    for numel in args.sizes:
        host_u8 = torch.randint(0, BINS, (numel,), dtype=torch.uint8)
        ids_u8 = host_u8.to(args.device)
        x_fp16 = ids_u8.to(torch.float16)

        def vec_hist(x_fp16=x_fp16):
            return pto_histogram(x_fp16, BINS, (0.0, float(BINS)))

        def cube_hist(ids_u8=ids_u8):
            return pto_histogram_256_cube(ids_u8, tile=args.tile)

        def bincount(ids_u8=ids_u8):
            return torch.bincount(ids_u8.to(torch.int64), minlength=BINS)

        expected = torch.bincount(host_u8.to(torch.int64), minlength=BINS).to(
            torch.int32
        )
        actual_cube = cube_hist().cpu()
        if not torch.equal(expected, actual_cube):
            raise RuntimeError(
                f"pto_histogram_256_cube disagrees with torch.bincount at "
                f"numel={numel}: max diff {(expected - actual_cube).abs().max().item()}"
            )

        timing = {
            "warmup_iters": args.warmup,
            "benchmark_iters": args.iters,
            "flush_cache": not args.no_flush_cache,
            "flush_mode": args.flush_mode,
            "unit": "us",
        }
        vec_us = do_bench(vec_hist, **timing)
        cube_us = do_bench(cube_hist, **timing)
        bc_us = do_bench(bincount, **timing)
        if min(vec_us, cube_us, bc_us) <= 0:
            raise RuntimeError("NPU event latency must be positive")

        speedup_vs_vec = vec_us / cube_us
        speedup_vs_bc = bc_us / cube_us
        cube_gbps = ids_u8.nbytes / cube_us / 1e3

        rows.append(
            {
                "numel": numel,
                "tile": args.tile,
                "pto_histogram_us": vec_us,
                "pto_histogram_256_cube_us": cube_us,
                "bincount_us": bc_us,
                "speedup_vs_pto_histogram": speedup_vs_vec,
                "speedup_vs_bincount": speedup_vs_bc,
                "cube_bandwidth_gbps": cube_gbps,
                "device": str(ids_u8.device),
                "warmup_iters": args.warmup,
                "benchmark_iters": args.iters,
                "flush_cache": not args.no_flush_cache,
                "flush_mode": args.flush_mode,
            }
        )
        print(
            f"{numel:>10} {vec_us:>12.3f} {cube_us:>13.3f} {bc_us:>12.3f} "
            f"{speedup_vs_vec:>7.2f}x {speedup_vs_bc:>7.2f}x {cube_gbps:>10.2f}"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default=os.environ.get("NPU_DEVICE", "npu:0"))
    parser.add_argument(
        "--sizes",
        type=positive_int,
        nargs="+",
        default=[1024, 16384, 131072, 1048576, 4194304, 16777216],
        help="input element counts (default: 1 Ki up to 16 Mi)",
    )
    parser.add_argument(
        "--tile",
        type=tile_size,
        default=128,
        help=f"chunk tile size for pto_histogram_256_cube, one of {VALID_TILES}",
    )
    parser.add_argument("--warmup", type=positive_int, default=5)
    parser.add_argument("--iters", type=positive_int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-flush-cache", action="store_true")
    parser.add_argument(
        "--flush-mode",
        choices=("write", "read", "none"),
        default="read",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmark_data/histogram_256_cube.csv"),
    )
    bench(parser.parse_args())


if __name__ == "__main__":
    main()
