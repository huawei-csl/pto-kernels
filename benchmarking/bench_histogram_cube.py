# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# All rights reserved. See LICENSE in the root of the repository.

"""Compare pto_histogram (vector) with pto_histogram_cube (cube) and bincount.

Example (with the extension built and installed):
    python benchmarking/bench_histogram_cube.py --device npu:0
"""

import argparse
import csv
import os
from pathlib import Path

import torch
import torch_npu  # noqa: F401  # pylint: disable=unused-import

from utils import do_bench


MAX_CUBE_BINS = 128 * 128
MAX_VEC_BINS = 256
VALID_TILES = (16, 32, 64, 128)


def positive_int(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def bin_count(value):
    value = positive_int(value)
    if value > MAX_CUBE_BINS:
        raise argparse.ArgumentTypeError(f"must be at most {MAX_CUBE_BINS}")
    return value


def tile_size(value):
    value = positive_int(value)
    if value not in VALID_TILES:
        raise argparse.ArgumentTypeError(f"must be one of {VALID_TILES}")
    return value


def bench(args):
    from pto_kernels import pto_histogram, pto_histogram_cube

    torch.npu.set_device(args.device)
    torch.npu.config.allow_internal_format = False
    torch.manual_seed(args.seed)

    rows = []
    print(
        f"Times: NPU event latency (bins={args.bins}, tile={args.tile}, "
        f"flush_mode={args.flush_mode})."
    )
    print(
        f"{'numel':>10} {'vec_hist us':>12} {'cube_hist us':>13} "
        f"{'bincount us':>12} {'vs_vec':>8} {'vs_bc':>8} {'cube GB/s':>10}"
    )

    in_dtype = torch.uint8 if args.bins <= 256 else torch.int32
    for numel in args.sizes:
        host_ids = torch.randint(0, args.bins, (numel,), dtype=in_dtype)
        ids_npu = host_ids.to(args.device)
        x_fp16 = ids_npu.to(torch.float16) if args.bins <= MAX_VEC_BINS else None

        def cube_hist(ids_npu=ids_npu):
            return pto_histogram_cube(ids_npu, bins=args.bins, tile=args.tile)

        def bincount(ids_npu=ids_npu):
            return torch.bincount(ids_npu.to(torch.int64), minlength=args.bins)

        expected = torch.bincount(host_ids.to(torch.int64), minlength=args.bins).to(
            torch.int32
        )
        actual_cube = cube_hist().cpu()
        if not torch.equal(expected, actual_cube):
            raise RuntimeError(
                f"pto_histogram_cube disagrees with torch.bincount at "
                f"numel={numel}: max diff {(expected - actual_cube).abs().max().item()}"
            )

        timing = {
            "warmup_iters": args.warmup,
            "benchmark_iters": args.iters,
            "flush_cache": not args.no_flush_cache,
            "flush_mode": args.flush_mode,
            "unit": "us",
        }
        cube_us = do_bench(cube_hist, **timing)
        bc_us = do_bench(bincount, **timing)
        if x_fp16 is not None:
            vec_us = do_bench(
                lambda x_fp16=x_fp16: pto_histogram(
                    x_fp16, args.bins, (0.0, float(args.bins))
                ),
                **timing,
            )
            vs_vec = f"{vec_us / cube_us:>7.2f}x"
            vec_str = f"{vec_us:>12.3f}"
        else:
            vec_us = float("nan")
            vs_vec = f"{'n/a':>8}"
            vec_str = f"{'n/a':>12}"

        vs_bc = bc_us / cube_us
        cube_gbps = ids_npu.nbytes / cube_us / 1e3

        rows.append(
            {
                "numel": numel,
                "bins": args.bins,
                "tile": args.tile,
                "pto_histogram_us": vec_us,
                "pto_histogram_cube_us": cube_us,
                "bincount_us": bc_us,
                "speedup_vs_bincount": vs_bc,
                "cube_bandwidth_gbps": cube_gbps,
                "device": str(ids_npu.device),
                "warmup_iters": args.warmup,
                "benchmark_iters": args.iters,
                "flush_cache": not args.no_flush_cache,
                "flush_mode": args.flush_mode,
            }
        )
        print(
            f"{numel:>10} {vec_str} {cube_us:>13.3f} {bc_us:>12.3f} "
            f"{vs_vec} {vs_bc:>7.2f}x {cube_gbps:>10.2f}"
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
        "--bins",
        type=bin_count,
        default=256,
        help=f"number of bins in [1, {MAX_CUBE_BINS}] (default: 256)",
    )
    parser.add_argument(
        "--tile",
        type=tile_size,
        default=128,
        help=f"chunk tile size for pto_histogram_cube, one of {VALID_TILES}",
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
        default=Path("benchmark_data/histogram_cube.csv"),
    )
    bench(parser.parse_args())


if __name__ == "__main__":
    main()
