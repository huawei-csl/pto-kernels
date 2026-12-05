# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# All rights reserved. See LICENSE in the root of the repository.

"""Compare run_histogram (Python: pto_histogram) with the NPU alternatives.

Example (with the extension built and installed):
    python benchmarking/bench_histogram.py --device npu:0

The sweep runs over both input length and bin count, because the kernel costs
one pass over the data per bin: it probes every bin edge in turn and counts the
elements below it. Latency is therefore expected to grow roughly linearly in
`--bins`, and the `us/bin` column is the figure to watch -- it is what would
have to fall for the kernel to stop being bin-bound.

Four arms are timed:

* ``pto default`` -- ``pto_histogram(x, bins)``. The range spans the input, so
  it includes a device-side ``aminmax`` reduction the kernel then reads.
* ``pto range``   -- ``pto_histogram(x, bins, (lo, hi))``. Same work without
  the reduction; the gap between the two arms is what the default path costs.
* ``histc``       -- ``torch.histc``, the closest built-in: equal-width bins
  over a fixed range, dropping whatever falls outside it.
* ``bucketize``   -- ``torch.bucketize`` followed by ``torch.bincount``, the
  composition one would otherwise reach for.

Only the ``pto range`` arm is checked against an oracle, and it is checked
exactly: ``torch.histogram`` on the host, which is what tests/test_histogram.py
treats as ground truth. The other arms bin by scaling and truncating rather
than by comparing against bin edges, so they disagree with it on inputs that
sit on an edge; they are timed, not validated, and `--check-baselines` reports
how far apart they land without failing the run.

Timings use NPU events and cover all device work in each public call. Bandwidth
counts input bytes only.
"""

import argparse
import csv
import os
from pathlib import Path

import torch
import torch_npu  # noqa: F401  # pylint: disable=unused-import

from utils import do_bench


# The kernel's host wrapper rejects anything larger; see kHistMaxBins.
MAX_BINS = 256


def positive_int(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def bin_count(value):
    value = positive_int(value)
    if value > MAX_BINS:
        raise argparse.ArgumentTypeError(f"must be at most {MAX_BINS}")
    return value


def _reference_counts(host, bins, lo, hi):
    """The counts `pto_histogram` must produce, computed on the host.

    `torch.histogram` has no float16 implementation, so the input is widened
    first; every float16 value is exact in float32, so this changes nothing
    about which bin an element lands in.
    """
    expected, _ = torch.histogram(host.to(torch.float32), bins, range=(lo, hi))
    return expected


def bench(args):
    from pto_kernels import pto_histogram

    torch.npu.set_device(args.device)
    torch.npu.config.allow_internal_format = False
    torch.manual_seed(args.seed)

    rows = []
    print("Times: NPU event latency. Speedup = histc latency / pto range latency.")
    print("us/bin: pto range latency divided by the bin count.")
    print(
        f"{'numel':>10} {'bins':>5} {'pto def us':>11} {'pto rng us':>11} "
        f"{'histc us':>10} {'bucket us':>10} {'speedup':>8} {'us/bin':>8} "
        f"{'GB/s':>8}"
    )

    for numel in args.sizes:
        # Generated on the host so the oracle is independent of the device.
        host = (10 * torch.rand(numel, dtype=torch.float16) - 5).to(torch.float16)
        x = host.to(args.device)

        # A range taken from the input itself, so the explicit-range arm spans
        # exactly what the default arm would derive on the device.
        lo = host.min().item()
        hi = host.max().item()
        if lo == hi:  # torch widens an empty range by half a unit each way
            lo, hi = lo - 0.5, hi + 0.5

        for bins in args.bins:
            edges = torch.linspace(lo, hi, bins + 1, device=args.device)
            inner_edges = edges[1:-1].contiguous()

            def pto_default(x=x, bins=bins):
                return pto_histogram(x, bins)

            def pto_range(x=x, bins=bins, lo=lo, hi=hi):
                return pto_histogram(x, bins, (lo, hi))

            def histc(x=x, bins=bins, lo=lo, hi=hi):
                return torch.histc(x, bins, lo, hi)

            def bucketize(x=x, bins=bins, inner_edges=inner_edges):
                return torch.bincount(
                    torch.bucketize(x.float(), inner_edges), minlength=bins
                )

            expected = _reference_counts(host, bins, lo, hi)
            actual, _ = pto_range()
            torch.npu.synchronize()
            if not torch.equal(expected, actual.cpu()):
                raise RuntimeError(
                    f"pto_histogram disagrees with torch.histogram at "
                    f"numel={numel}, bins={bins}: "
                    f"max diff {(expected - actual.cpu()).abs().max().item()}"
                )

            baseline_gap = ""
            if args.check_baselines:
                # Reported, never asserted: these bin by scaling and
                # truncating, so they legitimately differ on edge-sitting
                # inputs. A large gap still says the comparison is apples to
                # oranges, which is worth seeing next to the timings.
                histc_diff = (expected - histc().cpu().float()).abs().max().item()
                bucket_diff = (expected - bucketize().cpu().float()).abs().max().item()
                torch.npu.synchronize()
                baseline_gap = f"  [histc off by {histc_diff:.0f}, bucketize off by {bucket_diff:.0f}]"

            timing = {
                "warmup_iters": args.warmup,
                "benchmark_iters": args.iters,
                "flush_cache": not args.no_flush_cache,
                "unit": "us",
            }
            pto_default_us = do_bench(pto_default, **timing)
            pto_range_us = do_bench(pto_range, **timing)
            histc_us = do_bench(histc, **timing)
            bucketize_us = do_bench(bucketize, **timing)
            if min(pto_default_us, pto_range_us, histc_us, bucketize_us) <= 0:
                raise RuntimeError("NPU event latency must be positive")

            speedup = histc_us / pto_range_us
            us_per_bin = pto_range_us / bins
            bandwidth = x.nbytes / pto_range_us / 1e3

            rows.append(
                {
                    "numel": numel,
                    "bins": bins,
                    "pto_default_time_us": pto_default_us,
                    "pto_range_time_us": pto_range_us,
                    "histc_time_us": histc_us,
                    "bucketize_time_us": bucketize_us,
                    "speedup_vs_histc": speedup,
                    "pto_us_per_bin": us_per_bin,
                    "pto_bandwidth_gbps": bandwidth,
                    "device": str(x.device),
                    "warmup_iters": args.warmup,
                    "benchmark_iters": args.iters,
                    "flush_cache": not args.no_flush_cache,
                }
            )
            print(
                f"{numel:>10} {bins:>5} {pto_default_us:>11.3f} "
                f"{pto_range_us:>11.3f} {histc_us:>10.3f} {bucketize_us:>10.3f} "
                f"{speedup:>7.2f}x {us_per_bin:>8.3f} {bandwidth:>8.1f}"
                f"{baseline_gap}"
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
        default=[
            65536,
            262144,
            1048576,
            4194304,
            16777216,
        ],
        help="input element counts (default: 64 Ki up to 16 Mi)",
    )
    parser.add_argument(
        "--bins",
        type=bin_count,
        nargs="+",
        default=[8, 32, 64, 128, 256],
        help=f"bin counts to sweep, at most {MAX_BINS} (default: 8 up to 256)",
    )
    parser.add_argument("--warmup", type=positive_int, default=5)
    parser.add_argument("--iters", type=positive_int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-flush-cache", action="store_true")
    parser.add_argument(
        "--check-baselines",
        action="store_true",
        help="also report how far histc and bucketize land from the oracle",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("benchmark_data/histogram.csv")
    )
    bench(parser.parse_args())


if __name__ == "__main__":
    main()
