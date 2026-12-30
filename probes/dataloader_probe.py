#!/usr/bin/env python3
"""Minimal DataLoader throughput & P50/P95/P99 data_time probe template.

Usage:
  Adapt `build_dataloader()` to your project's DataLoader, then run:
    python dataloader_probe.py --steps 100 --warmup 10 --h2d
  Compare real loader throughput against a cached synthetic batch to bisect
  whether GPU starvation comes from the data pipeline or model compute.
"""

from __future__ import annotations

import argparse
import statistics
import time
from typing import Iterable, Any


def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


def measure_loader(
    loader: Iterable[Any],
    steps: int = 100,
    warmup: int = 10,
    move_to_cuda: bool = False,
) -> dict[str, float]:
    """Measure bare DataLoader fetch latency (optionally including H2D copy)."""
    try:
        import torch
    except ImportError:
        torch = None  # type: ignore[assignment]

    latencies_ms: list[float] = []
    it = iter(loader)
    t_prev = time.perf_counter()

    for idx in range(warmup + steps):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)

        if move_to_cuda and torch is not None and torch.cuda.is_available():
            if isinstance(batch, torch.Tensor):
                _ = batch.to("cuda", non_blocking=True)
            elif isinstance(batch, (list, tuple)):
                _ = [x.to("cuda", non_blocking=True) if isinstance(x, torch.Tensor) else x for x in batch]
            elif isinstance(batch, dict):
                _ = {k: (v.to("cuda", non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
            torch.cuda.synchronize()

        t_now = time.perf_counter()
        if idx >= warmup:
            latencies_ms.append((t_now - t_prev) * 1000.0)
        t_prev = time.perf_counter()

    s = sorted(latencies_ms)
    total_s = sum(latencies_ms) / 1000.0
    return {
        "steps": float(len(s)),
        "mean_ms": statistics.fmean(s) if s else 0.0,
        "p50_ms": percentile(s, 50),
        "p95_ms": percentile(s, 95),
        "p99_ms": percentile(s, 99),
        "batches_per_sec": (len(s) / total_s) if total_s > 0 else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Bare DataLoader latency & throughput probe.")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--h2d", action="store_true", help="Also measure H2D transfer + cuda sync")
    args = parser.parse_args()

    # Demo synthetic fallback: replace with your project's real DataLoader.
    demo_loader = ([0] * 1024 for _ in range(args.warmup + args.steps))
    stats = measure_loader(demo_loader, steps=args.steps, warmup=args.warmup, move_to_cuda=args.h2d)
    print(
        f"DataLoader probe ({int(stats['steps'])} steps, h2d={args.h2d}): "
        f"mean={stats['mean_ms']:.2f}ms | p50={stats['p50_ms']:.2f}ms | "
        f"p95={stats['p95_ms']:.2f}ms | p99={stats['p99_ms']:.2f}ms | "
        f"throughput={stats['batches_per_sec']:.1f} batches/s"
    )


if __name__ == "__main__":
    main()
