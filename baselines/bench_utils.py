#!/usr/bin/env python3
"""Timing helpers shared by the render-throughput benchmarks."""

from __future__ import annotations

import hashlib
import math
import statistics
import time
from pathlib import Path


def timing_summary(samples: list[float]) -> dict:
    """Retain raw milliseconds and linearly interpolated quantiles, including n=1."""
    if not samples or any(not math.isfinite(x) or x < 0 for x in samples):
        raise ValueError("timing samples must be nonempty, finite, and nonnegative")
    ordered = sorted(samples)

    def quantile(q):
        pos = (len(ordered) - 1) * q
        lo, hi = math.floor(pos), math.ceil(pos)
        return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)

    return {"samples_ms": list(samples), "count": len(samples),
            "mean_ms": statistics.fmean(samples),
            "stdev_ms": statistics.stdev(samples) if len(samples) > 1 else 0.0,
            "p50_ms": quantile(.5), "p95_ms": quantile(.95),
            "min_ms": ordered[0], "max_ms": ordered[-1]}


def timed(fn, warmup: int, repeat: int, device) -> dict:
    """Time only fn; synchronize both boundaries and exclude warmup samples."""
    import torch

    if warmup < 0 or repeat < 1:
        raise ValueError("warmup must be nonnegative and repeat must be positive")
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)
    samples = []
    for _ in range(repeat):
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize(device)
        samples.append((time.perf_counter() - start) * 1000.0)
    return timing_summary(samples)


def file_identity(path: str) -> dict:
    """Hash checkpoint/config provenance outside all model timing intervals."""
    source = Path(path).resolve(strict=True)
    digest = hashlib.sha256()
    with source.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(source), "bytes": source.stat().st_size,
            "sha256": digest.hexdigest()}


def validate_bench_args(args) -> None:
    """Reject invalid benchmark settings before any model is loaded."""
    if args.bench_window < 1 or args.bench_warmup < 0 or args.bench_repeat < 1:
        raise ValueError("require bench_window >= 1, bench_warmup >= 0, bench_repeat >= 1")
    if not args.bench_targets or any(n < 1 for n in args.bench_targets):
        raise ValueError("bench_targets must contain positive target counts")
    render_shape = getattr(args, "bench_render_shape", None)
    if render_shape is not None and (len(render_shape) != 2 or min(render_shape) < 1):
        raise ValueError("bench_render_shape must be a positive height and width")
    if Path(args.bench_out).exists() and not args.bench_overwrite:
        raise ValueError("bench_out exists; choose a new path or pass --bench_overwrite")
