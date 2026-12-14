from collections.abc import Callable
from time import perf_counter_ns

import numpy as np


def benchmark_ms(
    forward: Callable[[], object], *, warmup: int = 20, iterations: int = 100
) -> dict:
    """Time synchronous, batch-1 CPU forward passes after warmup."""
    for _ in range(warmup):
        forward()
    times = []
    for _ in range(iterations):
        start = perf_counter_ns()
        forward()
        times.append((perf_counter_ns() - start) / 1_000_000)
    return {
        "warmup": warmup,
        "iterations": iterations,
        "median_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
    }
