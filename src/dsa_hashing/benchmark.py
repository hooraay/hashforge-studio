"""Comparative benchmarking across collision resolution strategies (Exercise 3)."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Callable

from .base import HashTableBase, ProbingStrategy
from .chaining import ChainingHashTable
from .open_addressing import OpenAddressingHashTable


@dataclass(frozen=True)
class BenchmarkRow:
    """Aggregated performance and probe metrics for one strategy and workload."""

    strategy: str
    workload: str
    item_count: int
    final_capacity: int
    load_factor: float
    collisions: int
    avg_insert_probes: float
    avg_hit_probes: float
    avg_miss_probes: float
    rehashes: int
    elapsed_ms: float


def _measure_table(
    name: str,
    workload: str,
    factory: Callable[[], HashTableBase[int, int]],
    keys: list[int],
    miss_keys: list[int],
) -> BenchmarkRow:
    table = factory()
    start = time.perf_counter()

    for idx, key in enumerate(keys):
        table.put(key, idx)
    insert_probes = table.metrics.insert_probes

    before_hit = table.metrics.search_probes
    for key in keys:
        found = table.get(key)
        if found is None:
            raise AssertionError(f"Expected key {key} to be found during benchmark")
    hit_probes = table.metrics.search_probes - before_hit

    before_miss = table.metrics.search_probes
    for key in miss_keys:
        if table.get(key) is not None:
            raise AssertionError(f"Unexpected miss key {key} found during benchmark")
    miss_probes = table.metrics.search_probes - before_miss

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    n = max(1, len(keys))
    m = max(1, len(miss_keys))

    return BenchmarkRow(
        strategy=name,
        workload=workload,
        item_count=len(table),
        final_capacity=table.capacity,
        load_factor=round(table.load_factor, 4),
        collisions=table.metrics.collisions,
        avg_insert_probes=round(insert_probes / n, 3),
        avg_hit_probes=round(hit_probes / n, 3),
        avg_miss_probes=round(miss_probes / m, 3),
        rehashes=table.metrics.rehashes,
        elapsed_ms=round(elapsed_ms, 3),
    )


def run_collision_benchmark(
    sample_size: int = 1000, seed: int = 42
) -> list[BenchmarkRow]:
    """Compare Separate Chaining and Open Addressing across two key distributions."""
    rng = random.Random(seed)
    uniform_keys = rng.sample(range(100_000, 999_999), sample_size)
    uniform_misses = [k + 1_000_000 for k in uniform_keys[:250]]

    # Adversarial workload: multiples of 11*16=176 provoke heavy clustering.
    adversarial_keys = [5 + i * 176 for i in range(sample_size)]
    adversarial_misses = [6 + i * 176 for i in range(250)]

    strategies: list[tuple[str, Callable[[], HashTableBase[int, int]]]] = [
        (
            "Separate Chaining",
            lambda: ChainingHashTable(initial_capacity=11, max_load_factor=0.75),
        ),
        (
            "Linear Probing",
            lambda: OpenAddressingHashTable(
                initial_capacity=11,
                max_load_factor=0.65,
                strategy=ProbingStrategy.LINEAR,
            ),
        ),
        (
            "Quadratic Probing",
            lambda: OpenAddressingHashTable(
                initial_capacity=16,
                max_load_factor=0.65,
                strategy=ProbingStrategy.QUADRATIC,
            ),
        ),
        (
            "Double Hashing",
            lambda: OpenAddressingHashTable(
                initial_capacity=11,
                max_load_factor=0.65,
                strategy=ProbingStrategy.DOUBLE_HASHING,
            ),
        ),
    ]

    results: list[BenchmarkRow] = []
    for workload_name, keys, misses in (
        ("Uniform Random", uniform_keys, uniform_misses),
        ("Adversarial Stride", adversarial_keys, adversarial_misses),
    ):
        for strategy_name, factory in strategies:
            results.append(
                _measure_table(strategy_name, workload_name, factory, keys, misses)
            )
    return results


def format_benchmark_report(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows into an aligned comparative text table."""
    header = (
        f"{'Workload':<20} {'Strategy':<20} {'Cap':>6} {'LF':>6} "
        f"{'Coll':>6} {'InsPrb':>7} {'HitPrb':>7} {'MisPrb':>7} "
        f"{'Rehash':>6} {'Time(ms)':>8}"
    )
    divider = "-" * len(header)
    lines = [header, divider]
    for row in rows:
        lines.append(
            f"{row.workload:<20} {row.strategy:<20} {row.final_capacity:>6} "
            f"{row.load_factor:>6.2f} {row.collisions:>6} "
            f"{row.avg_insert_probes:>7.3f} {row.avg_hit_probes:>7.3f} "
            f"{row.avg_miss_probes:>7.3f} {row.rehashes:>6} {row.elapsed_ms:>8.3f}"
        )
    return "\n".join(lines)
