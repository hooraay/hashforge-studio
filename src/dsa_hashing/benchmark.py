"""Comparative benchmarking across 6 hashing algorithms and 3 workloads (Exercise 3)."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Callable

from .advanced_hashing import CuckooHashTable, RobinHoodHashTable
from .base import HashTableBase, ProbingStrategy
from .chaining import ChainingHashTable
from .open_addressing import OpenAddressingHashTable


@dataclass(frozen=True)
class BenchmarkRow:
    """Aggregated performance, probe, and tail-latency metrics for one strategy."""

    strategy: str
    workload: str
    item_count: int
    final_capacity: int
    load_factor: float
    collisions: int
    avg_insert_probes: float
    avg_hit_probes: float
    avg_miss_probes: float
    max_search_probes: int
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
    max_search_probes = 0
    for key in keys:
        prev = table.metrics.search_probes
        found = table.get(key)
        delta = table.metrics.search_probes - prev
        if delta > max_search_probes:
            max_search_probes = delta
        if found is None:
            raise AssertionError(f"Expected key {key} to be found during benchmark")
    hit_probes = table.metrics.search_probes - before_hit

    before_miss = table.metrics.search_probes
    for key in miss_keys:
        prev = table.metrics.search_probes
        if table.get(key) is not None:
            raise AssertionError(f"Unexpected miss key {key} found during benchmark")
        delta = table.metrics.search_probes - prev
        if delta > max_search_probes:
            max_search_probes = delta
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
        max_search_probes=max_search_probes,
        rehashes=table.metrics.rehashes,
        elapsed_ms=round(elapsed_ms, 3),
    )


def run_collision_benchmark(
    sample_size: int = 1000, seed: int = 42
) -> list[BenchmarkRow]:
    """Compare 6 hashing algorithms across Uniform, Adversarial, and Skewed workloads."""
    rng = random.Random(seed)
    uniform_keys = rng.sample(range(100_000, 999_999), sample_size)
    uniform_misses = [k + 1_000_000 for k in uniform_keys[:250]]

    # Adversarial workload: multiples of 11*16=176 provoke heavy clustering.
    adversarial_keys = [5 + i * 176 for i in range(sample_size)]
    adversarial_misses = [6 + i * 176 for i in range(250)]

    # Clustered Mixed workload: dense runs mixed with sparse jumps.
    clustered_keys = [
        (i // 8) * 1000 + (i % 8) for i in range(sample_size)
    ]
    clustered_misses = [(i // 8) * 1000 + 50 for i in range(250)]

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
        (
            "Robin Hood",
            lambda: RobinHoodHashTable(initial_capacity=11, max_load_factor=0.80),
        ),
        (
            "Cuckoo Hashing",
            lambda: CuckooHashTable(initial_capacity=11, max_load_factor=0.45),
        ),
    ]

    results: list[BenchmarkRow] = []
    for workload_name, keys, misses in (
        ("Uniform Random", uniform_keys, uniform_misses),
        ("Adversarial Stride", adversarial_keys, adversarial_misses),
        ("Clustered Burst", clustered_keys, clustered_misses),
    ):
        for strategy_name, factory in strategies:
            results.append(
                _measure_table(strategy_name, workload_name, factory, keys, misses)
            )
    return results


def format_benchmark_report(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows into an aligned comparative text table."""
    header = (
        f"{'Workload':<19} {'Strategy':<18} {'Cap':>5} {'LF':>5} "
        f"{'Coll':>5} {'Ins':>6} {'Hit':>6} {'Mis':>6} {'Max':>4} "
        f"{'Reh':>4} {'ms':>7}"
    )
    divider = "-" * len(header)
    lines = [header, divider]
    for row in rows:
        lines.append(
            f"{row.workload:<19} {row.strategy:<18} {row.final_capacity:>5} "
            f"{row.load_factor:>5.2f} {row.collisions:>5} "
            f"{row.avg_insert_probes:>6.3f} {row.avg_hit_probes:>6.3f} "
            f"{row.avg_miss_probes:>6.3f} {row.max_search_probes:>4} "
            f"{row.rehashes:>4} {row.elapsed_ms:>7.2f}"
        )
    return "\n".join(lines)
