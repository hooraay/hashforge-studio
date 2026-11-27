"""Advanced hashing algorithms: Robin Hood Hashing and Cuckoo Hashing."""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Generic, Iterator, Optional, TypeVar

from .base import HashTableBase, compute_raw_hash, next_prime

K = TypeVar("K")
V = TypeVar("V")


@dataclass
class _RHEntry(Generic[K, V]):
    """Slot entry storing Probe Sequence Length (PSL) for Robin Hood Hashing."""

    key: K
    value: V
    psl: int


class RobinHoodHashTable(HashTableBase[K, V]):
    """Open-addressing hash table using Robin Hood displacement and backward-shift deletion.

    Key properties:
    - Equalizes probe sequence lengths (PSL) across keys, bounding worst-case tail latency.
    - Uses backward-shift deletion instead of tombstones, keeping empty slots clean.
    - Supports early-exit lookup once probe distance exceeds the slot's stored PSL.
    """

    def __init__(
        self,
        initial_capacity: int = 11,
        max_load_factor: float = 0.80,
        auto_resize: bool = True,
    ) -> None:
        capacity = next_prime(initial_capacity) if auto_resize else initial_capacity
        super().__init__(initial_capacity=capacity, max_load_factor=max_load_factor)
        self._auto_resize = auto_resize
        self._slots: list[Optional[_RHEntry[K, V]]] = [None] * self._capacity

    def _find_index(self, key: K, record_search_probes: bool = True) -> Optional[int]:
        ideal = compute_raw_hash(key) % self._capacity
        for psl in range(self._capacity):
            if record_search_probes:
                self.metrics.search_probes += 1
            idx = (ideal + psl) % self._capacity
            slot = self._slots[idx]
            if slot is None or psl > slot.psl:
                return None
            if slot.key == key:
                return idx
        return None

    def put(self, key: K, value: V) -> bool:
        """Insert or update key using Robin Hood swapping. Return True if newly added."""
        self.metrics.operations += 1
        existing_idx = self._find_index(key, record_search_probes=False)
        if existing_idx is not None:
            self.metrics.insert_probes += 1
            slot = self._slots[existing_idx]
            assert slot is not None
            slot.value = value
            return False

        if self._auto_resize and (self._size + 1) / self._capacity > self._max_load_factor:
            self._rehash(next_prime(self._capacity * 2))

        cur_key: K = key
        cur_val: V = value
        cur_psl = 0
        idx = compute_raw_hash(key) % self._capacity

        for _ in range(self._capacity):
            self.metrics.insert_probes += 1
            slot = self._slots[idx]
            if slot is None:
                if cur_psl > 0:
                    self.metrics.collisions += 1
                self._slots[idx] = _RHEntry(key=cur_key, value=cur_val, psl=cur_psl)
                self._size += 1
                return True

            if cur_psl > slot.psl:
                # Steal the slot from the richer entry (smaller PSL).
                self.metrics.collisions += 1
                self._slots[idx] = _RHEntry(key=cur_key, value=cur_val, psl=cur_psl)
                cur_key, cur_val, cur_psl = slot.key, slot.value, slot.psl

            cur_psl += 1
            idx = (idx + 1) % self._capacity

        raise OverflowError("RobinHoodHashTable is Full")

    def get(self, key: K, default: Optional[V] = None) -> Optional[V]:
        """Search with early exit when probe distance exceeds slot PSL."""
        self.metrics.operations += 1
        idx = self._find_index(key, record_search_probes=True)
        if idx is None:
            return default
        slot = self._slots[idx]
        return slot.value if slot is not None else default

    def trace_get(self, key: K) -> tuple[Optional[V], list[int]]:
        """Lookup key and return (value_or_none, list_of_probed_indices)."""
        self.metrics.operations += 1
        ideal = compute_raw_hash(key) % self._capacity
        trace: list[int] = []
        for psl in range(self._capacity):
            self.metrics.search_probes += 1
            idx = (ideal + psl) % self._capacity
            trace.append(idx)
            slot = self._slots[idx]
            if slot is None or psl > slot.psl:
                return None, trace
            if slot.key == key:
                return slot.value, trace
        return None, trace

    def delete(self, key: K) -> bool:
        """Delete key via backward-shift deletion (zero tombstones)."""
        self.metrics.operations += 1
        ideal = compute_raw_hash(key) % self._capacity
        found_idx: Optional[int] = None

        for psl in range(self._capacity):
            self.metrics.delete_probes += 1
            idx = (ideal + psl) % self._capacity
            slot = self._slots[idx]
            if slot is None or psl > slot.psl:
                return False
            if slot.key == key:
                found_idx = idx
                break

        if found_idx is None:
            return False

        self._slots[found_idx] = None
        self._size -= 1

        curr = found_idx
        while True:
            nxt = (curr + 1) % self._capacity
            nxt_slot = self._slots[nxt]
            if nxt_slot is None or nxt_slot.psl == 0:
                break
            self._slots[curr] = _RHEntry(
                key=nxt_slot.key,
                value=nxt_slot.value,
                psl=nxt_slot.psl - 1,
            )
            self._slots[nxt] = None
            curr = nxt

        return True

    def _rehash(self, new_capacity: int) -> None:
        old_slots = self._slots
        self._capacity = new_capacity
        self._slots = [None] * new_capacity
        self.metrics.rehashes += 1
        saved_ops = self.metrics.operations
        saved_probes = self.metrics.insert_probes
        saved_collisions = self.metrics.collisions
        self._size = 0

        for slot in old_slots:
            if slot is not None:
                self.put(slot.key, slot.value)

        self.metrics.operations = saved_ops
        self.metrics.insert_probes = saved_probes
        self.metrics.collisions = saved_collisions

    def psl_stats(self) -> dict[str, float]:
        """Return Probe Sequence Length distribution telemetry."""
        psls = [slot.psl for slot in self._slots if slot is not None]
        return {
            "capacity": float(self._capacity),
            "size": float(self._size),
            "load_factor": round(self.load_factor, 4),
            "max_psl": float(max(psls, default=0)),
            "avg_psl": round(sum(psls) / len(psls), 4) if psls else 0.0,
            "psl_variance": round(statistics.pvariance(psls), 4) if len(psls) > 1 else 0.0,
        }

    def __iter__(self) -> Iterator[tuple[K, V]]:
        for slot in self._slots:
            if slot is not None:
                yield (slot.key, slot.value)


@dataclass
class _CuckooEntry(Generic[K, V]):
    key: K
    value: V


class CuckooHashTable(HashTableBase[K, V]):
    """Two-table Cuckoo Hash Table guaranteeing O(1) worst-case lookup (<= 2 probes).

    Uses two independent salted hash functions across twin prime-sized tables.
    When an insertion kick loop exceeds the cycle threshold, tables rehash with a
    fresh salt and larger prime capacity.
    """

    def __init__(
        self,
        initial_capacity: int = 11,
        max_load_factor: float = 0.45,
        auto_resize: bool = True,
    ) -> None:
        per_table_cap = next_prime(max(5, initial_capacity))
        super().__init__(initial_capacity=per_table_cap * 2, max_load_factor=max_load_factor)
        self._table_cap = per_table_cap
        self._auto_resize = auto_resize
        self._salt = 0x517CC1B7
        self._table1: list[Optional[_CuckooEntry[K, V]]] = [None] * self._table_cap
        self._table2: list[Optional[_CuckooEntry[K, V]]] = [None] * self._table_cap

    def _h1(self, key: K) -> int:
        mixed = ((compute_raw_hash(key) ^ self._salt) * 2654435761) & 0xFFFFFFFF
        return mixed % self._table_cap

    def _h2(self, key: K) -> int:
        mixed = ((compute_raw_hash(key) ^ ((self._salt * 0x9E3779B9) & 0xFFFFFFFF)) * 2246822519) & 0xFFFFFFFF
        return mixed % self._table_cap

    def put(self, key: K, value: V) -> bool:
        """Insert or update key across twin tables. Return True if newly inserted."""
        self.metrics.operations += 1
        i1 = self._h1(key)
        e1 = self._table1[i1]
        if e1 is not None and e1.key == key:
            self.metrics.insert_probes += 1
            e1.value = value
            return False

        i2 = self._h2(key)
        e2 = self._table2[i2]
        if e2 is not None and e2.key == key:
            self.metrics.insert_probes += 1
            e2.value = value
            return False

        if self._auto_resize and (self._size + 1) / self._capacity > self._max_load_factor:
            self._rehash(next_prime(self._table_cap * 2), advance_salt=False)

        cur = _CuckooEntry(key=key, value=value)
        for _ in range(max(4, int(math.log2(self._table_cap) * 4) + 12)):
            idx1 = self._h1(cur.key)
            self.metrics.insert_probes += 1
            if self._table1[idx1] is None:
                self._table1[idx1] = cur
                self._size += 1
                return True
            self.metrics.collisions += 1
            cur, self._table1[idx1] = self._table1[idx1], cur  # type: ignore[assignment]

            idx2 = self._h2(cur.key)
            self.metrics.insert_probes += 1
            if self._table2[idx2] is None:
                self._table2[idx2] = cur
                self._size += 1
                return True
            self.metrics.collisions += 1
            cur, self._table2[idx2] = self._table2[idx2], cur  # type: ignore[assignment]

        # Cycle detected -> rehash with new salt and larger capacity (if auto_resize).
        if not self._auto_resize:
            raise OverflowError("CuckooHashTable cycle/capacity limit reached with auto_resize=False")
        self._rehash(next_prime(self._table_cap * 2), advance_salt=True)
        return self._insert_without_count(cur)

    def _insert_without_count(self, entry: _CuckooEntry[K, V], depth: int = 0) -> bool:
        if depth > 6:
            raise OverflowError("CuckooHashTable exceeded maximum rehash depth")
        cur = entry
        for _ in range(max(16, self._table_cap)):
            idx1 = self._h1(cur.key)
            if self._table1[idx1] is None:
                self._table1[idx1] = cur
                self._size += 1
                return True
            cur, self._table1[idx1] = self._table1[idx1], cur  # type: ignore[assignment]
            idx2 = self._h2(cur.key)
            if self._table2[idx2] is None:
                self._table2[idx2] = cur
                self._size += 1
                return True
            cur, self._table2[idx2] = self._table2[idx2], cur  # type: ignore[assignment]
        if not self._auto_resize:
            raise OverflowError("CuckooHashTable is Full")
        self._rehash(next_prime(self._table_cap * 2), advance_salt=True)
        return self._insert_without_count(cur, depth + 1)

    def get(self, key: K, default: Optional[V] = None) -> Optional[V]:
        """O(1) worst-case lookup checking at most two deterministic slots."""
        self.metrics.operations += 1
        self.metrics.search_probes += 1
        e1 = self._table1[self._h1(key)]
        if e1 is not None and e1.key == key:
            return e1.value

        self.metrics.search_probes += 1
        e2 = self._table2[self._h2(key)]
        if e2 is not None and e2.key == key:
            return e2.value
        return default

    def trace_get(self, key: K) -> tuple[Optional[V], list[int]]:
        """Return (value_or_none, [table1_idx, table2_idx_if_checked])."""
        self.metrics.operations += 1
        i1 = self._h1(key)
        self.metrics.search_probes += 1
        e1 = self._table1[i1]
        if e1 is not None and e1.key == key:
            return e1.value, [i1]
        i2 = self._h2(key)
        self.metrics.search_probes += 1
        e2 = self._table2[i2]
        if e2 is not None and e2.key == key:
            return e2.value, [i1, self._table_cap + i2]
        return None, [i1, self._table_cap + i2]

    def delete(self, key: K) -> bool:
        """Delete key in O(1) worst-case time."""
        self.metrics.operations += 1
        self.metrics.delete_probes += 1
        i1 = self._h1(key)
        e1 = self._table1[i1]
        if e1 is not None and e1.key == key:
            self._table1[i1] = None
            self._size -= 1
            return True

        self.metrics.delete_probes += 1
        i2 = self._h2(key)
        e2 = self._table2[i2]
        if e2 is not None and e2.key == key:
            self._table2[i2] = None
            self._size -= 1
            return True
        return False

    def _rehash(self, new_table_cap: int, advance_salt: bool) -> None:
        old_entries = [e for e in self._table1 if e is not None] + [
            e for e in self._table2 if e is not None
        ]
        self._table_cap = new_table_cap
        self._capacity = new_table_cap * 2
        if advance_salt:
            self._salt = (self._salt * 1664525 + 1013904223) & 0xFFFFFFFF
        self._table1 = [None] * new_table_cap
        self._table2 = [None] * new_table_cap
        self._size = 0
        self.metrics.rehashes += 1
        for entry in old_entries:
            self._insert_without_count(entry)

    def __iter__(self) -> Iterator[tuple[K, V]]:
        for e in self._table1:
            if e is not None:
                yield (e.key, e.value)
        for e in self._table2:
            if e is not None:
                yield (e.key, e.value)
