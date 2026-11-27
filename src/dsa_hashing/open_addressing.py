"""Open Addressing hash table and Inventory Lookup System (Exercise 2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, Iterator, Optional, TypeVar, Union

from .base import (
    HashTableBase,
    ProbingStrategy,
    Product,
    compute_raw_hash,
    next_power_of_two,
    next_prime,
    prev_prime,
)

K = TypeVar("K")
V = TypeVar("V")


class _TombstoneType:
    """Sentinel representing a deleted slot that preserves probe chains."""

    def __repr__(self) -> str:
        return "<TOMBSTONE>"


_TOMBSTONE = _TombstoneType()


@dataclass
class _Entry(Generic[K, V]):
    """Active entry inside an open addressing slot."""

    key: K
    value: V


Slot = Union[None, _TombstoneType, _Entry[K, V]]


class OpenAddressingHashTable(HashTableBase[K, V]):
    """Hash table using Open Addressing with Linear, Quadratic, or Double Hashing.

    Guarantees full-table probe coverage for every strategy:
    - LINEAR & DOUBLE_HASHING use prime capacities.
    - QUADRATIC uses power-of-two capacities with triangular probing i*(i+1)//2.
    """

    def __init__(
        self,
        initial_capacity: int = 11,
        max_load_factor: float = 0.65,
        strategy: ProbingStrategy = ProbingStrategy.LINEAR,
        auto_resize: bool = True,
    ) -> None:
        capacity = self._align_capacity(initial_capacity, strategy, auto_resize)
        super().__init__(initial_capacity=capacity, max_load_factor=max_load_factor)
        self._strategy = strategy
        self._auto_resize = auto_resize
        self._tombstones = 0
        self._secondary_prime = prev_prime(self._capacity)
        self._slots: list[Slot[K, V]] = [None] * self._capacity

    @staticmethod
    def _align_capacity(
        capacity: int, strategy: ProbingStrategy, auto_resize: bool
    ) -> int:
        if not auto_resize:
            return capacity
        if strategy == ProbingStrategy.QUADRATIC:
            return next_power_of_two(capacity)
        return next_prime(capacity)

    @property
    def strategy(self) -> ProbingStrategy:
        return self._strategy

    @property
    def tombstone_count(self) -> int:
        return self._tombstones

    @property
    def effective_load_factor(self) -> float:
        """Fraction of slots occupied by either live entries or tombstones."""
        return (self._size + self._tombstones) / self._capacity

    def _probe_index(self, raw_hash: int, step: int, capacity: int) -> int:
        h1 = raw_hash % capacity
        if self._strategy == ProbingStrategy.LINEAR:
            return (h1 + step) % capacity
        if self._strategy == ProbingStrategy.QUADRATIC:
            # Triangular numbers visit every slot when capacity is a power of 2.
            return (h1 + (step * (step + 1)) // 2) % capacity
        # DOUBLE_HASHING: secondary prime R < capacity guarantees gcd(h2, capacity) == 1.
        secondary_prime = (
            self._secondary_prime if capacity == self._capacity else prev_prime(capacity)
        )
        h2 = secondary_prime - (raw_hash % secondary_prime)
        return (h1 + step * h2) % capacity

    def _needs_rehash_before_insert(self) -> bool:
        if not self._auto_resize:
            return False
        projected_effective = (self._size + self._tombstones + 1) / self._capacity
        return projected_effective > self._max_load_factor

    def _target_rehash_capacity(self) -> int:
        # If tombstones caused the trigger while live load is low, compact in place.
        if self._size / self._capacity < self._max_load_factor * 0.75:
            return self._capacity
        if self._strategy == ProbingStrategy.QUADRATIC:
            return self._capacity * 2
        return next_prime(self._capacity * 2)

    def put(self, key: K, value: V) -> bool:
        """Insert or update key with value. Return True if newly inserted."""
        if self._needs_rehash_before_insert():
            self._rehash(self._target_rehash_capacity())

        self.metrics.operations += 1
        raw_hash = compute_raw_hash(key)
        first_tombstone: Optional[int] = None

        for step in range(self._capacity):
            self.metrics.insert_probes += 1
            idx = self._probe_index(raw_hash, step, self._capacity)
            slot = self._slots[idx]

            if slot is None:
                target = first_tombstone if first_tombstone is not None else idx
                if first_tombstone is not None:
                    self._tombstones -= 1
                if step > 0:
                    self.metrics.collisions += 1
                self._slots[target] = _Entry(key=key, value=value)
                self._size += 1
                return True

            if isinstance(slot, _TombstoneType):
                if first_tombstone is None:
                    first_tombstone = idx
                continue

            if slot.key == key:
                slot.value = value
                return False

        # Fallback if auto_resize=False and tombstones filled the rest of the table.
        if first_tombstone is not None:
            self._tombstones -= 1
            self.metrics.collisions += 1
            self._slots[first_tombstone] = _Entry(key=key, value=value)
            self._size += 1
            return True

        raise OverflowError("Hash Table is Full")

    def get(self, key: K, default: Optional[V] = None) -> Optional[V]:
        """Search for key along its probe sequence."""
        self.metrics.operations += 1
        raw_hash = compute_raw_hash(key)

        for step in range(self._capacity):
            self.metrics.search_probes += 1
            idx = self._probe_index(raw_hash, step, self._capacity)
            slot = self._slots[idx]

            if slot is None:
                return default
            if isinstance(slot, _TombstoneType):
                continue
            if slot.key == key:
                return slot.value
        return default

    def trace_get(self, key: K) -> tuple[Optional[V], list[int]]:
        """Search for key and return (value_or_none, list_of_probed_slot_indices)."""
        self.metrics.operations += 1
        raw_hash = compute_raw_hash(key)
        trace: list[int] = []

        for step in range(self._capacity):
            self.metrics.search_probes += 1
            idx = self._probe_index(raw_hash, step, self._capacity)
            trace.append(idx)
            slot = self._slots[idx]

            if slot is None:
                return None, trace
            if isinstance(slot, _TombstoneType):
                continue
            if slot.key == key:
                return slot.value, trace
        return None, trace

    def delete(self, key: K) -> bool:
        """Mark key as deleted using a tombstone sentinel. Return True if removed."""
        self.metrics.operations += 1
        raw_hash = compute_raw_hash(key)

        for step in range(self._capacity):
            self.metrics.delete_probes += 1
            idx = self._probe_index(raw_hash, step, self._capacity)
            slot = self._slots[idx]

            if slot is None:
                return False
            if isinstance(slot, _TombstoneType):
                continue
            if slot.key == key:
                self._slots[idx] = _TOMBSTONE
                self._size -= 1
                self._tombstones += 1
                if (
                    self._auto_resize
                    and self._tombstones > self._capacity * 0.25
                ):
                    self._rehash(self._target_rehash_capacity())
                return True
        return False

    def _rehash(self, new_capacity: int) -> None:
        """Reallocate slots to new_capacity and purge all tombstones."""
        old_slots = self._slots
        self._capacity = new_capacity
        self._secondary_prime = prev_prime(new_capacity)
        self._slots = [None] * new_capacity
        self._tombstones = 0
        self.metrics.rehashes += 1

        for slot in old_slots:
            if isinstance(slot, _Entry):
                raw_hash = compute_raw_hash(slot.key)
                for step in range(new_capacity):
                    idx = self._probe_index(raw_hash, step, new_capacity)
                    if self._slots[idx] is None:
                        self._slots[idx] = slot
                        break

    def cluster_stats(self) -> dict[str, float]:
        """Compute contiguous occupied run lengths to measure primary clustering."""
        runs: list[int] = []
        current = 0
        for slot in self._slots:
            if slot is not None:
                current += 1
            elif current > 0:
                runs.append(current)
                current = 0
        if current > 0:
            runs.append(current)
            # Merge wrap-around cluster if both ends are occupied and not all full.
            if len(runs) > 1 and self._slots[0] is not None and self._slots[-1] is not None:
                runs[0] += runs.pop()

        return {
            "capacity": float(self._capacity),
            "size": float(self._size),
            "tombstones": float(self._tombstones),
            "load_factor": round(self.load_factor, 4),
            "cluster_count": float(len(runs)),
            "max_cluster_length": float(max(runs, default=0)),
            "avg_cluster_length": round(sum(runs) / len(runs), 4) if runs else 0.0,
        }

    def format_table(self) -> str:
        """Return a readable index-by-index representation of the slot array."""
        lines = []
        for idx, slot in enumerate(self._slots):
            if slot is None:
                display = "None"
            elif isinstance(slot, _TombstoneType):
                display = "<TOMBSTONE>"
            else:
                display = f"{slot.key}: {slot.value}"
            lines.append(f"{idx:>2} : {display}")
        return "\n".join(lines)

    def __iter__(self) -> Iterator[tuple[K, V]]:
        for slot in self._slots:
            if isinstance(slot, _Entry):
                yield (slot.key, slot.value)


class InventoryLookupSystem:
    """High-level Inventory Lookup System backed by OpenAddressingHashTable."""

    def __init__(
        self,
        initial_capacity: int = 11,
        strategy: ProbingStrategy = ProbingStrategy.DOUBLE_HASHING,
    ) -> None:
        self._table: OpenAddressingHashTable[int, Product] = OpenAddressingHashTable(
            initial_capacity=initial_capacity,
            max_load_factor=0.65,
            strategy=strategy,
            auto_resize=True,
        )

    @property
    def table(self) -> OpenAddressingHashTable[int, Product]:
        return self._table

    def add_or_update_product(self, product: Product) -> bool:
        """Insert a new product or replace an existing SKU record."""
        return self._table.put(product.sku, product)

    def lookup_product(self, sku: int) -> Optional[Product]:
        """Look up a Product by SKU."""
        return self._table.get(sku)

    def discontinue_product(self, sku: int) -> bool:
        """Remove a discontinued product using tombstone-safe deletion."""
        return self._table.delete(sku)

    def adjust_stock(self, sku: int, delta: int) -> Product:
        """Adjust stock level for an existing SKU, preventing negative stock."""
        product = self.lookup_product(sku)
        if product is None:
            raise KeyError(f"Product SKU {sku} not found")
        new_stock = product.stock + delta
        if new_stock < 0:
            raise ValueError(
                f"Insufficient stock for SKU {sku}: available={product.stock}, delta={delta}"
            )
        updated = Product(
            sku=product.sku,
            name=product.name,
            category=product.category,
            stock=new_stock,
            unit_price=product.unit_price,
        )
        self._table.put(sku, updated)
        return updated
