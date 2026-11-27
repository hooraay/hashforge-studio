"""Separate Chaining hash table and Customer Lookup System (Exercise 1)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, Iterator, Optional, TypeVar

from .base import (
    Customer,
    HashTableBase,
    compute_raw_hash,
    next_prime,
)

K = TypeVar("K")
V = TypeVar("V")


@dataclass
class _ChainNode(Generic[K, V]):
    """Entry stored inside a bucket chain."""

    key: K
    value: V


class ChainingHashTable(HashTableBase[K, V]):
    """Hash table using Separate Chaining with dynamic prime resizing.

    Supports arbitrary hashable keys, upsert semantics (no duplicate keys),
    optional move-to-front self-organization on lookup, and bucket analytics.
    """

    def __init__(
        self,
        initial_capacity: int = 7,
        max_load_factor: float = 0.75,
        auto_resize: bool = True,
        move_to_front: bool = False,
    ) -> None:
        capacity = next_prime(initial_capacity) if auto_resize else initial_capacity
        super().__init__(initial_capacity=capacity, max_load_factor=max_load_factor)
        self._auto_resize = auto_resize
        self._move_to_front = move_to_front
        self._buckets: list[list[_ChainNode[K, V]]] = [[] for _ in range(self._capacity)]

    def _allows_load_above_one(self) -> bool:
        return True

    def _bucket_index(self, key: K, capacity: Optional[int] = None) -> int:
        cap = capacity if capacity is not None else self._capacity
        return compute_raw_hash(key) % cap

    def put(self, key: K, value: V) -> bool:
        """Insert or update (key, value). Returns True if a new key was added."""
        if self._auto_resize and (self._size + 1) / self._capacity > self._max_load_factor:
            self._rehash(next_prime(self._capacity * 2))

        self.metrics.operations += 1
        index = self._bucket_index(key)
        bucket = self._buckets[index]

        for pos, node in enumerate(bucket):
            self.metrics.insert_probes += 1
            if node.key == key:
                node.value = value
                return False

        if bucket:
            self.metrics.collisions += 1
        self.metrics.insert_probes += 1
        bucket.append(_ChainNode(key=key, value=value))
        self._size += 1
        return True

    def get(self, key: K, default: Optional[V] = None) -> Optional[V]:
        """Look up key and return its value or default."""
        self.metrics.operations += 1
        index = self._bucket_index(key)
        bucket = self._buckets[index]

        for pos, node in enumerate(bucket):
            self.metrics.search_probes += 1
            if node.key == key:
                if self._move_to_front and pos > 0:
                    bucket.insert(0, bucket.pop(pos))
                return node.value
        if not bucket:
            self.metrics.search_probes += 1
        return default

    def delete(self, key: K) -> bool:
        """Delete key from its bucket if present. Returns True if removed."""
        self.metrics.operations += 1
        index = self._bucket_index(key)
        bucket = self._buckets[index]

        for pos, node in enumerate(bucket):
            self.metrics.delete_probes += 1
            if node.key == key:
                bucket.pop(pos)
                self._size -= 1
                if (
                    self._auto_resize
                    and self._capacity > 7
                    and self.load_factor < self._max_load_factor * 0.25
                ):
                    self._rehash(next_prime(max(7, self._capacity // 2)))
                return True
        if not bucket:
            self.metrics.delete_probes += 1
        return False

    def _rehash(self, new_capacity: int) -> None:
        """Resize the table to new_capacity and redistribute all entries."""
        old_buckets = self._buckets
        self._capacity = new_capacity
        self._buckets = [[] for _ in range(new_capacity)]
        self.metrics.rehashes += 1

        for bucket in old_buckets:
            for node in bucket:
                idx = self._bucket_index(node.key, new_capacity)
                self._buckets[idx].append(node)

    def bucket_stats(self) -> dict[str, float]:
        """Return distribution diagnostics for all buckets."""
        lengths = [len(bucket) for bucket in self._buckets]
        non_empty = [length for length in lengths if length > 0]
        return {
            "capacity": float(self._capacity),
            "size": float(self._size),
            "load_factor": round(self.load_factor, 4),
            "empty_buckets": float(lengths.count(0)),
            "max_chain_length": float(max(lengths, default=0)),
            "avg_non_empty_chain": round(
                sum(non_empty) / len(non_empty), 4
            )
            if non_empty
            else 0.0,
        }

    def format_table(self) -> str:
        """Return a readable string representation of all buckets."""
        lines = []
        for idx, bucket in enumerate(self._buckets):
            items = ", ".join(f"{node.key}: {node.value}" for node in bucket)
            lines.append(f"{idx:>2} : [{items}]")
        return "\n".join(lines)

    def __iter__(self) -> Iterator[tuple[K, V]]:
        for bucket in self._buckets:
            for node in bucket:
                yield (node.key, node.value)


class CustomerLookupSystem:
    """High-level Customer Lookup System backed by ChainingHashTable."""

    def __init__(self, initial_capacity: int = 7, move_to_front: bool = True) -> None:
        self._table: ChainingHashTable[int, Customer] = ChainingHashTable(
            initial_capacity=initial_capacity,
            max_load_factor=0.75,
            auto_resize=True,
            move_to_front=move_to_front,
        )

    @property
    def table(self) -> ChainingHashTable[int, Customer]:
        return self._table

    def register_customer(self, customer: Customer) -> bool:
        """Insert a new customer or update an existing record by customer_id."""
        return self._table.put(customer.customer_id, customer)

    def find_customer(self, customer_id: int) -> Optional[Customer]:
        """Return Customer record by customer_id, or None if missing."""
        return self._table.get(customer_id)

    def remove_customer(self, customer_id: int) -> bool:
        """Delete a customer by customer_id."""
        return self._table.delete(customer_id)

    def record_purchase(self, customer_id: int, amount: float) -> Customer:
        """Increment a customer's total_spent and upgrade tier automatically."""
        if amount < 0:
            raise ValueError("Purchase amount cannot be negative")
        existing = self.find_customer(customer_id)
        if existing is None:
            raise KeyError(f"Customer {customer_id} not found")

        updated_spend = round(existing.total_spent + amount, 2)
        new_tier = (
            "Platinum"
            if updated_spend >= 5000
            else "Gold"
            if updated_spend >= 1500
            else "Silver"
            if updated_spend >= 500
            else "Standard"
        )
        updated = Customer(
            customer_id=existing.customer_id,
            name=existing.name,
            email=existing.email,
            tier=new_tier,
            total_spent=updated_spend,
        )
        self._table.put(customer_id, updated)
        return updated
