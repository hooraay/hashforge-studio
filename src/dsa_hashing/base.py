"""Core abstractions, hash utilities, metrics, and domain models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Generic, Iterator, Optional, TypeVar

K = TypeVar("K")
V = TypeVar("V")


class ProbingStrategy(str, Enum):
    """Collision resolution strategies for open addressing."""

    LINEAR = "linear"
    QUADRATIC = "quadratic"
    DOUBLE_HASHING = "double_hashing"


@dataclass(frozen=True)
class Customer:
    """Represents a customer record stored in the Customer Lookup System."""

    customer_id: int
    name: str
    email: str
    tier: str = "Standard"
    total_spent: float = 0.0


@dataclass(frozen=True)
class Product:
    """Represents an inventory item stored in the Inventory Lookup System."""

    sku: int
    name: str
    category: str
    stock: int
    unit_price: float


@dataclass
class HashMetrics:
    """Runtime instrumentation counters for hash table operations."""

    collisions: int = 0
    insert_probes: int = 0
    search_probes: int = 0
    delete_probes: int = 0
    rehashes: int = 0
    operations: int = 0


def is_prime(n: int) -> bool:
    """Return True if integer n is prime."""
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    factor = 5
    while factor * factor <= n:
        if n % factor == 0 or n % (factor + 2) == 0:
            return False
        factor += 6
    return True


def next_prime(n: int) -> int:
    """Return the smallest prime integer >= max(2, n)."""
    candidate = max(2, n)
    if candidate == 2:
        return 2
    if candidate % 2 == 0:
        candidate += 1
    while not is_prime(candidate):
        candidate += 2
    return candidate


def prev_prime(n: int) -> int:
    """Return the largest prime integer strictly less than n (or 1 if n <= 2)."""
    for candidate in range(n - 1, 1, -1):
        if is_prime(candidate):
            return candidate
    return 1


def next_power_of_two(n: int) -> int:
    """Return the smallest power of two >= max(2, n)."""
    value = 2
    while value < n:
        value <<= 1
    return value


def compute_raw_hash(key: object) -> int:
    """Compute a deterministic non-negative integer hash for int or general keys.

    Integer keys preserve their exact numeric value (using absolute value for
    negatives with a distinct bit mix) so modular properties in DSA collision
    demonstrations remain transparent and reproducible across Python runs.
    """
    if isinstance(key, bool):
        return int(key)
    if isinstance(key, int):
        return key if key >= 0 else ((-key) * 2654435761) ^ 0x9E3779B9
    if isinstance(key, str):
        # Polynomial rolling hash (base 131) for deterministic cross-session behavior.
        acc = 0
        for ch in key:
            acc = (acc * 131 + ord(ch)) & 0x7FFFFFFF
        return acc
    return abs(hash(key))


_MISSING = object()


class HashTableBase(ABC, Generic[K, V]):
    """Abstract base class defining the common hash table interface."""

    def __init__(self, initial_capacity: int, max_load_factor: float) -> None:
        if initial_capacity < 2:
            raise ValueError("initial_capacity must be at least 2")
        if not (0.0 < max_load_factor <= 1.0 or self._allows_load_above_one()):
            raise ValueError("max_load_factor must be in (0, 1] for open addressing")
        if max_load_factor <= 0.0:
            raise ValueError("max_load_factor must be positive")
        self._capacity = initial_capacity
        self._max_load_factor = max_load_factor
        self._size = 0
        self.metrics = HashMetrics()

    def _allows_load_above_one(self) -> bool:
        return False

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def load_factor(self) -> float:
        return self._size / self._capacity

    def __len__(self) -> int:
        return self._size

    def __contains__(self, key: object) -> bool:
        return self.get(key, _MISSING) is not _MISSING  # type: ignore[arg-type]

    @abstractmethod
    def put(self, key: K, value: V) -> bool:
        """Insert or update key with value. Return True if newly inserted."""

    @abstractmethod
    def get(self, key: K, default: Optional[V] = None) -> Optional[V]:
        """Return the value associated with key, or default if not found."""

    @abstractmethod
    def delete(self, key: K) -> bool:
        """Remove key if present. Return True if removed, else False."""

    @abstractmethod
    def __iter__(self) -> Iterator[tuple[K, V]]:
        """Yield all (key, value) pairs currently stored."""
