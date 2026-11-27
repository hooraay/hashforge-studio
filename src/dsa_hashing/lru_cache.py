"""O(1) LRU Cache built on ChainingHashTable and a custom Doubly Linked List."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, Optional, TypeVar

from .chaining import ChainingHashTable

K = TypeVar("K")
V = TypeVar("V")


@dataclass
class _DLLNode(Generic[K, V]):
    """Doubly-linked-list node for O(1) LRU Cache ordering."""

    key: Optional[K] = None
    value: Optional[V] = None
    prev: Optional["_DLLNode[K, V]"] = None
    next: Optional["_DLLNode[K, V]"] = None


class LRUCache(Generic[K, V]):
    """O(1) Least Recently Used cache backed by ChainingHashTable + Doubly Linked List."""

    def __init__(self, max_size: int = 4) -> None:
        if max_size < 1:
            raise ValueError("max_size must be at least 1")
        self._max_size = max_size
        self._index: ChainingHashTable[K, _DLLNode[K, V]] = ChainingHashTable(
            initial_capacity=max(7, max_size * 2)
        )
        self._head: _DLLNode[K, V] = _DLLNode()
        self._tail: _DLLNode[K, V] = _DLLNode()
        self._head.next = self._tail
        self._tail.prev = self._head
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def __len__(self) -> int:
        return len(self._index)

    def _unlink(self, node: _DLLNode[K, V]) -> None:
        assert node.prev is not None and node.next is not None
        node.prev.next = node.next
        node.next.prev = node.prev

    def _push_front(self, node: _DLLNode[K, V]) -> None:
        first = self._head.next
        assert first is not None
        node.prev = self._head
        node.next = first
        self._head.next = node
        first.prev = node

    def get(self, key: K) -> Optional[V]:
        """Return cached value and promote to Most Recently Used in O(1)."""
        node = self._index.get(key)
        if node is None:
            self.misses += 1
            return None
        self.hits += 1
        self._unlink(node)
        self._push_front(node)
        return node.value

    def put(self, key: K, value: V) -> Optional[K]:
        """Insert or update cache entry; returns evicted key if capacity exceeded."""
        existing = self._index.get(key)
        if existing is not None:
            existing.value = value
            self._unlink(existing)
            self._push_front(existing)
            return None

        evicted_key: Optional[K] = None
        if len(self._index) >= self._max_size:
            lru = self._tail.prev
            assert lru is not None and lru is not self._head and lru.key is not None
            evicted_key = lru.key
            self._unlink(lru)
            self._index.delete(lru.key)
            self.evictions += 1

        node = _DLLNode(key=key, value=value)
        self._push_front(node)
        self._index.put(key, node)
        return evicted_key

    def invalidate(self, key: K) -> bool:
        """Remove key from cache if present."""
        node = self._index.get(key)
        if node is None:
            return False
        self._unlink(node)
        self._index.delete(key)
        return True

    def order(self) -> list[tuple[K, V]]:
        """Return cached entries ordered from Most Recently Used to Least Recently Used."""
        items: list[tuple[K, V]] = []
        curr = self._head.next
        while curr is not None and curr is not self._tail:
            assert curr.key is not None and curr.value is not None
            items.append((curr.key, curr.value))
            curr = curr.next
        return items

    def stats(self) -> dict[str, float]:
        total = self.hits + self.misses
        return {
            "size": float(len(self._index)),
            "capacity": float(self._max_size),
            "hits": float(self.hits),
            "misses": float(self.misses),
            "evictions": float(self.evictions),
            "hit_rate": round(self.hits / total, 4) if total else 0.0,
        }
