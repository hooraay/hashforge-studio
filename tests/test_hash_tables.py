"""Unit and differential tests for dsa_hashing."""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dsa_hashing import (  # noqa: E402
    ChainingHashTable,
    CuckooHashTable,
    Customer,
    CustomerLookupSystem,
    InventoryLookupSystem,
    LRUCache,
    OpenAddressingHashTable,
    ProbingStrategy,
    Product,
    RobinHoodHashTable,
    format_benchmark_report,
    run_collision_benchmark,
)


class TestChainingHashTable(unittest.TestCase):
    def test_upsert_and_no_duplicates(self) -> None:
        table: ChainingHashTable[int, str] = ChainingHashTable(
            initial_capacity=7, move_to_front=True
        )
        self.assertTrue(table.put(21, "Alice"))
        self.assertTrue(table.put(14, "Bob"))
        self.assertTrue(table.put(28, "Charlie"))
        self.assertFalse(table.put(14, "Bob Updated"))
        self.assertEqual(len(table), 3)
        self.assertEqual(table.get(14), "Bob Updated")
        self.assertTrue(table.delete(14))
        self.assertFalse(table.delete(14))
        self.assertIsNone(table.get(14))

    def test_resize_and_shrink_preserve_items(self) -> None:
        table: ChainingHashTable[int, int] = ChainingHashTable(initial_capacity=7)
        for i in range(100):
            table.put(i * 7, i)
        self.assertEqual(len(table), 100)
        self.assertGreater(table.metrics.rehashes, 0)
        for i in range(100):
            self.assertEqual(table.get(i * 7), i)
        for i in range(90):
            self.assertTrue(table.delete(i * 7))
        self.assertEqual(len(table), 10)
        for i in range(90, 100):
            self.assertEqual(table.get(i * 7), i)


class TestOpenAddressingAndAdvanced(unittest.TestCase):
    def test_tombstone_chain_integrity_all_strategies(self) -> None:
        for strategy in (
            ProbingStrategy.LINEAR,
            ProbingStrategy.QUADRATIC,
            ProbingStrategy.DOUBLE_HASHING,
        ):
            with self.subTest(strategy=strategy):
                table: OpenAddressingHashTable[int, str] = OpenAddressingHashTable(
                    initial_capacity=11, strategy=strategy, auto_resize=False
                )
                cap = table.capacity
                keys = [5 + i * cap for i in range(5)]
                for key in keys:
                    self.assertTrue(table.put(key, f"val-{key}"))

                self.assertTrue(table.delete(keys[1]))
                self.assertTrue(table.delete(keys[2]))
                self.assertIsNone(table.get(keys[1]))
                self.assertEqual(table.get(keys[3]), f"val-{keys[3]}")
                self.assertEqual(table.get(keys[4]), f"val-{keys[4]}")
                self.assertFalse(table.put(keys[4], "updated-4"))
                self.assertEqual(table.get(keys[4]), "updated-4")
                self.assertEqual(len(table), 3)

    def test_robin_hood_backward_shift_and_no_duplicates(self) -> None:
        rh: RobinHoodHashTable[int, str] = RobinHoodHashTable(
            initial_capacity=11, auto_resize=False
        )
        keys = [5 + i * 11 for i in range(6)]
        for k in keys:
            self.assertTrue(rh.put(k, f"v-{k}"))
        # Updating an existing key after displacements must not duplicate.
        self.assertFalse(rh.put(keys[3], "updated-3"))
        self.assertEqual(len(rh), 6)
        self.assertEqual(rh.get(keys[3]), "updated-3")
        self.assertTrue(rh.delete(keys[1]))
        self.assertTrue(rh.delete(keys[2]))
        self.assertEqual(len(rh), 4)
        self.assertEqual(rh.get(keys[3]), "updated-3")
        self.assertEqual(rh.get(keys[5]), f"v-{keys[5]}")

    def test_cuckoo_o1_lookup_bound_and_resize(self) -> None:
        ck: CuckooHashTable[int, int] = CuckooHashTable(initial_capacity=7)
        for i in range(150):
            self.assertTrue(ck.put(i * 13 + 3, i))
        self.assertEqual(len(ck), 150)
        for i in range(150):
            before = ck.metrics.search_probes
            val, trace = ck.trace_get(i * 13 + 3)
            self.assertEqual(val, i)
            self.assertLessEqual(len(trace), 2)
            self.assertLessEqual(ck.metrics.search_probes - before, 2)

    def test_lru_cache_eviction_and_promotion(self) -> None:
        cache: LRUCache[int, str] = LRUCache(max_size=3)
        self.assertIsNone(cache.put(1, "A"))
        self.assertIsNone(cache.put(2, "B"))
        self.assertIsNone(cache.put(3, "C"))
        self.assertEqual(cache.get(1), "A")  # promotes 1 to MRU; 2 becomes LRU
        self.assertEqual(cache.put(4, "D"), 2)  # evicts 2
        self.assertIsNone(cache.get(2))
        self.assertEqual([k for k, _ in cache.order()], [4, 1, 3])
        self.assertTrue(cache.invalidate(1))
        self.assertEqual([k for k, _ in cache.order()], [4, 3])
        # Verify None values do not break order() or get()
        cache.put(99, None)  # type: ignore[arg-type]
        self.assertIn((99, None), cache.order())

    def test_none_values_string_keys_and_cuckoo_fixed_overflow(self) -> None:
        tables = [
            ChainingHashTable[object, object](initial_capacity=7),
            OpenAddressingHashTable[object, object](initial_capacity=11, strategy=ProbingStrategy.LINEAR),
            OpenAddressingHashTable[object, object](initial_capacity=16, strategy=ProbingStrategy.QUADRATIC),
            OpenAddressingHashTable[object, object](initial_capacity=11, strategy=ProbingStrategy.DOUBLE_HASHING),
            RobinHoodHashTable[object, object](initial_capacity=11),
            CuckooHashTable[object, object](initial_capacity=11),
        ]
        for table in tables:
            with self.subTest(table=type(table).__name__):
                table.put("alpha", None)
                table.put(-42, "neg")
                table.put(0, "zero")
                self.assertIn("alpha", table)
                self.assertIn(-42, table)
                self.assertIn(0, table)
                self.assertNotIn("missing", table)
                self.assertIsNone(table.get("alpha", "fallback"))
                self.assertEqual(table.get(-42), "neg")
                self.assertEqual(table.get(0), "zero")

        fixed_ck: CuckooHashTable[int, int] = CuckooHashTable(initial_capacity=5, auto_resize=False)
        with self.assertRaises(OverflowError):
            for i in range(50):
                fixed_ck.put(i, i)

    def test_differential_against_python_dict_all_tables(self) -> None:
        rng = random.Random(2026)
        tables = [
            ChainingHashTable[int, int](initial_capacity=7, move_to_front=True),
            OpenAddressingHashTable[int, int](
                initial_capacity=11, strategy=ProbingStrategy.LINEAR
            ),
            OpenAddressingHashTable[int, int](
                initial_capacity=16, strategy=ProbingStrategy.QUADRATIC
            ),
            OpenAddressingHashTable[int, int](
                initial_capacity=11, strategy=ProbingStrategy.DOUBLE_HASHING
            ),
            RobinHoodHashTable[int, int](initial_capacity=11),
            CuckooHashTable[int, int](initial_capacity=11),
        ]
        for table in tables:
            with self.subTest(table=type(table).__name__):
                reference: dict[int, int] = {}
                for step in range(450):
                    key = rng.randint(0, 120)
                    op = rng.choice(["put", "put", "get", "delete"])
                    if op == "put":
                        val = step * 10 + rng.randint(0, 9)
                        expected_new = key not in reference
                        reference[key] = val
                        self.assertEqual(table.put(key, val), expected_new)
                    elif op == "get":
                        self.assertEqual(table.get(key), reference.get(key))
                    else:
                        expected_del = key in reference
                        reference.pop(key, None)
                        self.assertEqual(table.delete(key), expected_del)
                    self.assertEqual(len(table), len(reference))
                self.assertEqual(dict(table), reference)


class TestDomainSystemsAndBenchmark(unittest.TestCase):
    def test_customer_and_inventory_systems(self) -> None:
        customers = CustomerLookupSystem()
        customers.register_customer(
            Customer(customer_id=21, name="Hoor Munir", email="hoormunirkhan02@gmail.com")
        )
        updated = customers.record_purchase(21, 1800.0)
        self.assertEqual(updated.tier, "Gold")
        self.assertEqual(customers.find_customer(21), updated)

        inventory = InventoryLookupSystem(strategy=ProbingStrategy.DOUBLE_HASHING)
        inventory.add_or_update_product(
            Product(sku=35, name="Mechanical Keyboard", category="Peripherals", stock=10, unit_price=85.0)
        )
        adjusted = inventory.adjust_stock(35, -3)
        self.assertEqual(adjusted.stock, 7)
        with self.assertRaises(ValueError):
            inventory.adjust_stock(35, -20)

    def test_benchmark_runs_cleanly(self) -> None:
        rows = run_collision_benchmark(sample_size=150, seed=7)
        self.assertEqual(len(rows), 18)
        report = format_benchmark_report(rows)
        self.assertIn("Robin Hood", report)
        self.assertIn("Cuckoo Hashing", report)
        self.assertIn("Clustered Burst", report)


if __name__ == "__main__":
    unittest.main()
