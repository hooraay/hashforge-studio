"""Unit and differential tests for dsa_hashing."""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dsa_hashing import (  # noqa: E402
    ChainingHashTable,
    Customer,
    CustomerLookupSystem,
    InventoryLookupSystem,
    OpenAddressingHashTable,
    ProbingStrategy,
    Product,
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


class TestOpenAddressingHashTable(unittest.TestCase):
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

                # Delete middle keys in the collision chain and verify later keys remain reachable.
                self.assertTrue(table.delete(keys[1]))
                self.assertTrue(table.delete(keys[2]))
                self.assertIsNone(table.get(keys[1]))
                self.assertEqual(table.get(keys[3]), f"val-{keys[3]}")
                self.assertEqual(table.get(keys[4]), f"val-{keys[4]}")

                # Re-insert a key that already exists later in the chain: must update, not duplicate.
                self.assertFalse(table.put(keys[4], "updated-4"))
                self.assertEqual(table.get(keys[4]), "updated-4")
                self.assertEqual(len(table), 3)

    def test_differential_against_python_dict(self) -> None:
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
        ]
        for table in tables:
            reference: dict[int, int] = {}
            for step in range(400):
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
        self.assertEqual(len(rows), 8)
        report = format_benchmark_report(rows)
        self.assertIn("Double Hashing", report)
        self.assertIn("Adversarial Stride", report)


if __name__ == "__main__":
    unittest.main()
