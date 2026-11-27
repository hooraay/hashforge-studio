"""Tests for the Vercel Python API endpoints and static frontend."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from api.index import PUBLIC_DIR, dispatch_api  # noqa: E402


class TestVercelApi(unittest.TestCase):
    def test_health_endpoint(self) -> None:
        status, body = dispatch_api("GET", "/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(body["status"], "ok")

    def test_exercise1_endpoint(self) -> None:
        payload = json.dumps(
            {
                "customers": [
                    {"customer_id": 21, "name": "Ayesha", "email": "a@example.com"},
                    {"customer_id": 14, "name": "Bilal", "email": "b@example.com"},
                ],
                "purchase": {"customer_id": 21, "amount": 2000},
                "search_id": 21,
                "delete_id": 14,
            }
        ).encode("utf-8")
        status, body = dispatch_api("POST", "/api/exercise1", payload)
        self.assertEqual(status, 200)
        self.assertEqual(body["search_result"]["tier"], "Gold")
        self.assertEqual(body["bucket_stats"]["size"], 1.0)

    def test_exercise2_tombstone_endpoint(self) -> None:
        payload = json.dumps(
            {
                "strategy": "double_hashing",
                "products": [
                    {"sku": 15, "name": "Hub", "stock": 5, "unit_price": 10.0},
                    {"sku": 25, "name": "SSD", "stock": 8, "unit_price": 80.0},
                ],
                "discontinue_sku": 15,
                "lookup_sku": 25,
            }
        ).encode("utf-8")
        status, body = dispatch_api("POST", "/api/exercise2", payload)
        self.assertEqual(status, 200)
        self.assertEqual(body["lookup_result"]["sku"], 25)
        self.assertEqual(body["cluster_stats"]["tombstones"], 1.0)
        self.assertTrue(any(slot["state"] == "tombstone" for slot in body["slots"]))

    def test_exercise3_endpoint_and_validation(self) -> None:
        status, body = dispatch_api(
            "POST", "/api/exercise3", json.dumps({"sample_size": 100, "seed": 7}).encode("utf-8")
        )
        self.assertEqual(status, 200)
        self.assertEqual(len(body["rows"]), 8)

        bad_status, _ = dispatch_api("POST", "/api/unknown", b"{}")
        self.assertEqual(bad_status, 404)

        method_status, _ = dispatch_api("GET", "/api/exercise1")
        self.assertEqual(method_status, 405)

    def test_public_frontend_exists(self) -> None:
        index_html = PUBLIC_DIR / "index.html"
        self.assertTrue(index_html.is_file())
        text = index_html.read_text(encoding="utf-8")
        self.assertIn("/api/exercise1", text)
        self.assertIn("/api/exercise2", text)
        self.assertIn("/api/exercise3", text)


if __name__ == "__main__":
    unittest.main()
