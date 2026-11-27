"""Vercel Python Serverless API and local dev server for DSA Hash Tables."""

from __future__ import annotations

import json
import mimetypes
import sys
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
PUBLIC_DIR = REPO_ROOT / "public"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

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
from dsa_hashing.open_addressing import _TombstoneType  # noqa: E402


def _handle_exercise1(payload: dict[str, Any]) -> dict[str, Any]:
    capacity = int(payload.get("initial_capacity", 7))
    capacity = max(2, min(capacity, 97))
    move_to_front = bool(payload.get("move_to_front", True))
    cms = CustomerLookupSystem(initial_capacity=capacity, move_to_front=move_to_front)

    for raw in payload.get("customers", []):
        cms.register_customer(
            Customer(
                customer_id=int(raw["customer_id"]),
                name=str(raw["name"]),
                email=str(raw.get("email", "")),
                tier=str(raw.get("tier", "Standard")),
                total_spent=float(raw.get("total_spent", 0.0)),
            )
        )

    events: list[str] = []
    purchase = payload.get("purchase")
    if isinstance(purchase, dict) and purchase.get("customer_id") is not None:
        cid = int(purchase["customer_id"])
        amt = float(purchase["amount"])
        updated = cms.record_purchase(cid, amt)
        events.append(f"Recorded purchase ${amt:.2f} for #{cid} -> tier {updated.tier}")

    search_result = None
    if payload.get("search_id") is not None:
        sid = int(payload["search_id"])
        found = cms.find_customer(sid)
        search_result = asdict(found) if found is not None else None
        events.append(f"Search #{sid}: {'FOUND' if found else 'NOT FOUND'}")

    if payload.get("delete_id") is not None:
        did = int(payload["delete_id"])
        removed = cms.remove_customer(did)
        events.append(f"Delete #{did}: {'DELETED' if removed else 'NOT FOUND'}")

    buckets = [
        [
            {"key": node.key, "value": asdict(node.value)}
            for node in bucket
        ]
        for bucket in cms.table._buckets  # noqa: SLF001
    ]
    return {
        "events": events,
        "search_result": search_result,
        "bucket_stats": cms.table.bucket_stats(),
        "metrics": asdict(cms.table.metrics),
        "buckets": buckets,
    }


def _handle_exercise2(payload: dict[str, Any]) -> dict[str, Any]:
    strategy_raw = str(payload.get("strategy", ProbingStrategy.DOUBLE_HASHING.value))
    strategy = ProbingStrategy(strategy_raw)
    capacity = int(payload.get("initial_capacity", 11))
    capacity = max(2, min(capacity, 128))
    inv = InventoryLookupSystem(initial_capacity=capacity, strategy=strategy)

    for raw in payload.get("products", []):
        inv.add_or_update_product(
            Product(
                sku=int(raw["sku"]),
                name=str(raw["name"]),
                category=str(raw.get("category", "General")),
                stock=int(raw.get("stock", 0)),
                unit_price=float(raw.get("unit_price", 0.0)),
            )
        )

    events: list[str] = []
    if payload.get("discontinue_sku") is not None:
        dsku = int(payload["discontinue_sku"])
        removed = inv.discontinue_product(dsku)
        events.append(f"Discontinue SKU #{dsku}: {'TOMBSTONED' if removed else 'NOT FOUND'}")

    adjust = payload.get("adjust_stock")
    if isinstance(adjust, dict) and adjust.get("sku") is not None:
        asku = int(adjust["sku"])
        delta = int(adjust["delta"])
        updated = inv.adjust_stock(asku, delta)
        events.append(f"Adjusted SKU #{asku} by {delta:+d} -> stock {updated.stock}")

    lookup_result = None
    if payload.get("lookup_sku") is not None:
        lsku = int(payload["lookup_sku"])
        found = inv.lookup_product(lsku)
        lookup_result = asdict(found) if found is not None else None
        events.append(f"Lookup SKU #{lsku}: {'FOUND' if found else 'NOT FOUND'}")

    slots = []
    for idx, slot in enumerate(inv.table._slots):  # noqa: SLF001
        if slot is None:
            slots.append({"index": idx, "state": "empty", "entry": None})
        elif isinstance(slot, _TombstoneType):
            slots.append({"index": idx, "state": "tombstone", "entry": None})
        else:
            slots.append(
                {
                    "index": idx,
                    "state": "occupied",
                    "key": slot.key,
                    "entry": asdict(slot.value),
                }
            )

    return {
        "strategy": strategy.value,
        "events": events,
        "lookup_result": lookup_result,
        "cluster_stats": inv.table.cluster_stats(),
        "metrics": asdict(inv.table.metrics),
        "slots": slots,
    }


def _handle_exercise3(payload: dict[str, Any]) -> dict[str, Any]:
    sample_size = int(payload.get("sample_size", 500))
    sample_size = max(50, min(sample_size, 2500))
    seed = int(payload.get("seed", 42))
    rows = run_collision_benchmark(sample_size=sample_size, seed=seed)
    return {
        "sample_size": sample_size,
        "seed": seed,
        "rows": [asdict(row) for row in rows],
        "report": format_benchmark_report(rows),
    }


def dispatch_api(method: str, path: str, body_bytes: bytes = b"") -> tuple[int, dict[str, Any]]:
    """Pure request router used by both Vercel handler and unit tests."""
    clean_path = urlparse(path).path.rstrip("/")
    if method == "GET" and clean_path == "/api/health":
        return HTTPStatus.OK, {"status": "ok", "service": "dsa-hashing-api"}

    if method != "POST":
        return HTTPStatus.METHOD_NOT_ALLOWED, {"error": f"Unsupported method {method} for {clean_path}"}

    try:
        payload = json.loads(body_bytes.decode("utf-8") or "{}")
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON payload: {exc}"}

    try:
        if clean_path == "/api/exercise1":
            return HTTPStatus.OK, _handle_exercise1(payload)
        if clean_path == "/api/exercise2":
            return HTTPStatus.OK, _handle_exercise2(payload)
        if clean_path == "/api/exercise3":
            return HTTPStatus.OK, _handle_exercise3(payload)
        return HTTPStatus.NOT_FOUND, {"error": f"Unknown API endpoint: {clean_path}"}
    except (KeyError, ValueError, TypeError, OverflowError) as exc:
        return HTTPStatus.BAD_REQUEST, {"error": str(exc)}


class handler(BaseHTTPRequestHandler):
    """Vercel-compatible Python HTTP request handler."""

    def _send_json(self, status: int, data: dict[str, Any]) -> None:
        encoded = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _serve_static(self, req_path: str) -> None:
        rel = req_path.lstrip("/") or "index.html"
        target = (PUBLIC_DIR / rel).resolve()
        if not str(target).startswith(str(PUBLIC_DIR.resolve())) or not target.is_file():
            target = PUBLIC_DIR / "index.html"
        if not target.is_file():
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Static frontend not found"})
            return
        mime, _ = mimetypes.guess_type(str(target))
        content = target.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", f"{mime or 'application/octet-stream'}; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self) -> None:  # noqa: N802
        clean = urlparse(self.path).path
        if clean.startswith("/api/"):
            status, data = dispatch_api("GET", clean)
            self._send_json(status, data)
            return
        self._serve_static(clean)

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length > 0 else b""
        status, data = dispatch_api("POST", self.path, body)
        self._send_json(status, data)


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    server = HTTPServer(("127.0.0.1", port), handler)
    print(f"Serving DSA Hashing Web App on http://127.0.0.1:{port}")
    server.serve_forever()
