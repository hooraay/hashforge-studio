"""Vercel Python Serverless API and local dev server for DSA Hash Tables."""

from __future__ import annotations

import json
import math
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
    CuckooHashTable,
    Customer,
    CustomerLookupSystem,
    InventoryLookupSystem,
    LRUCache,
    ProbingStrategy,
    Product,
    RobinHoodHashTable,
    format_benchmark_report,
    run_collision_benchmark,
)
from dsa_hashing.open_addressing import _TombstoneType  # noqa: E402


def _handle_exercise1(payload: dict[str, Any]) -> dict[str, Any]:
    capacity = max(2, min(int(payload.get("initial_capacity", 7)), 97))
    cache_cap = max(1, min(int(payload.get("cache_capacity", 4)), 16))
    move_to_front = bool(payload.get("move_to_front", True))

    cms = CustomerLookupSystem(initial_capacity=capacity, move_to_front=move_to_front)
    lru: LRUCache[int, Customer] = LRUCache(max_size=cache_cap)

    for raw in payload.get("customers", []):
        cust = Customer(
            customer_id=int(raw["customer_id"]),
            name=str(raw["name"]),
            email=str(raw.get("email", "")),
            tier=str(raw.get("tier", "Standard")),
            total_spent=float(raw.get("total_spent", 0.0)),
        )
        cms.register_customer(cust)

    for cid_raw in payload.get("cache_history", []):
        cid = int(cid_raw)
        if lru.get(cid) is None:
            found = cms.find_customer(cid)
            if found is not None:
                lru.put(cid, found)

    events: list[str] = []
    purchase = payload.get("purchase")
    if isinstance(purchase, dict) and purchase.get("customer_id") is not None:
        cid = int(purchase["customer_id"])
        amt = float(purchase["amount"])
        if not math.isfinite(amt):
            raise ValueError("Purchase amount must be a finite number")
        updated = cms.record_purchase(cid, amt)
        lru.put(cid, updated)
        events.append(f"Purchase ${amt:.2f} for #{cid} -> tier {updated.tier} (cached MRU)")

    search_result = None
    if payload.get("search_id") is not None:
        sid = int(payload["search_id"])
        cached = lru.get(sid)
        if cached is not None:
            search_result = asdict(cached)
            events.append(f"Search #{sid}: CACHE HIT (O(1) DLL)")
        else:
            found = cms.find_customer(sid)
            if found is not None:
                evicted = lru.put(sid, found)
                search_result = asdict(found)
                suffix = f" | evicted #{evicted}" if evicted is not None else ""
                events.append(f"Search #{sid}: BUCKET HIT -> cached{suffix}")
            else:
                events.append(f"Search #{sid}: NOT FOUND")

    if payload.get("delete_id") is not None:
        did = int(payload["delete_id"])
        removed = cms.remove_customer(did)
        lru.invalidate(did)
        events.append(f"Delete #{did}: {'DELETED & INVALIDATED' if removed else 'NOT FOUND'}")

    buckets = [
        [{"key": node.key, "value": asdict(node.value)} for node in bucket]
        for bucket in cms.table._buckets  # noqa: SLF001
    ]
    return {
        "events": events,
        "search_result": search_result,
        "bucket_stats": cms.table.bucket_stats(),
        "metrics": asdict(cms.table.metrics),
        "buckets": buckets,
        "cache_stats": lru.stats(),
        "cache_order": [{"key": k, "value": asdict(v)} for k, v in lru.order()],
    }


def _handle_exercise2(payload: dict[str, Any]) -> dict[str, Any]:
    mode = str(payload.get("strategy", ProbingStrategy.DOUBLE_HASHING.value))
    capacity = max(5, min(int(payload.get("initial_capacity", 11)), 128))
    products = [
        Product(
            sku=int(raw["sku"]),
            name=str(raw["name"]),
            category=str(raw.get("category", "General")),
            stock=int(raw.get("stock", 0)),
            unit_price=float(raw.get("unit_price", 0.0)),
        )
        for raw in payload.get("products", [])
    ]

    events: list[str] = []
    probe_path: list[int] = []
    lookup_result = None

    discontinue_list: list[int] = [int(s) for s in payload.get("discontinued_skus", [])]
    if payload.get("discontinue_sku") is not None:
        dsku_single = int(payload["discontinue_sku"])
        if dsku_single not in discontinue_list:
            discontinue_list.append(dsku_single)

    if mode == "robin_hood":
        rh: RobinHoodHashTable[int, Product] = RobinHoodHashTable(initial_capacity=capacity)
        for item in products:
            rh.put(item.sku, item)

        for dsku in discontinue_list:
            removed = rh.delete(dsku)
            events.append(
                f"Backward-Shift Delete SKU #{dsku}: {'REMOVED (0 tombstones)' if removed else 'NOT FOUND'}"
            )

        adjust = payload.get("adjust_stock")
        if isinstance(adjust, dict) and adjust.get("sku") is not None:
            asku = int(adjust["sku"])
            delta = int(adjust["delta"])
            existing = rh.get(asku)
            if existing is None:
                raise KeyError(f"Product SKU {asku} not found")
            if existing.stock + delta < 0:
                raise ValueError(f"Insufficient stock for SKU {asku}")
            updated = Product(existing.sku, existing.name, existing.category, existing.stock + delta, existing.unit_price)
            rh.put(asku, updated)
            events.append(f"Adjusted SKU #{asku} by {delta:+d} -> stock {updated.stock}")

        if payload.get("lookup_sku") is not None:
            lsku = int(payload["lookup_sku"])
            found, probe_path = rh.trace_get(lsku)
            lookup_result = asdict(found) if found is not None else None
            events.append(f"Lookup SKU #{lsku}: {'FOUND' if found else 'NOT FOUND'} (probes={probe_path})")

        slots = [
            {
                "index": idx,
                "state": "occupied" if slot is not None else "empty",
                "key": slot.key if slot is not None else None,
                "psl": slot.psl if slot is not None else None,
                "entry": asdict(slot.value) if slot is not None else None,
            }
            for idx, slot in enumerate(rh._slots)  # noqa: SLF001
        ]
        stats = {**rh.psl_stats(), "tombstones": 0.0, "max_cluster_length": rh.psl_stats()["max_psl"]}
        return {
            "strategy": mode,
            "events": events,
            "lookup_result": lookup_result,
            "probe_path": probe_path,
            "cluster_stats": stats,
            "metrics": asdict(rh.metrics),
            "slots": slots,
        }

    if mode == "cuckoo":
        ck: CuckooHashTable[int, Product] = CuckooHashTable(initial_capacity=capacity)
        for item in products:
            ck.put(item.sku, item)

        for dsku in discontinue_list:
            removed = ck.delete(dsku)
            events.append(f"Cuckoo Delete SKU #{dsku}: {'REMOVED' if removed else 'NOT FOUND'}")

        adjust = payload.get("adjust_stock")
        if isinstance(adjust, dict) and adjust.get("sku") is not None:
            asku = int(adjust["sku"])
            delta = int(adjust["delta"])
            existing = ck.get(asku)
            if existing is None:
                raise KeyError(f"Product SKU {asku} not found")
            if existing.stock + delta < 0:
                raise ValueError(f"Insufficient stock for SKU {asku}")
            updated = Product(existing.sku, existing.name, existing.category, existing.stock + delta, existing.unit_price)
            ck.put(asku, updated)
            events.append(f"Adjusted SKU #{asku} by {delta:+d} -> stock {updated.stock}")

        if payload.get("lookup_sku") is not None:
            lsku = int(payload["lookup_sku"])
            found, probe_path = ck.trace_get(lsku)
            lookup_result = asdict(found) if found is not None else None
            events.append(f"Cuckoo O(1) Lookup SKU #{lsku}: {'FOUND' if found else 'NOT FOUND'} (probes={probe_path})")

        slots = []
        for idx, slot in enumerate(ck._table1):  # noqa: SLF001
            slots.append(
                {
                    "index": idx,
                    "table": 1,
                    "state": "occupied" if slot is not None else "empty",
                    "key": slot.key if slot is not None else None,
                    "entry": asdict(slot.value) if slot is not None else None,
                }
            )
        for idx, slot in enumerate(ck._table2):  # noqa: SLF001
            slots.append(
                {
                    "index": ck._table_cap + idx,  # noqa: SLF001
                    "table": 2,
                    "state": "occupied" if slot is not None else "empty",
                    "key": slot.key if slot is not None else None,
                    "entry": asdict(slot.value) if slot is not None else None,
                }
            )
        stats = {
            "capacity": float(ck.capacity),
            "size": float(len(ck)),
            "tombstones": 0.0,
            "load_factor": round(ck.load_factor, 4),
            "max_cluster_length": 2.0,
        }
        return {
            "strategy": mode,
            "events": events,
            "lookup_result": lookup_result,
            "probe_path": probe_path,
            "cluster_stats": stats,
            "metrics": asdict(ck.metrics),
            "slots": slots,
        }

    strategy = ProbingStrategy(mode)
    inv = InventoryLookupSystem(initial_capacity=capacity, strategy=strategy)
    for item in products:
        inv.add_or_update_product(item)

    for dsku in discontinue_list:
        removed = inv.discontinue_product(dsku)
        events.append(f"Discontinue SKU #{dsku}: {'TOMBSTONED' if removed else 'NOT FOUND'}")

    adjust = payload.get("adjust_stock")
    if isinstance(adjust, dict) and adjust.get("sku") is not None:
        asku = int(adjust["sku"])
        delta = int(adjust["delta"])
        updated = inv.adjust_stock(asku, delta)
        events.append(f"Adjusted SKU #{asku} by {delta:+d} -> stock {updated.stock}")

    if payload.get("lookup_sku") is not None:
        lsku = int(payload["lookup_sku"])
        found, probe_path = inv.table.trace_get(lsku)
        lookup_result = asdict(found) if found is not None else None
        events.append(f"Lookup SKU #{lsku}: {'FOUND' if found else 'NOT FOUND'} (probes={probe_path})")

    slots = []
    for idx, slot in enumerate(inv.table._slots):  # noqa: SLF001
        if slot is None:
            slots.append({"index": idx, "state": "empty", "entry": None})
        elif isinstance(slot, _TombstoneType):
            slots.append({"index": idx, "state": "tombstone", "entry": None})
        else:
            slots.append({"index": idx, "state": "occupied", "key": slot.key, "entry": asdict(slot.value)})

    return {
        "strategy": strategy.value,
        "events": events,
        "lookup_result": lookup_result,
        "probe_path": probe_path,
        "cluster_stats": inv.table.cluster_stats(),
        "metrics": asdict(inv.table.metrics),
        "slots": slots,
    }


def _handle_exercise3(payload: dict[str, Any]) -> dict[str, Any]:
    sample_size = max(50, min(int(payload.get("sample_size", 500)), 2500))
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
        return HTTPStatus.OK, {"status": "ok", "service": "hashforge-studio-api"}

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
        encoded = json.dumps(data, allow_nan=False).encode("utf-8")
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
    print(f"Serving DSA Hashing Web App v2 on http://127.0.0.1:{port}")
    server.serve_forever()
