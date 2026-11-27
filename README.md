# HashForge Studio — Advanced Hash Tables, Caching & Collision Lab

Full advanced-DSA Python implementation and interactive Vercel Web Studio covering Separate Chaining, an $O(1)$ Doubly-Linked-List LRU Cache, Open Addressing (Linear, Triangular Quadratic, Double Hashing), Robin Hood Hashing (Backward-Shift Deletion), and Cuckoo Hashing ($O(1)$ Worst-Case Lookup).

## Project Structure

```text
24k-5033-dsa-hashing/
├── 24k_5033_DSA.ipynb             # Executed notebook covering Exercises 1–3
├── vercel.json                    # Vercel routing (/api/* -> Python serverless)
├── api/
│   └── index.py                   # Vercel Python Serverless API + local dev server
├── public/
│   └── index.html                 # Interactive Visualizer, Probe Tracer & Benchmark UI
├── src/dsa_hashing/
│   ├── __init__.py                # Public exports
│   ├── base.py                    # HashTableBase, HashMetrics, models, prime & hash helpers
│   ├── chaining.py                # ChainingHashTable & CustomerLookupSystem (Exercise 1)
│   ├── lru_cache.py               # O(1) LRU Cache (ChainingHashTable + Doubly Linked List)
│   ├── open_addressing.py         # Linear, Quadratic, Double Hashing & InventoryLookupSystem
│   ├── advanced_hashing.py        # RobinHoodHashTable & CuckooHashTable
│   └── benchmark.py               # 6-Strategy, 3-Workload Benchmark & Tail-Latency Report
└── tests/
    ├── test_hash_tables.py        # Unit, PSL, Cuckoo, LRU, and dict differential tests
    └── test_api.py                # API handler and frontend smoke tests
```

## Running Tests & Local Web App

```bash
python -m unittest discover -s tests -v
python api/index.py 8000
```
