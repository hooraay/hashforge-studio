# Advanced Hash Tables & Lookup Systems (DSA 24k-5033)

Upgraded object-oriented, type-annotated Python implementation of the three DSA hash table exercises in `24k_5033_DSA.ipynb`, paired with an interactive Vercel-ready Web Studio & Python Serverless API.

## Project Structure

```text
24k-5033-dsa-hashing/
├── 24k_5033_DSA.ipynb          # Executed notebook covering Exercises 1–3
├── vercel.json                 # Vercel routing (/api/* -> Python serverless)
├── api/
│   └── index.py                # Vercel Python Serverless API + local dev server
├── public/
│   └── index.html              # Interactive Hash Table & Benchmark Studio UI
├── src/dsa_hashing/
│   ├── __init__.py             # Public exports
│   ├── base.py                 # HashTableBase, HashMetrics, models, prime & hash helpers
│   ├── chaining.py             # ChainingHashTable & CustomerLookupSystem (Exercise 1)
│   ├── open_addressing.py      # OpenAddressingHashTable & InventoryLookupSystem (Exercise 2)
│   └── benchmark.py            # Comparative workload benchmark & reporting (Exercise 3)
└── tests/
    ├── test_hash_tables.py     # Unit, tombstone-chain, and differential tests vs dict
    └── test_api.py             # API handler and frontend smoke tests
```

## Running Tests & Local Web App

```bash
# Run all unit & API tests
python -m unittest discover -s tests -v

# Start local interactive web app on http://127.0.0.1:8000
python api/index.py 8000
```

## Deploying to Vercel

1. Push this repository to GitHub.
2. Import the repository on [vercel.com](https://vercel.com) (no build command needed; Vercel serves `public/` and Python serverless routes under `api/index.py`).
