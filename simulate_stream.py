#!/usr/bin/env python
"""
Optional local streamer to simulate 'live' data without the Fake Store API.

Modes:
- csv: appends synthetic transactions to LIVE_CSV path (default: data/live_stream.csv)
- api: starts a small FastAPI that holds transactions in memory

Usage:
  python simulate_stream.py --mode csv --interval_sec 5
  python simulate_stream.py --mode api --port 8000
"""
import os
import csv
import time
import random
import argparse
from datetime import datetime

CSV_PATH = os.getenv("LIVE_CSV", "data/live_stream.csv")
PRODUCTS = ["SKU-1", "SKU-2", "SKU-3", "SKU-4", "SKU-5"]

def run_csv(interval_sec: int = 5):
    os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)
    if not os.path.exists(CSV_PATH):
        with open(CSV_PATH, "w", newline="") as f:
            csv.writer(f).writerow(["transaction_id", "timestamp", "product_id", "qty", "price"])
    i = 1000
    while True:
        i += 1
        row = [
            f"T-{i}",
            datetime.utcnow().isoformat(timespec="seconds"),
            random.choice(PRODUCTS),
            random.randint(1, 3),
            round(random.uniform(5.0, 200.0), 2),
        ]
        with open(CSV_PATH, "a", newline="") as f:
            csv.writer(f).writerow(row)
        print("Appended:", row)
        time.sleep(interval_sec)

def run_api(port: int = 8000):
    from fastapi import FastAPI
    from pydantic import BaseModel
    import uvicorn

    app = FastAPI()
    transactions = []

    class Tx(BaseModel):
        transaction_id: str
        timestamp: str
        product_id: str
        qty: int
        price: float

    @app.get("/transactions")
    def get_tx():
        return transactions[-500:]

    @app.post("/transactions")
    def add_tx(tx: Tx):
        transactions.append(tx.model_dump())
        return {"ok": True}

    print(f"Mock API running on http://localhost:{port}")
    uvicorn.run(app, host="0.0.0.0", port=port)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["csv", "api"], default="csv")
    ap.add_argument("--interval_sec", type=int, default=5)
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    if args.mode == "csv":
        run_csv(args.interval_sec)
    else:
        run_api(args.port)

if __name__ == "__main__":
    main()
