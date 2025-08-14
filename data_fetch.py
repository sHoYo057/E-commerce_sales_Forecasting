# data_fetch.py
"""
Simulate Real-Time E-commerce Transactions
------------------------------------------
- Fetches carts from FakeStore API
- Appends them to historical dataset as new transactions
- Can be run periodically for demo/live simulation
"""

import pandas as pd
import requests
from datetime import datetime
import os

HISTORICAL_CSV = "data/historical_olist_cleaned.csv"
FAKESTORE_API = "https://fakestoreapi.com"
APPEND_LIMIT = 10  # number of new carts to simulate

def fetch_fakestore_live(limit=APPEND_LIMIT):
    """
    Fetch latest carts from FakeStore API
    """
    try:
        products = requests.get(f"{FAKESTORE_API}/products").json()
        price_map = {int(p['id']): float(p['price']) for p in products}

        carts = requests.get(f"{FAKESTORE_API}/carts?limit={limit}").json()
        rows = []
        for cart in carts:
            ts = pd.to_datetime(cart['date'])
            for item in cart['products']:
                pid = int(item['productId'])
                qty = int(item['quantity'])
                price = price_map.get(pid, 0.0)
                rows.append({
                    'order_id': f"{cart['id']}_{pid}",
                    'order_purchase_timestamp': ts,
                    'product_id': pid,
                    'qty': qty,
                    'price': price,
                    'freight_value': 0,
                    'sales_amount': price*qty
                })
        return pd.DataFrame(rows)
    except Exception as e:
        print(f"Failed to fetch live data: {e}")
        return pd.DataFrame()

def append_to_historical(new_df):
    """
    Append new live transactions to historical CSV
    """
    if not new_df.empty:
        if os.path.exists(HISTORICAL_CSV):
            hist_df = pd.read_csv(HISTORICAL_CSV)
            combined = pd.concat([hist_df, new_df], ignore_index=True)
        else:
            combined = new_df
        combined.to_csv(HISTORICAL_CSV, index=False)
        print(f"Appended {len(new_df)} new transactions to {HISTORICAL_CSV}")
    else:
        print("No new transactions to append.")

if __name__ == "__main__":
    live_df = fetch_fakestore_live()
    append_to_historical(live_df)
