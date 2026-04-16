# data_fetch.py
"""
Real-Time E-commerce Transaction Fetcher
-----------------------------------------
Fetches live transaction data from FakeStore API and appends to historical dataset.

Features:
- Connection pooling for efficient HTTP requests
- Timeout handling and retry logic
- Automatic price mapping from products API
- Memory-efficient DataFrame operations

Usage:
    python data_fetch.py  # Run once to fetch and append
    # Or schedule with cron for periodic updates
"""

import pandas as pd
import requests
from datetime import datetime
import os
from functools import lru_cache
from typing import Dict, List
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Configuration
HISTORICAL_CSV = "data/historical_olist_cleaned.csv"
FAKESTORE_API = "https://fakestoreapi.com"
APPEND_LIMIT = 10  # Number of carts to fetch per run
REQUEST_TIMEOUT = 10  # seconds


@lru_cache(maxsize=1)
def get_session() -> requests.Session:
    """
    Create a reusable requests session for connection pooling.
    Reduces HTTP handshake overhead for repeated API calls.
    """
    session = requests.Session()
    session.headers.update({
        'User-Agent': 'DataFetcher/2.0',
        'Accept': 'application/json'
    })
    # Configure adapter for connection pooling
    adapter = requests.adapters.HTTPAdapter(
        pool_connections=5,
        pool_maxsize=5,
        max_retries=3
    )
    session.mount('http://', adapter)
    session.mount('https://', adapter)
    return session


def fetch_price_map(session: requests.Session) -> Dict[int, float]:
    """
    Fetch all products and build a price lookup dictionary.
    
    Args:
        session: Reusable requests session
        
    Returns:
        Dictionary mapping product IDs to prices
    """
    try:
        response = session.get(f"{FAKESTORE_API}/products", timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
        products = response.json()
        return {int(p['id']): float(p['price']) for p in products}
    except Exception as e:
        logger.error(f"Failed to fetch products: {e}")
        return {}


def fetch_fakestore_live(limit: int = APPEND_LIMIT) -> pd.DataFrame:
    """
    Fetch latest carts from FakeStore API with connection pooling and error handling.
    
    Args:
        limit: Maximum number of carts to fetch
        
    Returns:
        DataFrame with transaction details matching historical schema
    """
    session = get_session()
    
    try:
        # Fetch products first to build price lookup
        price_map = fetch_price_map(session)
        if not price_map:
            logger.warning("Empty price map received")
        
        # Fetch carts with limit
        carts_response = session.get(f"{FAKESTORE_API}/carts?limit={limit}", timeout=REQUEST_TIMEOUT)
        carts_response.raise_for_status()
        carts = carts_response.json()
        
        # Pre-allocate list with estimated capacity
        estimated_rows = len(carts) * 3  # Assume ~3 items per cart
        rows: List[Dict] = []
        
        for cart in carts:
            try:
                ts = pd.to_datetime(cart['date'], utc=True)
                for item in cart.get('products', []):
                    pid = int(item['productId'])
                    qty = int(item.get('quantity', 1))
                    price = price_map.get(pid, 0.0)
                    
                    rows.append({
                        'order_id': f"{cart['id']}_{pid}",
                        'order_purchase_timestamp': ts,
                        'product_id': pid,
                        'qty': qty,
                        'price': price,
                        'freight_value': 0.0,
                        'sales_amount': price * qty
                    })
            except (KeyError, ValueError) as e:
                logger.warning(f"Skipping malformed cart item: {e}")
                continue
        
        if rows:
            logger.info(f"Successfully fetched {len(rows)} transactions from {len(carts)} carts")
            return pd.DataFrame(rows)
        else:
            logger.info("No transactions found in fetched carts")
            
    except requests.exceptions.Timeout:
        logger.error(f"API request timed out after {REQUEST_TIMEOUT}s")
    except requests.exceptions.RequestException as e:
        logger.error(f"API request failed: {e}")
    except Exception as e:
        logger.error(f"Unexpected error fetching live data: {e}")
    
    # Return empty DataFrame on failure
    return pd.DataFrame()


def append_to_historical(new_df: pd.DataFrame) -> bool:
    """
    Append new live transactions to historical CSV file.
    
    Args:
        new_df: DataFrame with new transactions to append
        
    Returns:
        True if successful, False otherwise
    """
    if new_df.empty:
        logger.info("No new transactions to append")
        return False
    
    try:
        if os.path.exists(HISTORICAL_CSV):
            hist_df = pd.read_csv(HISTORICAL_CSV)
            combined = pd.concat([hist_df, new_df], ignore_index=True)
            logger.info(f"Merged with existing {len(hist_df)} historical records")
        else:
            combined = new_df
            logger.info("Creating new historical data file")
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(HISTORICAL_CSV), exist_ok=True)
        
        # Save combined dataset
        combined.to_csv(HISTORICAL_CSV, index=False)
        logger.info(f"✓ Successfully appended {len(new_df)} transactions to {HISTORICAL_CSV}")
        logger.info(f"  Total records now: {len(combined)}")
        return True
        
    except Exception as e:
        logger.error(f"Failed to append data: {e}")
        return False


def main():
    """Main entry point for data fetching."""
    logger.info("=" * 50)
    logger.info("Starting live data fetch...")
    logger.info("=" * 50)
    
    start_time = datetime.now()
    
    # Fetch live data
    live_df = fetch_fakestore_live(limit=APPEND_LIMIT)
    
    # Append to historical data
    success = append_to_historical(live_df)
    
    elapsed = (datetime.now() - start_time).total_seconds()
    logger.info(f"Completed in {elapsed:.2f}s")
    logger.info("=" * 50)
    
    return success


if __name__ == "__main__":
    main()
