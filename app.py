# app.py
"""
Hybrid Real-Time E-commerce Sales Forecasting Dashboard
-------------------------------------------------------
- Displays key metrics (today's sales, orders, % change)
- Plots historical + forecasted sales
- Shows live transactions from FakeStore API
- Alerts if sales fall below a threshold
- Detects anomalies using Isolation Forest
"""

import streamlit as st
import pandas as pd
import numpy as np
import requests
import joblib
from prophet import Prophet
from sklearn.ensemble import IsolationForest
from datetime import datetime, timedelta

# ----------------------------
# CONFIG
# ----------------------------
HISTORICAL_CSV = "data/historical_olist_cleaned.csv"
MODEL_PATH = "models/model.pkl"
SALES_THRESHOLD = 500  # configurable alert threshold
FAKESTORE_API = "https://fakestoreapi.com"
LIVE_LIMIT = 50  # number of carts to fetch

# ----------------------------
# FUNCTIONS
# ----------------------------
@st.cache_data(ttl=600)
def load_model(model_path):
    return joblib.load(model_path)

@st.cache_data(ttl=600)
def load_historical(csv_path):
    df = pd.read_csv(csv_path)
    df['shipping_limit_date'] = pd.to_datetime(df['shipping_limit_date'])
    df['sales_amount'] = df['sales_amount'].astype(float)
    return df

def fetch_fakestore_live(limit=LIVE_LIMIT):
    try:
        # Fetch products
        products = requests.get(f"{FAKESTORE_API}/products").json()
        price_map = {int(p['id']): float(p['price']) for p in products}

        # Fetch carts
        carts = requests.get(f"{FAKESTORE_API}/carts?limit={limit}").json()
        rows = []
        for cart in carts:
            ts = pd.to_datetime(cart['date'])
            for item in cart['products']:
                pid = int(item['productId'])
                qty = int(item['quantity'])
                price = price_map.get(pid, 0.0)
                rows.append({
                    'transaction_id': f"{cart['id']}_{pid}",
                    'timestamp': ts,
                    'product_id': pid,
                    'qty': qty,
                    'price': price,
                    'amount': price*qty
                })
        return pd.DataFrame(rows)
    except Exception as e:
        st.warning(f"Live data fetch failed: {e}")
        return pd.DataFrame(columns=['transaction_id','timestamp','product_id','qty','price','amount'])

def aggregate_daily_sales(df, date_col='shipping_limit_date', sales_col='sales_amount'):
    daily = df.groupby(df[date_col].dt.date).agg(
        y=(sales_col,'sum'),
        orders=('order_id' if 'order_id' in df.columns else 'transaction_id','nunique')
    ).reset_index().rename(columns={date_col:'ds'})
    daily['ds'] = pd.to_datetime(daily['ds'])
    return daily

def detect_anomalies(daily_df, contamination=0.05):
    iso = IsolationForest(contamination=contamination, random_state=42)
    daily_df['anomaly'] = iso.fit_predict(daily_df[['y']])
    daily_df['anomaly'] = daily_df['anomaly'].apply(lambda x: 1 if x==-1 else 0)
    return daily_df

# ----------------------------
# STREAMLIT LAYOUT
# ----------------------------
st.set_page_config(page_title="Hybrid E-commerce Sales Dashboard", layout="wide")
st.title("📈 Hybrid Real-Time E-commerce Sales Dashboard")

# Load model & historical
model = load_model(MODEL_PATH)
hist_df = load_historical(HISTORICAL_CSV)

# Historical daily aggregation
hist_daily = aggregate_daily_sales(hist_df)
hist_daily = detect_anomalies(hist_daily)

# Forecast next 30 days
future = model.make_future_dataframe(periods=30)
forecast = model.predict(future)

# Metrics
today = hist_daily['ds'].max()
today_sales = hist_daily.loc[hist_daily['ds']==today, 'y'].values[0] if today in hist_daily['ds'].values else 0
yesterday = today - pd.Timedelta(days=1)
yesterday_sales = hist_daily.loc[hist_daily['ds']==yesterday, 'y'].values[0] if yesterday in hist_daily['ds'].values else 0
pct_change = ((today_sales - yesterday_sales)/yesterday_sales*100) if yesterday_sales>0 else 0

col1, col2, col3 = st.columns(3)
col1.metric("Today's Sales", f"${today_sales:,.2f}", f"{pct_change:.2f}% vs yesterday")
col2.metric("Today's Orders", int(hist_daily.loc[hist_daily['ds']==today,'orders'].values[0]))
col3.metric("Sales Threshold", f"${SALES_THRESHOLD:,.2f}")

# Alert if below threshold
if today_sales < SALES_THRESHOLD:
    st.error(f"⚠️ Today's sales ${today_sales:,.2f} are below the threshold ${SALES_THRESHOLD:,.2f}!")

# Sales trend chart
st.subheader("Sales Trend & Forecast")
import plotly.express as px
fig = px.line()
fig.add_scatter(x=hist_daily['ds'], y=hist_daily['y'], mode='lines+markers', name='Historical')
fig.add_scatter(x=forecast['ds'], y=forecast['yhat'], mode='lines', name='Forecast')
st.plotly_chart(fig, use_container_width=True)

# Live transactions
st.subheader("Live Transactions from FakeStore API")
live_df = fetch_fakestore_live()
if not live_df.empty:
    st.dataframe(live_df.sort_values('timestamp', ascending=False).head(50))
    live_daily = aggregate_daily_sales(live_df, date_col='timestamp', sales_col='amount')
    # Overlay live sales on chart
    fig.add_scatter(x=live_daily['ds'], y=live_daily['y'], mode='markers+lines', name='Live Sales')
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("No live transactions available.")

# Anomaly table
st.subheader("Detected Anomalies in Historical Sales")
st.dataframe(hist_daily[hist_daily['anomaly']==1][['ds','y']])
