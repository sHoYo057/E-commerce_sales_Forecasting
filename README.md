# Hybrid Real-Time E-commerce Sales Forecasting Dashboard (Streamlit + Prophet/XGBoost)

This project trains a forecasting model on **Kaggle historical e-commerce data** (default: Olist Brazilian E-commerce dataset) and powers a **Streamlit dashboard** that:
- Shows **today’s sales, orders, % change**
- Plots **historical + forecast** trends
- Streams **real-time transactions** from the **Fake Store API**
- Raises **threshold alerts** and **anomaly detection (IsolationForest)**

---

## ✨ What’s Included

- **train_model.py** — trains Prophet or XGBoost on daily sales aggregated from Kaggle historicals; saves `models/model.pkl` and `data/forecast_latest.csv`
- **app.py** — Streamlit dashboard that loads the saved model, polls **Fake Store API** for live carts, maps them to transactions, and renders KPIs/charts/alerts
- **data_fetch.py** — robust “live” fetcher for Fake Store API (and a CSV fallback)
- **simulate_stream.py** — (optional) local CSV/REST streamer for offline demos
- **notebooks/eda_and_training.ipynb** — minimal EDA + train trigger
- **requirements.txt** — exact dependencies
- **README.md** — setup, usage & Streamlit Cloud deployment
- **Mermaid diagram** — architecture at a glance

---

## 📦 Dataset (Historical)

**Default schema: Kaggle “Brazilian E-Commerce Public Dataset by Olist.”**  
We expect a joined CSV with at least these columns:

- `order_id`
- `order_purchase_timestamp` (datetime)
- `order_item_id` (or any row granularity)
- `price`
- `freight_value` (optional)

> **File to provide:** place your cleaned/joined file at:
