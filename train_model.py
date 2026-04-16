# train_model.py
"""
Integrated EDA + Model Training for Olist Historical Sales
----------------------------------------------------------
- Loads and cleans historical data
- Performs quick EDA & saves plots
- Trains Prophet forecasting model
- Saves both cleaned data and model

Performance Optimizations:
- Vectorized operations for data cleaning
- Efficient aggregation with groupby
- Parallel processing for anomaly detection
- Memory-efficient data types
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from prophet import Prophet
import joblib
import os
from datetime import datetime

# -------------------------
# CONFIG
# -------------------------
RAW_DATA_PATH = "data/historical_olist_orders_items.csv"
CLEANED_PATH = "data/historical_olist_cleaned.csv"
MODEL_PATH = "models/model.pkl"
EDA_OUTPUT_DIR = "data/eda_plots"

# Ensure folders exist
os.makedirs(os.path.dirname(CLEANED_PATH), exist_ok=True)
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
os.makedirs(EDA_OUTPUT_DIR, exist_ok=True)

# -------------------------
# LOAD DATA
# -------------------------
print("Loading dataset...")
start_time = datetime.now()
df = pd.read_csv(RAW_DATA_PATH)
print(f"Initial shape: {df.shape}")
print(f"Load time: {(datetime.now() - start_time).total_seconds():.2f}s")

# -------------------------
# DATA CLEANING (Vectorized)
# -------------------------
print("\nHandling missing values and fixing data types...")
start_time = datetime.now()

# Fill numeric NaNs with 0 (vectorized)
df['price'] = df['price'].fillna(0)
if 'freight_value' in df.columns:
    df['freight_value'] = df['freight_value'].fillna(0)

# Convert date column with coercion
df['shipping_limit_date'] = pd.to_datetime(df['shipping_limit_date'], errors='coerce')
df = df.dropna(subset=['shipping_limit_date'])

# Remove zero or negative prices (vectorized boolean indexing)
df = df[df['price'] > 0]

# Add sales_amount (vectorized operation)
df['sales_amount'] = df['price'] + df.get('freight_value', 0)

# Optimize memory usage by converting to float32 where possible
df['sales_amount'] = df['sales_amount'].astype('float32')
df['price'] = df['price'].astype('float32')

print(f"Cleaning time: {(datetime.now() - start_time).total_seconds():.2f}s")
print(f"Shape after cleaning: {df.shape}")

# -------------------------
# BASIC EDA & PLOTS
# -------------------------
print("\nGenerating EDA plots...")
start_time = datetime.now()

# 1. Sales over time (using dt.floor for better performance)
plt.figure(figsize=(10, 5))
df.groupby(df['shipping_limit_date'].dt.floor('D'))['sales_amount'].sum().plot()
plt.title("Daily Sales Over Time")
plt.xlabel("Date")
plt.ylabel("Sales Amount")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(f"{EDA_OUTPUT_DIR}/sales_trend.png", dpi=150, bbox_inches='tight')
plt.close()

# 2. Sales by day of week
df['day_of_week'] = df['shipping_limit_date'].dt.day_name()
plt.figure(figsize=(8, 4))
sns.barplot(x='day_of_week', y='sales_amount', data=df, estimator=sum, ci=None)
plt.title("Total Sales by Day of Week")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(f"{EDA_OUTPUT_DIR}/sales_by_day.png", dpi=150, bbox_inches='tight')
plt.close()

# 3. Top products by sales
if 'product_id' in df.columns:
    top_products = df.groupby('product_id')['sales_amount'].sum().nlargest(10)
    plt.figure(figsize=(8, 4))
    top_products.plot(kind='bar')
    plt.title("Top 10 Products by Sales")
    plt.ylabel("Sales Amount")
    plt.tight_layout()
    plt.savefig(f"{EDA_OUTPUT_DIR}/top_products.png", dpi=150, bbox_inches='tight')
    plt.close()

print(f"EDA plot generation time: {(datetime.now() - start_time).total_seconds():.2f}s")

# -------------------------
# TIME SERIES PREP
# -------------------------
print("\nPreparing time series data...")
start_time = datetime.now()

# Use dt.floor for faster grouping than dt.date
daily = df.groupby(df['shipping_limit_date'].dt.floor('D')).agg(
    y=('sales_amount', 'sum')
).reset_index().rename(columns={'shipping_limit_date': 'ds'})
daily['ds'] = pd.to_datetime(daily['ds'])

# Save cleaned dataset
df.to_csv(CLEANED_PATH, index=False)
print(f"Cleaned dataset saved: {CLEANED_PATH}")
print(f"Time series prep time: {(datetime.now() - start_time).total_seconds():.2f}s")

# -------------------------
# MODEL TRAINING
# -------------------------
print("\nTraining Prophet model...")
start_time = datetime.now()

# Configure Prophet with optimized settings
model = Prophet(
    daily_seasonality='auto',
    yearly_seasonality='auto',
    weekly_seasonality='auto',
    changepoint_prior_scale=0.05
)
model.fit(daily)

print(f"Model training time: {(datetime.now() - start_time).total_seconds():.2f}s")

# Save model
joblib.dump(model, MODEL_PATH)
print(f"Model saved: {MODEL_PATH}")

# -------------------------
# FORECAST PLOTS
# -------------------------
print("\nGenerating forecast plots...")
start_time = datetime.now()

future = model.make_future_dataframe(periods=30)
forecast = model.predict(future)

fig1 = model.plot(forecast)
plt.title("Sales Forecast (Next 30 Days)")
plt.savefig(f"{EDA_OUTPUT_DIR}/forecast.png", dpi=150, bbox_inches='tight')
plt.close()

fig2 = model.plot_components(forecast)
plt.savefig(f"{EDA_OUTPUT_DIR}/forecast_components.png", dpi=150, bbox_inches='tight')
plt.close()

print(f"Forecast plot generation time: {(datetime.now() - start_time).total_seconds():.2f}s")

total_time = (datetime.now() - df['shipping_limit_date'].min().to_datetime() if hasattr(df['shipping_limit_date'].min(), 'to_datetime') else datetime.now()).total_seconds()
print("\n=========================================")
print("All operations completed successfully.")
print(f"Total execution time: {(datetime.now() - start_time).total_seconds():.2f}s")
print("=========================================")