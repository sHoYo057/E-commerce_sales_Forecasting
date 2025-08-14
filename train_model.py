# train_model.py
"""
Integrated EDA + Model Training for Olist Historical Sales
----------------------------------------------------------
- Loads and cleans historical data
- Performs quick EDA & saves plots
- Trains Prophet forecasting model
- Saves both cleaned data and model
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from prophet import Prophet
import joblib
import os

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
df = pd.read_csv(RAW_DATA_PATH)
print(f"Initial shape: {df.shape}")

# -------------------------
# DATA CLEANING
# -------------------------
print("\nHandling missing values and fixing data types...")

# Fill numeric NaNs with 0
df['price'] = df['price'].fillna(0)
if 'freight_value' in df.columns:
    df['freight_value'] = df['freight_value'].fillna(0)

# Convert date column
df['shipping_limit_date'] = pd.to_datetime(df['shipping_limit_date'], errors='coerce')
df = df.dropna(subset=['shipping_limit_date'])

# Remove zero or negative prices
df = df[df['price'] > 0]

# Add sales_amount
df['sales_amount'] = df['price'] + df.get('freight_value', 0)

# -------------------------
# BASIC EDA & PLOTS
# -------------------------
print("\nGenerating EDA plots...")

# 1. Sales over time
plt.figure(figsize=(10, 5))
df.groupby(df['shipping_limit_date'].dt.date)['sales_amount'].sum().plot()
plt.title("Daily Sales Over Time")
plt.xlabel("Date")
plt.ylabel("Sales Amount")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(f"{EDA_OUTPUT_DIR}/sales_trend.png")
plt.close()

# 2. Sales by day of week
df['day_of_week'] = df['shipping_limit_date'].dt.day_name()
plt.figure(figsize=(8, 4))
sns.barplot(x='day_of_week', y='sales_amount', data=df, estimator=sum, ci=None)
plt.title("Total Sales by Day of Week")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(f"{EDA_OUTPUT_DIR}/sales_by_day.png")
plt.close()

# 3. Top products by sales
if 'product_id' in df.columns:
    top_products = df.groupby('product_id')['sales_amount'].sum().nlargest(10)
    plt.figure(figsize=(8, 4))
    top_products.plot(kind='bar')
    plt.title("Top 10 Products by Sales")
    plt.ylabel("Sales Amount")
    plt.tight_layout()
    plt.savefig(f"{EDA_OUTPUT_DIR}/top_products.png")
    plt.close()

# -------------------------
# TIME SERIES PREP
# -------------------------
print("\nPreparing time series data...")
daily = df.groupby(df['shipping_limit_date'].dt.date).agg(
    y=('sales_amount', 'sum')
).reset_index().rename(columns={'shipping_limit_date': 'ds'})
daily['ds'] = pd.to_datetime(daily['ds'])

# Save cleaned dataset
df.to_csv(CLEANED_PATH, index=False)
print(f"Cleaned dataset saved: {CLEANED_PATH}")

# -------------------------
# MODEL TRAINING
# -------------------------
print("\nTraining Prophet model...")
model = Prophet()
model.fit(daily)

# Save model
joblib.dump(model, MODEL_PATH)
print(f"Model saved: {MODEL_PATH}")

# -------------------------
# FORECAST PLOTS
# -------------------------
future = model.make_future_dataframe(periods=30)
forecast = model.predict(future)

fig1 = model.plot(forecast)
plt.title("Sales Forecast (Next 30 Days)")
plt.savefig(f"{EDA_OUTPUT_DIR}/forecast.png")
plt.close()

fig2 = model.plot_components(forecast)
plt.savefig(f"{EDA_OUTPUT_DIR}/forecast_components.png")
plt.close()

print("\nAll operations completed successfully.")