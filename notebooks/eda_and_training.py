# notebooks/eda_and_training.py
"""
EDA and Model Training Script for Olist Sales Forecasting
---------------------------------------------------------
This script:
1. Loads and cleans the historical sales dataset.
2. Performs basic exploratory data analysis and visualizations.
3. Aggregates sales for time-series forecasting.
4. Trains a Prophet model and saves it to models/model.pkl.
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
DATA_PATH = "data/historical_olist_orders_items.csv"
CLEANED_PATH = "data/historical_olist_cleaned.csv"
MODEL_PATH = "models/model.pkl"

# -------------------------
# LOAD DATA
# -------------------------
print("Loading dataset...")
df = pd.read_csv(DATA_PATH, encoding='latin1',sep=',',
    engine='python',
    on_bad_lines='skip')
print(f"Initial shape: {df.shape}")
print(df.head())

# -------------------------
# DATA CLEANING
# -------------------------
print("\nChecking missing values...")
print(df.isnull().sum())

# Fill missing price/freight with 0
df['price'] = df['price'].fillna(0)
if 'freight_value' in df.columns:
    df['freight_value'] = df['freight_value'].fillna(0)

# Handle missing dates
df['shipping_limit_date'] = pd.to_datetime(df['shipping_limit_date'], errors='coerce')
df = df.dropna(subset=['shipping_limit_date'])

# Remove negative or zero prices
df = df[df['price'] > 0]

# Calculate sales_amount
df['sales_amount'] = df['price'] + df.get('freight_value', 0)

# -------------------------
# BASIC EDA
# -------------------------
print("\nBasic Stats:")
print(df.describe())

# Sales over time
plt.figure(figsize=(10, 5))
df.groupby(df['shipping_limit_date'].dt.date)['sales_amount'].sum().plot()
plt.title("Daily Sales Over Time")
plt.xlabel("Date")
plt.ylabel("Sales Amount")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("../data/eda_sales_trend.png")
plt.close()

# Orders by day of week
df['day_of_week'] = df['shipping_limit_date'].dt.day_name()
plt.figure(figsize=(8, 4))
sns.barplot(x='day_of_week', y='sales_amount', data=df, estimator=sum, ci=None)
plt.title("Total Sales by Day of Week")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("../data/eda_sales_by_day.png")
plt.close()

# Top 10 products by sales
if 'product_id' in df.columns:
    top_products = df.groupby('product_id')['sales_amount'].sum().sort_values(ascending=False).head(10)
    plt.figure(figsize=(8, 4))
    top_products.plot(kind='bar')
    plt.title("Top 10 Products by Sales")
    plt.ylabel("Sales Amount")
    plt.tight_layout()
    plt.savefig("../data/eda_top_products.png")
    plt.close()

# -------------------------
# TIME SERIES PREP
# -------------------------
daily = df.groupby(df['shipping_limit_date'].dt.date).agg(
    y=('sales_amount', 'sum'),
    orders=('order_id', 'nunique')
).reset_index().rename(columns={'shipping_limit_date': 'ds'})

daily['ds'] = pd.to_datetime(daily['index'] if 'index' in daily.columns else daily.iloc[:, 0])
daily = daily[['ds', 'y']]

# Save cleaned dataset
df.to_csv(CLEANED_PATH, index=False)
print(f"\nCleaned dataset saved to {CLEANED_PATH}")

# -------------------------
# MODEL TRAINING
# -------------------------
print("\nTraining Prophet model...")
model = Prophet()
model.fit(daily)

# Save model
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
joblib.dump(model, MODEL_PATH)
print(f"Model saved to {MODEL_PATH}")

# -------------------------
# FORECAST VISUALIZATION
# -------------------------
future = model.make_future_dataframe(periods=30)
forecast = model.predict(future)

fig1 = model.plot(forecast)
plt.title("Sales Forecast (Next 30 Days)")
plt.savefig("../data/eda_forecast.png")
plt.close()

fig2 = model.plot_components(forecast)
plt.savefig("../data/eda_forecast_components.png")
plt.close()

print("\nEDA and training complete. Visualizations saved in data/ folder.")
