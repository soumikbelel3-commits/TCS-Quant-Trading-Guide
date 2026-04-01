"""
╔══════════════════════════════════════════════════════════════╗
║  STEP 1: DATA COLLECTION — TCS (Tata Consultancy Services)  ║
║  Fetch historical data, clean it, and save for analysis      ║
╚══════════════════════════════════════════════════════════════╝
"""

import yfinance as yf
import pandas as pd
import numpy as np
import os

print("=" * 60)
print("  STEP 1: Collecting TCS Data from Yahoo Finance")
print("=" * 60)

# ── 1.1 Download 5 years of TCS daily data ──
print("\n📥 Downloading TCS.NS data (5 years)...")
tcs = yf.download("TCS.NS", period="5y", interval="1d")
print(f"✅ Downloaded {len(tcs)} rows")
print(f"📅 Date range: {tcs.index[0].strftime('%Y-%m-%d')} to {tcs.index[-1].strftime('%Y-%m-%d')}")

# ── 1.2 Basic data inspection ──
print("\n📊 Data Shape:", tcs.shape)
print("\n📋 Column Types:")
print(tcs.dtypes)
print("\n🔍 First 5 rows:")
print(tcs.head())
print("\n📈 Basic Statistics:")
print(tcs.describe().round(2))

# ── 1.3 Check for missing values ──
missing = tcs.isnull().sum()
print("\n❓ Missing Values:")
print(missing)

# ── 1.4 Clean the data ──
# Drop rows with any NaN (usually minimal for yfinance)
tcs_clean = tcs.dropna()
print(f"\n🧹 After cleaning: {len(tcs_clean)} rows (removed {len(tcs) - len(tcs_clean)})")

# ── 1.5 Add basic calculated columns ──
# Flatten multi-level columns if present
if isinstance(tcs_clean.columns, pd.MultiIndex):
    tcs_clean.columns = tcs_clean.columns.get_level_values(0)

tcs_clean['Daily_Return'] = tcs_clean['Close'].pct_change()
tcs_clean['Log_Return'] = np.log(tcs_clean['Close'] / tcs_clean['Close'].shift(1))
tcs_clean['Cumulative_Return'] = (1 + tcs_clean['Daily_Return']).cumprod() - 1

# ── 1.6 Save to CSV for other steps ──
os.makedirs("data", exist_ok=True)
tcs_clean.to_csv("data/tcs_raw.csv")
print(f"\n💾 Saved to data/tcs_raw.csv")

# ── 1.7 Also fetch company info ──
print("\n" + "=" * 60)
print("  COMPANY FUNDAMENTALS")
print("=" * 60)
ticker = yf.Ticker("TCS.NS")
info = ticker.info
fundamentals = {
    "Company": info.get('longName', 'N/A'),
    "Sector": info.get('sector', 'N/A'),
    "Industry": info.get('industry', 'N/A'),
    "Market Cap": f"₹{info.get('marketCap', 0) / 1e7:,.0f} Cr",
    "P/E Ratio": info.get('trailingPE', 'N/A'),
    "P/B Ratio": info.get('priceToBook', 'N/A'),
    "Dividend Yield": f"{info.get('dividendYield', 0) * 100:.2f}%",
    "52W High": f"₹{info.get('fiftyTwoWeekHigh', 'N/A')}",
    "52W Low": f"₹{info.get('fiftyTwoWeekLow', 'N/A')}",
    "Avg Volume": f"{info.get('averageVolume', 0):,}",
}
for key, val in fundamentals.items():
    print(f"  {key:20s}: {val}")

# ── 1.8 Fetch benchmark (NIFTY IT) for comparison later ──
print("\n📥 Downloading NIFTY IT index for benchmark...")
nifty_it = yf.download("^CNXIT", period="5y", interval="1d")
if isinstance(nifty_it.columns, pd.MultiIndex):
    nifty_it.columns = nifty_it.columns.get_level_values(0)
nifty_it.to_csv("data/nifty_it_raw.csv")
print(f"✅ Saved NIFTY IT data ({len(nifty_it)} rows)")

print("\n" + "=" * 60)
print("  ✅ STEP 1 COMPLETE — Data collected and saved!")
print("  📂 Files: data/tcs_raw.csv, data/nifty_it_raw.csv")
print("  ➡️  Next: Run step2_eda.py")
print("=" * 60)
