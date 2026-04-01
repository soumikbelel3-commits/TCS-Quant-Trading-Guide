# 📊 TCS Quantitative Trading Guide — Step by Step

A complete, hands-on Python project that walks through the **entire quant trading workflow** using **TCS (Tata Consultancy Services)** as the example stock.

Built for **data analysts transitioning into quantitative / data-driven trading**.

---

## 🚀 What This Project Covers

| Step | Script | What You Learn |
|---|---|---|
| **1. Data Collection** | `step1_data_collection.py` | Fetch stock data with `yfinance`, clean it, get fundamentals |
| **2. EDA** | `step2_eda.py` | Return distributions, volatility clustering, seasonality, fat tails |
| **3. Technical Indicators** | `step3_technical_indicators.py` | Calculate 25+ indicators (RSI, MACD, Bollinger, ATR, OBV, etc.) |
| **4. Strategy & Backtest** | `step4_strategy_backtest.py` | Build & compare 3 strategies vs Buy & Hold |
| **5. ML Prediction** | `step5_ml_prediction.py` | Random Forest, Gradient Boosting, XGBoost for price direction |
| **6. Risk & Portfolio** | `step6_risk_portfolio.py` | VaR, CVaR, position sizing, IT sector portfolio optimization |

---

## 📈 Key Results

### Strategy Backtest (₹10 Lakh Capital)

| Strategy | Final Value | CAGR | Win Rate | Profit Factor |
|---|---|---|---|---|
| SMA Crossover (20/50) | ₹8,44,296 | -3.39% | 50.0% | 0.54 |
| RSI Mean Reversion | ₹9,11,343 | -1.87% | 50.0% | 1.17 |
| **Multi-Factor Composite** | **₹9,57,571** | **-0.88%** | **57.1%** | **2.41** |
| Buy & Hold | ₹8,72,439 | -2.74% | — | — |

### ML Models (Next-Day Direction)

| Model | Accuracy |
|---|---|
| Random Forest | 48.14% |
| **Gradient Boosting** | **50.93%** |
| XGBoost | 48.26% |

### Risk Analysis (₹10L Portfolio)

- **VaR (95%):** ₹19,767 max daily loss
- **CVaR:** ₹30,266 average worst-case daily loss
- **Optimal IT Portfolio:** 47.7% HCLTECH + 37.3% TCS

---

## 🛠️ Tech Stack

- **Data:** `yfinance`, `jugaad-data`
- **Analysis:** `pandas`, `numpy`, `scipy`, `statsmodels`
- **Indicators:** `ta` (Technical Analysis library)
- **ML:** `scikit-learn`, `xgboost`
- **Visualization:** `matplotlib`, `mplfinance`, `plotly`
- **Portfolio:** `pyportfolioopt`

---

## ⚡ Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/soumikbelel3-commits/TCS-Quant-Trading-Guide.git
cd TCS-Quant-Trading-Guide

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run each step in order
python step1_data_collection.py
python step2_eda.py
python step3_technical_indicators.py
python step4_strategy_backtest.py
python step5_ml_prediction.py
python step6_risk_portfolio.py
```

Each step generates output data and charts in the `data/` folder.

---

## 📊 Sample Charts Generated

The project generates 8 analysis charts:
1. **Price & Volume History** (5 years)
2. **Return Distribution** (histogram, QQ plot, yearly box plots)
3. **Rolling Volatility & Drawdown**
4. **Seasonality** (day-of-week & monthly patterns)
5. **Technical Analysis Dashboard** (price + RSI + MACD + ADX)
6. **Strategy Comparison** (equity curves & drawdowns)
7. **ML Feature Importance**
8. **Risk & Portfolio Analysis** (VaR, correlations, allocation)

---

## 📚 Libraries Used

```
yfinance          — Free stock data from Yahoo Finance
pandas / numpy    — Data manipulation
ta                — 80+ technical indicators
matplotlib        — Chart generation
mplfinance        — Candlestick charts
scipy             — Statistical tests
statsmodels       — Time-series analysis
scikit-learn      — ML models (Random Forest, Gradient Boosting)
xgboost           — Gradient boosting
pyportfolioopt    — Portfolio optimization
```

---

## 🎯 Who Is This For?

- **Data Analysts** wanting to apply their skills to trading
- **Beginner Quant Traders** looking for a structured learning path
- **Python Developers** interested in financial analysis
- **Traders** wanting to add data-driven decision making

---

## ⚠️ Disclaimer

This project is for **educational purposes only**. It is not financial advice. Past performance does not guarantee future results. Always do your own research before making investment decisions.

---

## 📝 License

MIT License — feel free to use, modify, and share.
