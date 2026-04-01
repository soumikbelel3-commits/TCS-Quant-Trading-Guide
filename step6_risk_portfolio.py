"""
╔══════════════════════════════════════════════════════════════╗
║  STEP 6: RISK MANAGEMENT & PORTFOLIO OPTIMIZATION — TCS     ║
║  VaR, position sizing, and multi-stock portfolio             ║
╚══════════════════════════════════════════════════════════════╝
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import yfinance as yf
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

plt.style.use('dark_background')

print("=" * 60)
print("  STEP 6: Risk Management & Portfolio Optimization — TCS")
print("=" * 60)

df = pd.read_csv("data/tcs_raw.csv", index_col=0, parse_dates=True)
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

returns = df['Close'].pct_change().dropna()
CAPITAL = 1_000_000  # ₹10 Lakh

# ═══════════════════════════════════════════════════════
# 6.1  VALUE AT RISK (VaR) — 3 Methods
# ═══════════════════════════════════════════════════════
print("\n" + "─" * 50)
print("  🛡️ VALUE AT RISK (VaR) Analysis")
print("─" * 50)

confidence = 0.95

# Method 1: Historical VaR
var_hist = returns.quantile(1 - confidence)
cvar_hist = returns[returns <= var_hist].mean()

# Method 2: Parametric VaR (normal distribution)
var_param = stats.norm.ppf(1 - confidence, returns.mean(), returns.std())

# Method 3: Monte Carlo VaR
np.random.seed(42)
simulations = np.random.normal(returns.mean(), returns.std(), 100_000)
var_mc = np.percentile(simulations, (1 - confidence) * 100)

print(f"\n  Investment: ₹{CAPITAL:,}")
print(f"  Confidence: {confidence:.0%}")
print(f"\n  {'Method':<25} {'Daily VaR':>12} {'₹ at Risk':>15}")
print("  " + "─" * 55)
print(f"  {'Historical VaR':<25} {var_hist:>11.2%} {' ':>4}₹{abs(var_hist) * CAPITAL:>10,.0f}")
print(f"  {'Parametric VaR':<25} {var_param:>11.2%} {' ':>4}₹{abs(var_param) * CAPITAL:>10,.0f}")
print(f"  {'Monte Carlo VaR':<25} {var_mc:>11.2%} {' ':>4}₹{abs(var_mc) * CAPITAL:>10,.0f}")
print(f"  {'CVaR (Expected Shortfall)':<25} {cvar_hist:>11.2%} {' ':>4}₹{abs(cvar_hist) * CAPITAL:>10,.0f}")

print(f"\n  💡 Interpretation: On 95% of days, your max loss will NOT exceed")
print(f"     ₹{abs(var_hist) * CAPITAL:,.0f}. But on the worst 5% of days,")
print(f"     you could lose an average of ₹{abs(cvar_hist) * CAPITAL:,.0f}.")

# ═══════════════════════════════════════════════════════
# 6.2  POSITION SIZING METHODS
# ═══════════════════════════════════════════════════════
print("\n\n" + "─" * 50)
print("  📐 POSITION SIZING Strategies")
print("─" * 50)

current_price = df['Close'].iloc[-1]
atr = df['High'].iloc[-20:].max() - df['Low'].iloc[-20:].min()  # Simplified ATR

# Method 1: Fixed Fractional (risk 2% per trade)
risk_pct = 0.02
risk_amount = CAPITAL * risk_pct
stop_distance = current_price * 0.03  # 3% stop loss
shares_ff = int(risk_amount / stop_distance)

# Method 2: ATR-based
atr_14 = (df['High'] - df['Low']).rolling(14).mean().iloc[-1]
stop_atr = 2 * atr_14
shares_atr = int(risk_amount / stop_atr)

# Method 3: Kelly Criterion
win_rate = 0.54  # Assumed from backtest
avg_win = returns[returns > 0].mean()
avg_loss = abs(returns[returns < 0].mean())
kelly_fraction = (win_rate / avg_loss - (1 - win_rate) / avg_win) if avg_win > 0 else 0
kelly_fraction = max(0, min(kelly_fraction, 0.25))  # Cap at 25%
shares_kelly = int((CAPITAL * kelly_fraction) / current_price)

print(f"\n  Current TCS Price: ₹{current_price:,.0f}")
print(f"  Capital: ₹{CAPITAL:,}")
print(f"\n  {'Method':<30} {'Shares':>8} {'Investment':>15} {'% of Capital':>14}")
print("  " + "─" * 70)
print(f"  {'Fixed Fractional (2% risk)':<30} {shares_ff:>8} ₹{shares_ff * current_price:>13,.0f} {shares_ff * current_price / CAPITAL:>13.1%}")
print(f"  {'ATR-Based (2x ATR stop)':<30} {shares_atr:>8} ₹{shares_atr * current_price:>13,.0f} {shares_atr * current_price / CAPITAL:>13.1%}")
print(f"  {'Kelly Criterion':<30} {shares_kelly:>8} ₹{shares_kelly * current_price:>13,.0f} {shares_kelly * current_price / CAPITAL:>13.1%}")

# ═══════════════════════════════════════════════════════
# 6.3  PORTFOLIO OPTIMIZATION (TCS + Peers)
# ═══════════════════════════════════════════════════════
print("\n\n" + "─" * 50)
print("  💼 PORTFOLIO OPTIMIZATION — IT Sector")
print("─" * 50)

tickers = ["TCS.NS", "INFY.NS", "WIPRO.NS", "HCLTECH.NS", "TECHM.NS"]
ticker_names = ["TCS", "INFY", "WIPRO", "HCLTECH", "TECHM"]

print("\n  📥 Downloading peer data...")
prices = yf.download(tickers, period="3y", interval="1d")['Close']
if isinstance(prices.columns, pd.MultiIndex):
    prices.columns = prices.columns.get_level_values(0)
prices.columns = ticker_names
prices = prices.dropna()

port_returns = prices.pct_change().dropna()

# Calculate metrics for each stock
print(f"\n  {'Stock':<10} {'Ann.Return':>12} {'Ann.Vol':>10} {'Sharpe':>8} {'Max DD':>10}")
print("  " + "─" * 55)
for col in port_returns.columns:
    ann_ret = port_returns[col].mean() * 252
    ann_vol = port_returns[col].std() * np.sqrt(252)
    sharpe = (ann_ret - 0.07) / ann_vol
    cum = (1 + port_returns[col]).cumprod()
    max_dd = ((cum - cum.cummax()) / cum.cummax()).min()
    print(f"  {col:<10} {ann_ret:>11.2%} {ann_vol:>9.2%} {sharpe:>7.2f} {max_dd:>9.2%}")

# Correlation matrix
print("\n  📊 Correlation Matrix:")
corr = port_returns.corr()
print(corr.round(2).to_string(index=True))

# Simple optimization: try equal weight, min variance, and max sharpe
print("\n\n  🎯 Portfolio Allocations:")
print("  " + "─" * 55)

# Equal Weight
eq_weights = np.array([0.2] * 5)
eq_ret = (port_returns.mean() * eq_weights).sum() * 252
eq_vol = np.sqrt(np.dot(eq_weights.T, np.dot(port_returns.cov() * 252, eq_weights)))
eq_sharpe = (eq_ret - 0.07) / eq_vol

print(f"\n  Equal Weight Portfolio:")
for name, w in zip(ticker_names, eq_weights):
    print(f"    {name}: {w:.0%}")
print(f"    → Return: {eq_ret:.2%} | Vol: {eq_vol:.2%} | Sharpe: {eq_sharpe:.2f}")

# Minimum Variance (analytical for 2+ assets via scipy)
from scipy.optimize import minimize

def neg_sharpe(weights, returns_df, risk_free=0.07):
    port_ret = (returns_df.mean() * weights).sum() * 252
    port_vol = np.sqrt(np.dot(weights.T, np.dot(returns_df.cov() * 252, weights)))
    return -(port_ret - risk_free) / port_vol

n = len(ticker_names)
constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1})
bounds = [(0.05, 0.5)] * n  # Min 5%, max 50% per stock
x0 = eq_weights

result = minimize(neg_sharpe, x0, args=(port_returns,), method='SLSQP',
                  bounds=bounds, constraints=constraints)
opt_weights = result.x

opt_ret = (port_returns.mean() * opt_weights).sum() * 252
opt_vol = np.sqrt(np.dot(opt_weights.T, np.dot(port_returns.cov() * 252, opt_weights)))
opt_sharpe = (opt_ret - 0.07) / opt_vol

print(f"\n  Optimized (Max Sharpe) Portfolio:")
for name, w in zip(ticker_names, opt_weights):
    allocation = w * CAPITAL
    print(f"    {name}: {w:.1%}  →  ₹{allocation:,.0f}")
print(f"    → Return: {opt_ret:.2%} | Vol: {opt_vol:.2%} | Sharpe: {opt_sharpe:.2f}")

# ═══════════════════════════════════════════════════════
# 6.4  VISUALIZATION
# ═══════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 2, figsize=(16, 10))
fig.suptitle('TCS — Risk & Portfolio Analysis', fontsize=18, fontweight='bold')

# VaR histogram
axes[0, 0].hist(returns, bins=80, density=True, alpha=0.7, color='#00d2ff', edgecolor='white', linewidth=0.2)
axes[0, 0].axvline(x=var_hist, color='#ff1744', linewidth=2, linestyle='--', label=f'VaR 95%: {var_hist:.2%}')
axes[0, 0].axvline(x=cvar_hist, color='#ffab00', linewidth=2, linestyle='--', label=f'CVaR: {cvar_hist:.2%}')
axes[0, 0].set_title('Return Distribution + VaR')
axes[0, 0].legend()
axes[0, 0].grid(alpha=0.15)

# Correlation heatmap
im = axes[0, 1].imshow(corr.values, cmap='RdYlGn', vmin=-1, vmax=1)
axes[0, 1].set_xticks(range(n))
axes[0, 1].set_yticks(range(n))
axes[0, 1].set_xticklabels(ticker_names, fontsize=10)
axes[0, 1].set_yticklabels(ticker_names, fontsize=10)
for i in range(n):
    for j in range(n):
        axes[0, 1].text(j, i, f'{corr.values[i, j]:.2f}', ha='center', va='center', fontsize=10,
                        color='black' if abs(corr.values[i, j]) > 0.5 else 'white')
axes[0, 1].set_title('IT Sector Correlations')
fig.colorbar(im, ax=axes[0, 1], shrink=0.8)

# Portfolio weights comparison
x_pos = np.arange(n)
width = 0.35
axes[1, 0].bar(x_pos - width/2, eq_weights, width, label='Equal Weight', color='#00d2ff', alpha=0.8)
axes[1, 0].bar(x_pos + width/2, opt_weights, width, label='Optimized', color='#00c853', alpha=0.8)
axes[1, 0].set_xticks(x_pos)
axes[1, 0].set_xticklabels(ticker_names)
axes[1, 0].set_ylabel('Weight')
axes[1, 0].set_title('Portfolio Weights Comparison')
axes[1, 0].legend()
axes[1, 0].grid(alpha=0.15, axis='y')

# Cumulative returns of all stocks
cum_returns = (1 + port_returns).cumprod()
colors = ['#00d2ff', '#e040fb', '#00c853', '#ffab00', '#ff1744']
for col, color in zip(cum_returns.columns, colors):
    axes[1, 1].plot(cum_returns.index, cum_returns[col], color=color, linewidth=1.2, label=col)
axes[1, 1].set_title('Cumulative Returns — IT Peers')
axes[1, 1].legend()
axes[1, 1].grid(alpha=0.15)

plt.tight_layout()
plt.savefig('data/08_risk_portfolio.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n✅ Saved: data/08_risk_portfolio.png")

print("\n" + "=" * 60)
print("  ✅ STEP 6 COMPLETE — Risk & portfolio analysis done!")
print("  ✅ ALL 6 STEPS COMPLETE! 🎉")
print("=" * 60)
print("\n  📂 Project Files:")
print("     data/tcs_raw.csv              — Raw price data")
print("     data/tcs_with_indicators.csv  — Data + 25 indicators")
print("     data/tcs_ml_ready.csv         — ML features + predictions")
print("     data/01-08_*.png              — Analysis charts")
print("\n  💡 Bonus: Run 'streamlit run dashboard.py' for interactive dashboard!")
