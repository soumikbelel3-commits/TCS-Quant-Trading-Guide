"""
╔══════════════════════════════════════════════════════════════╗
║  STEP 4: STRATEGY DEVELOPMENT & BACKTESTING — TCS           ║
║  Build, test, and compare 3 trading strategies               ║
╚══════════════════════════════════════════════════════════════╝
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

plt.style.use('dark_background')

print("=" * 60)
print("  STEP 4: Strategy Development & Backtesting — TCS")
print("=" * 60)

df = pd.read_csv("data/tcs_with_indicators.csv", index_col=0, parse_dates=True)

INITIAL_CAPITAL = 1_000_000  # ₹10 Lakh
COMMISSION = 0.001           # 0.1% per trade (Zerodha-like)


# ═══════════════════════════════════════════════════════
#  BACKTESTING ENGINE
# ═══════════════════════════════════════════════════════
def backtest_strategy(df, signals, name, capital=INITIAL_CAPITAL, commission=COMMISSION):
    """
    Generic backtester. signals: Series with 1=BUY, -1=SELL, 0=HOLD
    Returns a dict of performance metrics.
    """
    position = 0
    cash = capital
    shares = 0
    entry_price = 0
    trades = []
    portfolio_values = []

    for i in range(len(df)):
        price = df['Close'].iloc[i]

        if signals.iloc[i] == 1 and position == 0:  # BUY
            shares = int(cash * 0.95 / price)        # Use 95% of cash
            cost = shares * price * (1 + commission)
            cash -= cost
            position = 1
            entry_price = price
            trades.append({'Type': 'BUY', 'Date': df.index[i], 'Price': price, 'Shares': shares})

        elif signals.iloc[i] == -1 and position == 1:  # SELL
            revenue = shares * price * (1 - commission)
            pnl = revenue - (shares * entry_price * (1 + commission))
            cash += revenue
            trades.append({'Type': 'SELL', 'Date': df.index[i], 'Price': price,
                           'Shares': shares, 'PnL': pnl})
            shares = 0
            position = 0

        portfolio_value = cash + shares * price
        portfolio_values.append(portfolio_value)

    # Metrics
    pv = pd.Series(portfolio_values, index=df.index)
    daily_returns = pv.pct_change().dropna()
    total_return = (pv.iloc[-1] / capital - 1)
    years = len(df) / 252
    cagr = (pv.iloc[-1] / capital) ** (1 / years) - 1

    peak = pv.cummax()
    drawdown = (pv - peak) / peak
    max_dd = drawdown.min()

    sharpe = (daily_returns.mean() / daily_returns.std()) * np.sqrt(252) if daily_returns.std() > 0 else 0
    downside = daily_returns[daily_returns < 0].std()
    sortino = (daily_returns.mean() / downside) * np.sqrt(252) if downside > 0 else 0

    trades_df = pd.DataFrame(trades)
    sell_trades = trades_df[trades_df['Type'] == 'SELL'] if len(trades_df) > 0 else pd.DataFrame()
    win_rate = (sell_trades['PnL'] > 0).mean() if len(sell_trades) > 0 else 0
    total_trades = len(sell_trades)

    profit_factor = 0
    if len(sell_trades) > 0:
        gross_profit = sell_trades[sell_trades['PnL'] > 0]['PnL'].sum()
        gross_loss = abs(sell_trades[sell_trades['PnL'] < 0]['PnL'].sum())
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')

    metrics = {
        'Strategy': name,
        'Final Value': f"₹{pv.iloc[-1]:,.0f}",
        'Total Return': f"{total_return:.2%}",
        'CAGR': f"{cagr:.2%}",
        'Sharpe Ratio': f"{sharpe:.2f}",
        'Sortino Ratio': f"{sortino:.2f}",
        'Max Drawdown': f"{max_dd:.2%}",
        'Total Trades': total_trades,
        'Win Rate': f"{win_rate:.1%}",
        'Profit Factor': f"{profit_factor:.2f}",
    }
    return metrics, pv, trades_df


# ═══════════════════════════════════════════════════════
#  STRATEGY 1: SMA CROSSOVER (20/50)
# ═══════════════════════════════════════════════════════
print("\n📐 Strategy 1: SMA Crossover (20/50)")
print("  Rule: BUY when SMA20 crosses above SMA50")
print("  Rule: SELL when SMA20 crosses below SMA50")

signals_sma = pd.Series(0, index=df.index)
for i in range(1, len(df)):
    if df['SMA_20'].iloc[i] > df['SMA_50'].iloc[i] and df['SMA_20'].iloc[i-1] <= df['SMA_50'].iloc[i-1]:
        signals_sma.iloc[i] = 1   # BUY
    elif df['SMA_20'].iloc[i] < df['SMA_50'].iloc[i] and df['SMA_20'].iloc[i-1] >= df['SMA_50'].iloc[i-1]:
        signals_sma.iloc[i] = -1  # SELL

metrics1, pv1, trades1 = backtest_strategy(df, signals_sma, "SMA Crossover (20/50)")


# ═══════════════════════════════════════════════════════
#  STRATEGY 2: RSI MEAN REVERSION
# ═══════════════════════════════════════════════════════
print("\n📐 Strategy 2: RSI Mean Reversion")
print("  Rule: BUY when RSI < 30 (oversold)")
print("  Rule: SELL when RSI > 70 (overbought)")

signals_rsi = pd.Series(0, index=df.index)
for i in range(1, len(df)):
    if df['RSI'].iloc[i] < 30:
        signals_rsi.iloc[i] = 1
    elif df['RSI'].iloc[i] > 70:
        signals_rsi.iloc[i] = -1

metrics2, pv2, trades2 = backtest_strategy(df, signals_rsi, "RSI Mean Reversion")


# ═══════════════════════════════════════════════════════
#  STRATEGY 3: MULTI-FACTOR (COMBINED SIGNALS)
# ═══════════════════════════════════════════════════════
print("\n📐 Strategy 3: Multi-Factor Composite")
print("  BUY when: RSI<35 AND MACD bullish AND Price<BB_Lower AND Volume>1.2x")
print("  SELL when: RSI>65 AND MACD bearish AND Price>BB_Upper")

signals_multi = pd.Series(0, index=df.index)
for i in range(1, len(df)):
    # Composite buy score
    buy_score = 0
    if df['RSI'].iloc[i] < 35: buy_score += 1
    if df['MACD'].iloc[i] > df['MACD_Signal'].iloc[i] and df['MACD'].iloc[i-1] <= df['MACD_Signal'].iloc[i-1]: buy_score += 1
    if df['Close'].iloc[i] < df['BB_Lower'].iloc[i] * 1.02: buy_score += 1
    if df['Volume'].iloc[i] > df['Volume_SMA20'].iloc[i] * 1.2: buy_score += 1

    # Composite sell score
    sell_score = 0
    if df['RSI'].iloc[i] > 65: sell_score += 1
    if df['MACD'].iloc[i] < df['MACD_Signal'].iloc[i] and df['MACD'].iloc[i-1] >= df['MACD_Signal'].iloc[i-1]: sell_score += 1
    if df['Close'].iloc[i] > df['BB_Upper'].iloc[i] * 0.98: sell_score += 1

    if buy_score >= 3:
        signals_multi.iloc[i] = 1
    elif sell_score >= 2:
        signals_multi.iloc[i] = -1

metrics3, pv3, trades3 = backtest_strategy(df, signals_multi, "Multi-Factor Composite")


# ═══════════════════════════════════════════════════════
#  BUY & HOLD BENCHMARK
# ═══════════════════════════════════════════════════════
shares_bh = int(INITIAL_CAPITAL * 0.95 / df['Close'].iloc[0])
pv_bh = shares_bh * df['Close'] + (INITIAL_CAPITAL - shares_bh * df['Close'].iloc[0])
bh_return = (pv_bh.iloc[-1] / INITIAL_CAPITAL - 1)
bh_cagr = (pv_bh.iloc[-1] / INITIAL_CAPITAL) ** (1 / (len(df)/252)) - 1


# ═══════════════════════════════════════════════════════
#  COMPARISON TABLE
# ═══════════════════════════════════════════════════════
print("\n" + "=" * 80)
print("  📊 STRATEGY COMPARISON — TCS (₹10 Lakh Initial Capital)")
print("=" * 80)

header = f"{'Metric':<20} {'SMA Crossover':>16} {'RSI Reversion':>16} {'Multi-Factor':>16} {'Buy & Hold':>16}"
print(header)
print("-" * 84)

for key in ['Final Value', 'Total Return', 'CAGR', 'Sharpe Ratio', 'Sortino Ratio', 'Max Drawdown', 'Total Trades', 'Win Rate', 'Profit Factor']:
    m1 = metrics1.get(key, 'N/A')
    m2 = metrics2.get(key, 'N/A')
    m3 = metrics3.get(key, 'N/A')
    if key == 'Final Value':
        bh = f"₹{pv_bh.iloc[-1]:,.0f}"
    elif key == 'Total Return':
        bh = f"{bh_return:.2%}"
    elif key == 'CAGR':
        bh = f"{bh_cagr:.2%}"
    else:
        bh = "—"
    print(f"  {key:<18} {m1:>16} {m2:>16} {m3:>16} {bh:>16}")


# ═══════════════════════════════════════════════════════
#  EQUITY CURVES
# ═══════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 1, figsize=(16, 10))
fig.suptitle('TCS — Strategy Comparison', fontsize=18, fontweight='bold')

# Equity curves
axes[0].plot(pv1.index, pv1 / 1e5, label='SMA Crossover', color='#00d2ff', linewidth=1.5)
axes[0].plot(pv2.index, pv2 / 1e5, label='RSI Reversion', color='#e040fb', linewidth=1.5)
axes[0].plot(pv3.index, pv3 / 1e5, label='Multi-Factor', color='#00c853', linewidth=1.5)
axes[0].plot(pv_bh.index, pv_bh / 1e5, label='Buy & Hold', color='#ffab00', linewidth=1.5, linestyle='--')
axes[0].axhline(y=10, color='white', linestyle=':', alpha=0.3, label='Initial ₹10L')
axes[0].set_ylabel('Portfolio Value (₹ Lakhs)')
axes[0].set_title('Equity Curves')
axes[0].legend(loc='upper left')
axes[0].grid(alpha=0.15)

# Drawdowns
for pv, name, color in [(pv1, 'SMA', '#00d2ff'), (pv2, 'RSI', '#e040fb'),
                          (pv3, 'Multi', '#00c853'), (pv_bh, 'B&H', '#ffab00')]:
    dd = (pv - pv.cummax()) / pv.cummax()
    axes[1].plot(dd.index, dd * 100, label=name, color=color, linewidth=1, alpha=0.8)

axes[1].set_ylabel('Drawdown (%)')
axes[1].set_title('Drawdown Comparison')
axes[1].legend(loc='lower left')
axes[1].grid(alpha=0.15)

plt.tight_layout()
plt.savefig('data/06_strategy_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n✅ Saved: data/06_strategy_comparison.png")

print("\n" + "=" * 60)
print("  ✅ STEP 4 COMPLETE — 3 strategies backtested!")
print("  ➡️  Next: Run step5_ml_prediction.py")
print("=" * 60)
