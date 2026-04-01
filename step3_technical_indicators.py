"""
╔══════════════════════════════════════════════════════════════╗
║  STEP 3: TECHNICAL INDICATORS — TCS                         ║
║  Calculate 20+ indicators and visualize them                 ║
╚══════════════════════════════════════════════════════════════╝
"""

import pandas as pd
import numpy as np
import ta
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mplfinance as mpf
import warnings
warnings.filterwarnings('ignore')

plt.style.use('dark_background')

print("=" * 60)
print("  STEP 3: Technical Indicator Engineering — TCS")
print("=" * 60)

df = pd.read_csv("data/tcs_raw.csv", index_col=0, parse_dates=True)
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

# ═══════════════════════════════════════════════════════
# 3.1  TREND INDICATORS
# ═══════════════════════════════════════════════════════
print("\n📈 Calculating Trend Indicators...")

df['SMA_20']  = ta.trend.SMAIndicator(df['Close'], window=20).sma_indicator()
df['SMA_50']  = ta.trend.SMAIndicator(df['Close'], window=50).sma_indicator()
df['SMA_200'] = ta.trend.SMAIndicator(df['Close'], window=200).sma_indicator()
df['EMA_12']  = ta.trend.EMAIndicator(df['Close'], window=12).ema_indicator()
df['EMA_26']  = ta.trend.EMAIndicator(df['Close'], window=26).ema_indicator()

# MACD
macd = ta.trend.MACD(df['Close'])
df['MACD']        = macd.macd()
df['MACD_Signal'] = macd.macd_signal()
df['MACD_Hist']   = macd.macd_diff()

# ADX — trend strength
adx = ta.trend.ADXIndicator(df['High'], df['Low'], df['Close'])
df['ADX'] = adx.adx()
print("  ✅ SMA(20/50/200), EMA(12/26), MACD, ADX")

# ═══════════════════════════════════════════════════════
# 3.2  MOMENTUM INDICATORS
# ═══════════════════════════════════════════════════════
print("\n⚡ Calculating Momentum Indicators...")

df['RSI'] = ta.momentum.RSIIndicator(df['Close'], window=14).rsi()
stoch = ta.momentum.StochasticOscillator(df['High'], df['Low'], df['Close'])
df['Stoch_K'] = stoch.stoch()
df['Stoch_D'] = stoch.stoch_signal()
df['CCI']     = ta.trend.CCIIndicator(df['High'], df['Low'], df['Close']).cci()
df['Williams'] = ta.momentum.WilliamsRIndicator(df['High'], df['Low'], df['Close']).williams_r()
df['ROC']      = ta.momentum.ROCIndicator(df['Close'], window=10).roc()
print("  ✅ RSI, Stochastic, CCI, Williams %R, ROC")

# ═══════════════════════════════════════════════════════
# 3.3  VOLATILITY INDICATORS
# ═══════════════════════════════════════════════════════
print("\n🌊 Calculating Volatility Indicators...")

bb = ta.volatility.BollingerBands(df['Close'])
df['BB_Upper']  = bb.bollinger_hband()
df['BB_Middle'] = bb.bollinger_mavg()
df['BB_Lower']  = bb.bollinger_lband()
df['BB_Width']  = bb.bollinger_wband()

df['ATR'] = ta.volatility.AverageTrueRange(df['High'], df['Low'], df['Close']).average_true_range()

kc = ta.volatility.KeltnerChannel(df['High'], df['Low'], df['Close'])
df['KC_Upper'] = kc.keltner_channel_hband()
df['KC_Lower'] = kc.keltner_channel_lband()
print("  ✅ Bollinger Bands, ATR, Keltner Channels")

# ═══════════════════════════════════════════════════════
# 3.4  VOLUME INDICATORS
# ═══════════════════════════════════════════════════════
print("\n📊 Calculating Volume Indicators...")

df['OBV'] = ta.volume.OnBalanceVolumeIndicator(df['Close'], df['Volume']).on_balance_volume()
df['MFI'] = ta.volume.MFIIndicator(df['High'], df['Low'], df['Close'], df['Volume']).money_flow_index()
df['VWAP'] = ta.volume.VolumeWeightedAveragePrice(df['High'], df['Low'], df['Close'], df['Volume']).volume_weighted_average_price()
df['Volume_SMA20'] = df['Volume'].rolling(20).mean()
df['Volume_Ratio'] = df['Volume'] / df['Volume_SMA20']
print("  ✅ OBV, MFI, VWAP, Volume Ratio")

# ═══════════════════════════════════════════════════════
# 3.5  VISUALIZE — Last 6 months with indicators
# ═══════════════════════════════════════════════════════
recent = df.last('6M').copy()

fig, axes = plt.subplots(5, 1, figsize=(16, 18), gridspec_kw={'height_ratios': [4, 1.2, 1.2, 1.2, 1.2]})
fig.suptitle('TCS — Technical Analysis Dashboard (Last 6 Months)', fontsize=18, fontweight='bold', y=0.98)

# Panel 1: Price + MAs + Bollinger Bands
axes[0].plot(recent.index, recent['Close'], color='#00d2ff', linewidth=1.5, label='Close')
axes[0].plot(recent.index, recent['SMA_20'], color='#ffab00', linewidth=1, label='SMA 20', alpha=0.8)
axes[0].plot(recent.index, recent['SMA_50'], color='#ff6d00', linewidth=1, label='SMA 50', alpha=0.8)
axes[0].fill_between(recent.index, recent['BB_Upper'], recent['BB_Lower'], alpha=0.08, color='#00d2ff')
axes[0].plot(recent.index, recent['BB_Upper'], color='gray', linewidth=0.6, linestyle='--')
axes[0].plot(recent.index, recent['BB_Lower'], color='gray', linewidth=0.6, linestyle='--')
axes[0].set_ylabel('Price (₹)')
axes[0].legend(loc='upper left', fontsize=9)
axes[0].grid(alpha=0.15)
axes[0].set_title('Price + Moving Averages + Bollinger Bands')

# Panel 2: Volume
colors = ['#00c853' if c >= o else '#ff1744' for c, o in zip(recent['Close'], recent['Open'])]
axes[1].bar(recent.index, recent['Volume'], color=colors, alpha=0.6, width=1.5)
axes[1].plot(recent.index, recent['Volume_SMA20'], color='#ffab00', linewidth=1.5)
axes[1].set_ylabel('Volume')
axes[1].set_title('Volume + 20-day Average')
axes[1].grid(alpha=0.15)

# Panel 3: RSI
axes[2].plot(recent.index, recent['RSI'], color='#e040fb', linewidth=1.2)
axes[2].axhline(y=70, color='#ff1744', linestyle='--', alpha=0.5, label='Overbought (70)')
axes[2].axhline(y=30, color='#00c853', linestyle='--', alpha=0.5, label='Oversold (30)')
axes[2].fill_between(recent.index, 30, 70, alpha=0.05, color='white')
axes[2].set_ylabel('RSI')
axes[2].set_ylim(10, 90)
axes[2].legend(loc='upper left', fontsize=8)
axes[2].set_title('RSI (14)')
axes[2].grid(alpha=0.15)

# Panel 4: MACD
axes[3].plot(recent.index, recent['MACD'], color='#00d2ff', linewidth=1.2, label='MACD')
axes[3].plot(recent.index, recent['MACD_Signal'], color='#ff6d00', linewidth=1.2, label='Signal')
macd_colors = ['#00c853' if v >= 0 else '#ff1744' for v in recent['MACD_Hist']]
axes[3].bar(recent.index, recent['MACD_Hist'], color=macd_colors, alpha=0.5, width=1.5)
axes[3].axhline(y=0, color='white', linestyle='-', alpha=0.2)
axes[3].set_ylabel('MACD')
axes[3].legend(loc='upper left', fontsize=8)
axes[3].set_title('MACD (12, 26, 9)')
axes[3].grid(alpha=0.15)

# Panel 5: ADX
axes[4].plot(recent.index, recent['ADX'], color='#ffab00', linewidth=1.5)
axes[4].axhline(y=25, color='white', linestyle='--', alpha=0.4, label='Trend threshold (25)')
axes[4].fill_between(recent.index, recent['ADX'], 25, where=recent['ADX'] > 25, alpha=0.15, color='#00c853')
axes[4].set_ylabel('ADX')
axes[4].legend(loc='upper left', fontsize=8)
axes[4].set_title('ADX — Trend Strength (>25 = Strong Trend)')
axes[4].grid(alpha=0.15)

plt.tight_layout()
plt.savefig('data/05_technical_analysis.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n✅ Saved: data/05_technical_analysis.png")

# ═══════════════════════════════════════════════════════
# 3.6  CURRENT SIGNAL SUMMARY
# ═══════════════════════════════════════════════════════
last = df.iloc[-1]
print("\n" + "=" * 60)
print("  📊 CURRENT TCS SIGNAL SUMMARY")
print("=" * 60)

signals = {
    "RSI (14)":      (f"{last['RSI']:.1f}", "🟢 Oversold" if last['RSI'] < 30 else "🔴 Overbought" if last['RSI'] > 70 else "⚪ Neutral"),
    "MACD":          (f"{last['MACD']:.2f}", "🟢 Bullish" if last['MACD'] > last['MACD_Signal'] else "🔴 Bearish"),
    "ADX":           (f"{last['ADX']:.1f}", "💪 Strong Trend" if last['ADX'] > 25 else "😴 Weak/No Trend"),
    "BB Position":   (f"₹{last['Close']:.0f}", "🟢 Near Lower" if last['Close'] < last['BB_Lower'] * 1.02 else "🔴 Near Upper" if last['Close'] > last['BB_Upper'] * 0.98 else "⚪ Middle"),
    "Price vs SMA50":(f"₹{last['SMA_50']:.0f}", "🟢 Above" if last['Close'] > last['SMA_50'] else "🔴 Below"),
    "Price vs SMA200":(f"₹{last['SMA_200']:.0f}", "🟢 Above (Bullish)" if last['Close'] > last['SMA_200'] else "🔴 Below (Bearish)"),
    "Volume":        (f"{last['Volume_Ratio']:.2f}x avg", "📈 High Activity" if last['Volume_Ratio'] > 1.5 else "📉 Low Activity" if last['Volume_Ratio'] < 0.7 else "⚪ Normal"),
    "MFI":           (f"{last['MFI']:.1f}", "🟢 Oversold" if last['MFI'] < 20 else "🔴 Overbought" if last['MFI'] > 80 else "⚪ Neutral"),
}

for name, (value, signal) in signals.items():
    print(f"  {name:20s}: {value:15s} → {signal}")

# ── Save for next step ──
df.to_csv("data/tcs_with_indicators.csv")

print("\n" + "=" * 60)
print("  ✅ STEP 3 COMPLETE — 25+ indicators calculated!")
print("  📂 Saved: data/tcs_with_indicators.csv")
print("  ➡️  Next: Run step4_strategy_backtest.py")
print("=" * 60)
