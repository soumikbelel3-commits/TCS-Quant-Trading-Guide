"""
╔══════════════════════════════════════════════════════════════╗
║  STEP 2: EXPLORATORY DATA ANALYSIS (EDA) — TCS              ║
║  Understand TCS price behavior, returns, and patterns        ║
╚══════════════════════════════════════════════════════════════╝
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

plt.style.use('dark_background')
plt.rcParams['figure.figsize'] = (14, 6)
plt.rcParams['font.size'] = 11

# ── Load Data ──
print("=" * 60)
print("  STEP 2: Exploratory Data Analysis — TCS")
print("=" * 60)

df = pd.read_csv("data/tcs_raw.csv", index_col=0, parse_dates=True)
benchmark = pd.read_csv("data/nifty_it_raw.csv", index_col=0, parse_dates=True)

print(f"\n📊 TCS Data: {len(df)} trading days")
print(f"📅 Period: {df.index[0].strftime('%b %Y')} → {df.index[-1].strftime('%b %Y')}")

# ═══════════════════════════════════════════════════════
# 2.1  PRICE & VOLUME ANALYSIS
# ═══════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 1, figsize=(14, 8), gridspec_kw={'height_ratios': [3, 1]})
fig.suptitle('TCS — Price & Volume History (5 Years)', fontsize=16, fontweight='bold')

axes[0].plot(df.index, df['Close'], color='#00d2ff', linewidth=1.2, label='Close Price')
axes[0].fill_between(df.index, df['Close'], alpha=0.1, color='#00d2ff')
axes[0].set_ylabel('Price (₹)')
axes[0].legend()
axes[0].grid(alpha=0.2)

colors = ['#00c853' if c >= o else '#ff1744' for c, o in zip(df['Close'], df['Open'])]
axes[1].bar(df.index, df['Volume'], color=colors, alpha=0.7, width=1.5)
axes[1].set_ylabel('Volume')
axes[1].grid(alpha=0.2)

plt.tight_layout()
plt.savefig('data/01_price_volume.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Saved: data/01_price_volume.png")

# ═══════════════════════════════════════════════════════
# 2.2  RETURN DISTRIBUTION ANALYSIS
# ═══════════════════════════════════════════════════════
returns = df['Daily_Return'].dropna()

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('TCS — Return Distribution Analysis', fontsize=16, fontweight='bold')

# Histogram
axes[0].hist(returns, bins=80, density=True, alpha=0.7, color='#00d2ff', edgecolor='white', linewidth=0.3)
xmin, xmax = returns.quantile(0.001), returns.quantile(0.999)
x = np.linspace(xmin, xmax, 100)
axes[0].plot(x, stats.norm.pdf(x, returns.mean(), returns.std()), 'r-', linewidth=2, label='Normal Distribution')
axes[0].set_title('Daily Returns Histogram')
axes[0].legend()

# QQ Plot
stats.probplot(returns, plot=axes[1])
axes[1].set_title('QQ Plot (Returns vs Normal)')
axes[1].get_lines()[0].set_color('#00d2ff')
axes[1].get_lines()[1].set_color('#ff1744')

# Box plot by year
df['Year'] = df.index.year
yearly_groups = [df[df['Year'] == y]['Daily_Return'].dropna().values for y in sorted(df['Year'].unique())]
bp = axes[2].boxplot(yearly_groups, labels=sorted(df['Year'].unique()), patch_artist=True)
for patch in bp['boxes']:
    patch.set_facecolor('#00d2ff')
    patch.set_alpha(0.5)
axes[2].set_title('Returns by Year')
axes[2].axhline(y=0, color='white', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig('data/02_return_distribution.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ Saved: data/02_return_distribution.png")

# ═══════════════════════════════════════════════════════
# 2.3  KEY STATISTICS
# ═══════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  📊 TCS RETURN STATISTICS")
print("=" * 60)

stat_report = {
    "Mean Daily Return": f"{returns.mean():.4%}",
    "Annualized Return": f"{returns.mean() * 252:.2%}",
    "Daily Std Dev": f"{returns.std():.4%}",
    "Annualized Volatility": f"{returns.std() * np.sqrt(252):.2%}",
    "Sharpe Ratio (Rf=7%)": f"{(returns.mean() * 252 - 0.07) / (returns.std() * np.sqrt(252)):.2f}",
    "Skewness": f"{returns.skew():.4f}",
    "Kurtosis": f"{returns.kurtosis():.4f}",
    "Max Daily Gain": f"{returns.max():.2%}",
    "Max Daily Loss": f"{returns.min():.2%}",
    "% Positive Days": f"{(returns > 0).mean():.1%}",
    "VaR 95%": f"{returns.quantile(0.05):.2%}",
    "CVaR 95%": f"{returns[returns <= returns.quantile(0.05)].mean():.2%}",
}
for key, val in stat_report.items():
    print(f"  {key:30s}: {val}")

# Normality test
shapiro_stat, shapiro_p = stats.shapiro(returns[:5000])
print(f"\n  Shapiro-Wilk Test p-value: {shapiro_p:.6f}")
print(f"  → Returns are {'NOT ' if shapiro_p < 0.05 else ''}normally distributed")
print(f"  → Kurtosis {returns.kurtosis():.2f} (normal=0) → FAT TAILS exist")

# ═══════════════════════════════════════════════════════
# 2.4  ROLLING VOLATILITY & DRAWDOWN
# ═══════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 1, figsize=(14, 8))
fig.suptitle('TCS — Volatility & Drawdown Analysis', fontsize=16, fontweight='bold')

# Rolling volatility
vol_20 = returns.rolling(20).std() * np.sqrt(252)
vol_60 = returns.rolling(60).std() * np.sqrt(252)
axes[0].plot(vol_20.index, vol_20, color='#ffab00', alpha=0.8, label='20-day Vol')
axes[0].plot(vol_60.index, vol_60, color='#ff1744', linewidth=2, label='60-day Vol')
axes[0].axhline(y=vol_60.median(), color='white', linestyle='--', alpha=0.4, label=f'Median: {vol_60.median():.1%}')
axes[0].set_ylabel('Annualized Volatility')
axes[0].set_title('Rolling Volatility')
axes[0].legend()
axes[0].grid(alpha=0.2)

# Drawdown
cumulative = (1 + returns).cumprod()
peak = cumulative.cummax()
drawdown = (cumulative - peak) / peak
axes[1].fill_between(df.index[1:], drawdown.values, 0, color='#ff1744', alpha=0.4)
axes[1].plot(df.index[1:], drawdown.values, color='#ff1744', linewidth=0.8)
axes[1].set_ylabel('Drawdown')
axes[1].set_title(f'Drawdown (Max: {drawdown.min():.2%})')
axes[1].grid(alpha=0.2)

plt.tight_layout()
plt.savefig('data/03_volatility_drawdown.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ Saved: data/03_volatility_drawdown.png")

# ═══════════════════════════════════════════════════════
# 2.5  DAY-OF-WEEK & MONTHLY SEASONALITY
# ═══════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('TCS — Seasonality Patterns', fontsize=16, fontweight='bold')

# Day of week
dow_returns = df.groupby(df.index.day_name())['Daily_Return'].mean().reindex(
    ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday'])
colors_dow = ['#00c853' if v > 0 else '#ff1744' for v in dow_returns]
axes[0].bar(dow_returns.index, dow_returns.values * 100, color=colors_dow, edgecolor='white', linewidth=0.5)
axes[0].set_title('Average Return by Day of Week')
axes[0].set_ylabel('Mean Return (%)')
axes[0].axhline(y=0, color='white', linestyle='-', alpha=0.3)
axes[0].grid(alpha=0.2, axis='y')

# Monthly
month_returns = df.groupby(df.index.month)['Daily_Return'].mean()
month_names = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
colors_m = ['#00c853' if v > 0 else '#ff1744' for v in month_returns]
axes[1].bar(month_names, month_returns.values * 100, color=colors_m, edgecolor='white', linewidth=0.5)
axes[1].set_title('Average Return by Month')
axes[1].set_ylabel('Mean Return (%)')
axes[1].axhline(y=0, color='white', linestyle='-', alpha=0.3)
axes[1].grid(alpha=0.2, axis='y')

plt.tight_layout()
plt.savefig('data/04_seasonality.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ Saved: data/04_seasonality.png")

# ── Save enhanced dataframe for next step ──
df.to_csv("data/tcs_eda.csv")

print("\n" + "=" * 60)
print("  ✅ STEP 2 COMPLETE — EDA finished!")
print("  📂 Charts saved in data/ folder")
print("  ➡️  Next: Run step3_technical_indicators.py")
print("=" * 60)
