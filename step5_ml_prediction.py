"""
╔══════════════════════════════════════════════════════════════╗
║  STEP 5: MACHINE LEARNING PREDICTION — TCS                  ║
║  Predict next-day price direction using ML models            ║
╚══════════════════════════════════════════════════════════════╝
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

plt.style.use('dark_background')

print("=" * 60)
print("  STEP 5: Machine Learning Prediction — TCS")
print("=" * 60)

df = pd.read_csv("data/tcs_with_indicators.csv", index_col=0, parse_dates=True)

# ═══════════════════════════════════════════════════════
# 5.1  FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════
print("\n🔧 Engineering features for ML model...")

# Price-based features
df['Return_1d']  = df['Close'].pct_change(1)
df['Return_3d']  = df['Close'].pct_change(3)
df['Return_5d']  = df['Close'].pct_change(5)
df['Return_10d'] = df['Close'].pct_change(10)
df['Return_20d'] = df['Close'].pct_change(20)

# Volatility features
df['Vol_5d']  = df['Return_1d'].rolling(5).std()
df['Vol_10d'] = df['Return_1d'].rolling(10).std()
df['Vol_20d'] = df['Return_1d'].rolling(20).std()

# Relative position features
df['Dist_SMA20']  = (df['Close'] - df['SMA_20']) / df['SMA_20']
df['Dist_SMA50']  = (df['Close'] - df['SMA_50']) / df['SMA_50']
df['Dist_SMA200'] = (df['Close'] - df['SMA_200']) / df['SMA_200']
df['BB_Position']  = (df['Close'] - df['BB_Lower']) / (df['BB_Upper'] - df['BB_Lower'])

# Volume features
df['Vol_Ratio'] = df['Volume'] / df['Volume'].rolling(20).mean()
df['OBV_Change'] = df['OBV'].pct_change(5)

# Candlestick features
df['Body_Size'] = abs(df['Close'] - df['Open']) / df['Open']
df['Upper_Shadow'] = (df['High'] - df[['Close', 'Open']].max(axis=1)) / df['Open']
df['Lower_Shadow'] = (df[['Close', 'Open']].min(axis=1) - df['Low']) / df['Open']

# Target: Next day direction (1 = UP, 0 = DOWN)
df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)

# ═══════════════════════════════════════════════════════
# 5.2  SELECT FEATURES AND PREPARE DATA
# ═══════════════════════════════════════════════════════
features = [
    'Return_1d', 'Return_3d', 'Return_5d', 'Return_10d', 'Return_20d',
    'Vol_5d', 'Vol_10d', 'Vol_20d',
    'RSI', 'MACD', 'MACD_Hist', 'ADX', 'CCI', 'Williams', 'MFI',
    'Dist_SMA20', 'Dist_SMA50', 'Dist_SMA200', 'BB_Position', 'BB_Width',
    'ATR', 'Vol_Ratio', 'OBV_Change',
    'Body_Size', 'Upper_Shadow', 'Lower_Shadow',
]

df_ml = df.dropna(subset=features + ['Target']).copy()
# Remove any infinities
df_ml = df_ml.replace([np.inf, -np.inf], np.nan).dropna(subset=features)

X = df_ml[features]
y = df_ml['Target']

print(f"  Total samples: {len(X)}")
print(f"  Features: {len(features)}")
print(f"  Class balance: UP={y.mean():.1%} / DOWN={(1-y.mean()):.1%}")

# ═══════════════════════════════════════════════════════
# 5.3  TRAIN & EVALUATE WITH TIME-SERIES SPLIT
# ═══════════════════════════════════════════════════════
print("\n🧠 Training ML Models with Time-Series Cross-Validation...\n")

tscv = TimeSeriesSplit(n_splits=5)
scaler = StandardScaler()

models = {
    'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=20, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42),
}

# Try importing XGBoost
try:
    from xgboost import XGBClassifier
    models['XGBoost'] = XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.05,
                                       subsample=0.8, colsample_bytree=0.8,
                                       objective='binary:logistic', verbosity=0, random_state=42)
    print("  ✅ XGBoost loaded")
except ImportError:
    print("  ⚠️ XGBoost not installed, skipping (pip install xgboost)")

results = {}

for name, model in models.items():
    fold_accuracies = []
    all_y_true = []
    all_y_pred = []

    print(f"\n{'─' * 50}")
    print(f"  🔬 {name}")
    print(f"{'─' * 50}")

    for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
        X_train = scaler.fit_transform(X.iloc[train_idx])
        X_test = scaler.transform(X.iloc[test_idx])
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        fold_accuracies.append(acc)
        all_y_true.extend(y_test)
        all_y_pred.extend(y_pred)

        print(f"    Fold {fold+1}: Accuracy = {acc:.2%}  (Train: {len(train_idx)}, Test: {len(test_idx)})")

    avg_acc = np.mean(fold_accuracies)
    print(f"\n  📊 Average Accuracy: {avg_acc:.2%}")
    print(f"\n  Classification Report (last fold):")
    print(classification_report(y_test, y_pred, target_names=['DOWN', 'UP']))

    results[name] = {'accuracy': avg_acc, 'predictions': all_y_pred, 'actuals': all_y_true}

# ═══════════════════════════════════════════════════════
# 5.4  FEATURE IMPORTANCE (Best Model)
# ═══════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  🏆 FEATURE IMPORTANCE")
print("=" * 60)

# Retrain best model on full data
best_model = RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=20, random_state=42)
X_scaled = scaler.fit_transform(X)
best_model.fit(X_scaled, y)

importance = pd.Series(best_model.feature_importances_, index=features).sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(10, 8))
colors = plt.cm.RdYlGn(np.linspace(0.2, 0.9, len(importance)))
importance.plot(kind='barh', ax=ax, color=colors)
ax.set_title('TCS — Feature Importance (Random Forest)', fontsize=14, fontweight='bold')
ax.set_xlabel('Importance')
ax.grid(alpha=0.15, axis='x')
plt.tight_layout()
plt.savefig('data/07_feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()

print("\nTop 10 Most Important Features:")
for feat, imp in importance.tail(10).items():
    print(f"  {feat:20s}: {imp:.4f}")

# ═══════════════════════════════════════════════════════
# 5.5  MODEL COMPARISON
# ═══════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  📊 MODEL COMPARISON SUMMARY")
print("=" * 60)
print(f"\n  {'Model':<25} {'Avg Accuracy':>15}")
print("  " + "─" * 42)
for name, res in results.items():
    marker = " 🏆" if res['accuracy'] == max(r['accuracy'] for r in results.values()) else ""
    print(f"  {name:<25} {res['accuracy']:>14.2%}{marker}")
print(f"  {'Random Baseline':<25} {'50.00%':>15}")

# ═══════════════════════════════════════════════════════
# 5.6  SAVE PREDICTIONS
# ═══════════════════════════════════════════════════════
# Generate predictions for most recent data
last_30 = df_ml.tail(30).copy()
X_last = scaler.transform(last_30[features])
last_30['ML_Prediction'] = best_model.predict(X_last)
last_30['ML_Probability'] = best_model.predict_proba(X_last)[:, 1]

print("\n\n📋 LAST 10 DAYS — ML PREDICTIONS:")
print("─" * 70)
for _, row in last_30.tail(10).iterrows():
    direction = "🟢 UP  " if row['ML_Prediction'] == 1 else "🔴 DOWN"
    conf = row['ML_Probability'] if row['ML_Prediction'] == 1 else (1 - row['ML_Probability'])
    actual = "✅" if row['ML_Prediction'] == row['Target'] else "❌"
    print(f"  {row.name.strftime('%Y-%m-%d')}  Price: ₹{row['Close']:>8,.0f}  "
          f"Predicted: {direction} ({conf:.0%} conf)  Actual: {actual}")

df_ml.to_csv("data/tcs_ml_ready.csv")

print("\n" + "=" * 60)
print("  ✅ STEP 5 COMPLETE — ML models trained and evaluated!")
print("  📂 Saved: data/tcs_ml_ready.csv")
print("  ➡️  Next: Run step6_risk_portfolio.py")
print("=" * 60)
