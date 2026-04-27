"""
============================================================
  Market Intelligence Data Harvesting Platform
  FILE 1: train_model.py
  - Generates a clean synthetic demand dataset automatically
  - Trains XGBoost + LightGBM ensemble
  - Saves demand_model.pkl
============================================================
"""

import lightgbm as lgb
import xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
import matplotlib.pyplot as plt
import matplotlib
import joblib
import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings("ignore")

matplotlib.use("Agg")


RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# ══════════════════════════════════════════════
# STEP 1 — GENERATE CLEAN DATASET
# ══════════════════════════════════════════════
print("\n[1/6] Generating synthetic market demand dataset …")

PRODUCTS = {
    "Electronics":    ["Laptop_Pro",    "Wireless_Headphones", "Smart_Watch",    "Tablet_X",      "Phone_Ultra"],
    "Home_Appliances": ["Air_Purifier",  "Coffee_Maker",        "Robot_Vacuum",   "Smart_Speaker", "Air_Fryer"],
    "Sports":         ["Running_Shoes", "Yoga_Mat",            "Protein_Powder", "Dumbbells",     "Cycling_Helmet"],
    "Fashion":        ["Winter_Jacket", "Denim_Jeans",         "Sneakers",       "Sunglasses",    "Backpack"],
    "Food_Beverage":  ["Organic_Tea",   "Energy_Bar",          "Fruit_Juice",    "Coffee_Beans",  "Granola"],
}

WAREHOUSES = ["Warehouse_North", "Warehouse_South",
              "Warehouse_East", "Warehouse_West", "Warehouse_Central"]

# Base demand per category
CATEGORY_BASE = {
    "Electronics":     800,
    "Home_Appliances": 600,
    "Sports":          950,
    "Fashion":         750,
    "Food_Beverage":  1200,
}

# Monthly seasonality index (Jan–Dec)
MONTH_SEASON = {
    "Electronics":     [0.80, 0.75, 0.85, 0.90, 0.95, 0.92, 0.88, 0.93, 1.00, 1.10, 1.35, 1.55],
    "Home_Appliances": [0.85, 0.82, 0.90, 0.95, 1.00, 1.05, 1.10, 1.08, 0.98, 0.95, 1.15, 1.30],
    "Sports":          [0.90, 0.88, 1.10, 1.20, 1.30, 1.25, 1.15, 1.18, 1.10, 0.95, 0.85, 0.80],
    "Fashion":         [0.75, 0.78, 1.00, 1.10, 1.15, 1.05, 0.90, 0.95, 1.05, 1.10, 1.25, 1.40],
    "Food_Beverage":   [1.00, 0.95, 0.98, 1.00, 1.05, 1.10, 1.15, 1.12, 1.05, 1.02, 1.08, 1.20],
}

WAREHOUSE_FACTOR = {
    "Warehouse_North":   1.15,
    "Warehouse_South":   0.90,
    "Warehouse_East":    1.05,
    "Warehouse_West":    0.95,
    "Warehouse_Central": 1.20,
}

PRODUCT_FACTOR = {
    "Laptop_Pro": 1.30, "Wireless_Headphones": 1.10, "Smart_Watch": 1.20,
    "Tablet_X": 0.95, "Phone_Ultra": 1.40,
    "Air_Purifier": 1.00, "Coffee_Maker": 1.15, "Robot_Vacuum": 0.90,
    "Smart_Speaker": 1.05, "Air_Fryer": 1.25,
    "Running_Shoes": 1.20, "Yoga_Mat": 0.85, "Protein_Powder": 1.30,
    "Dumbbells": 1.10, "Cycling_Helmet": 0.80,
    "Winter_Jacket": 1.10, "Denim_Jeans": 1.00, "Sneakers": 1.25,
    "Sunglasses": 0.90, "Backpack": 1.05,
    "Organic_Tea": 1.00, "Energy_Bar": 1.20, "Fruit_Juice": 1.10,
    "Coffee_Beans": 1.35, "Granola": 0.95,
}

rows = []
dates = pd.date_range("2020-01-01", "2024-12-31", freq="MS")  # monthly

for category, products in PRODUCTS.items():
    base = CATEGORY_BASE[category]
    for product in products:
        pf = PRODUCT_FACTOR.get(product, 1.0)
        for warehouse in WAREHOUSES:
            wf = WAREHOUSE_FACTOR[warehouse]
            for date in dates:
                m = date.month
                seas = MONTH_SEASON[category][m - 1]
                year_trend = 1.0 + (date.year - 2020) * 0.06  # 6% YoY growth
                noise = np.random.normal(1.0, 0.08)            # ±8% noise
                demand = base * pf * wf * seas * year_trend * noise
                # always positive
                demand = max(50, round(demand))
                rows.append({
                    "date":             date,
                    "product_code":     product,
                    "product_category": category,
                    "warehouse":        warehouse,
                    "demand":           demand,
                })

df = pd.DataFrame(rows)
df.to_csv("Historical_Product_Demand.csv", index=False)
print(f"      Dataset shape : {df.shape}")
print(f"      Products      : {df['product_code'].nunique()}")
print(
    f"      Categories    : {df['product_category'].nunique()} → {df['product_category'].unique().tolist()}")
print(f"      Warehouses    : {df['warehouse'].nunique()}")
print(
    f"      Date range    : {df['date'].min().date()} → {df['date'].max().date()}")
print(
    f"      Demand range  : {df['demand'].min()} – {df['demand'].max()}  |  mean {df['demand'].mean():.0f}")
print("      Saved: Historical_Product_Demand.csv")

# ══════════════════════════════════════════════
# STEP 2 — FEATURE ENGINEERING
# ══════════════════════════════════════════════
print("\n[2/6] Engineering features …")

df.sort_values(["product_code", "warehouse", "date"], inplace=True)
df.reset_index(drop=True, inplace=True)

df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["quarter"] = df["date"].dt.quarter
df["week"] = df["date"].dt.isocalendar().week.astype(int)
df["dayofyear"] = df["date"].dt.dayofyear

le_dict = {}
for col in ["product_code", "warehouse", "product_category"]:
    le = LabelEncoder()
    df[col + "_enc"] = le.fit_transform(df[col].astype(str))
    le_dict[col] = le

grp = df.groupby(["product_code", "warehouse"])["demand"]

for lag in [1, 2, 3, 6, 12]:
    df[f"lag_{lag}"] = grp.shift(lag)

for window in [3, 6, 12]:
    shifted = grp.shift(1)
    df[f"rolling_mean_{window}"] = shifted.transform(
        lambda x: x.rolling(window, min_periods=1).mean())
    df[f"rolling_std_{window}"] = shifted.transform(
        lambda x: x.rolling(window, min_periods=1).std().fillna(0))

df["rolling_max_3"] = grp.shift(1).transform(
    lambda x: x.rolling(3, min_periods=1).max())
df["rolling_min_3"] = grp.shift(1).transform(
    lambda x: x.rolling(3, min_periods=1).min())

df.dropna(inplace=True)
df.reset_index(drop=True, inplace=True)

FEATURE_COLS = [c for c in df.columns if
                c.endswith("_enc") or c.startswith("lag_") or
                c.startswith("rolling_") or
                c in ("year", "month", "week", "quarter", "dayofyear")]

X = df[FEATURE_COLS].values
y = df["demand"].values
print(f"      Features : {len(FEATURE_COLS)}  |  Samples : {len(X):,}")
print(
    f"      Target   : min={y.min():.0f}  max={y.max():.0f}  mean={y.mean():.0f}")

# ══════════════════════════════════════════════
# STEP 3 — TRAIN ENSEMBLE
# ══════════════════════════════════════════════
print("\n[3/6] Training XGBoost + LightGBM ensemble …")

xgb_params = dict(n_estimators=500, max_depth=6, learning_rate=0.05,
                  subsample=0.8, colsample_bytree=0.8,
                  reg_alpha=0.1, reg_lambda=1.0,
                  random_state=RANDOM_SEED, verbosity=0, n_jobs=-1)

lgb_params = dict(n_estimators=500, max_depth=6, learning_rate=0.05,
                  subsample=0.8, colsample_bytree=0.8,
                  reg_alpha=0.1, reg_lambda=1.0,
                  random_state=RANDOM_SEED, verbosity=-1, n_jobs=-1)

tscv = TimeSeriesSplit(n_splits=5)
oof_xgb = np.zeros(len(X))
oof_lgb = np.zeros(len(X))
first_test_start = None

for fold, (tr, te) in enumerate(tscv.split(X), 1):
    if first_test_start is None:
        first_test_start = te[0]

    m_xgb = xgb.XGBRegressor(**xgb_params)
    m_xgb.fit(X[tr], y[tr], eval_set=[(X[te], y[te])], verbose=False)
    oof_xgb[te] = np.maximum(0, m_xgb.predict(X[te]))

    m_lgb = lgb.LGBMRegressor(**lgb_params)
    m_lgb.fit(X[tr], y[tr],
              eval_set=[(X[te], y[te])],
              callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(-1)])
    oof_lgb[te] = np.maximum(0, m_lgb.predict(X[te]))

    y_te = y[te]
    ens_te = (oof_xgb[te] + oof_lgb[te]) / 2
    mape_f = float(np.mean(np.abs((y_te - ens_te) / np.maximum(y_te, 1))))
    rmse_f = float(np.sqrt(mean_squared_error(y_te, ens_te)))
    r2_f = float(r2_score(y_te, ens_te))
    print(
        f"      Fold {fold} | MAPE {mape_f*100:.2f}%  RMSE {rmse_f:.0f}  R² {r2_f:.4f}")

# Meta-learner
meta_X = np.column_stack([oof_xgb, oof_lgb])
meta_model = Ridge(alpha=1.0)
meta_model.fit(meta_X[first_test_start:], y[first_test_start:])

print("      Training final models on full data …")
final_xgb = xgb.XGBRegressor(**xgb_params)
final_xgb.fit(X, y, verbose=False)

final_lgb = lgb.LGBMRegressor(**lgb_params)
final_lgb.fit(X, y, callbacks=[lgb.log_evaluation(-1)])

# ══════════════════════════════════════════════
# STEP 4 — EVALUATE
# ══════════════════════════════════════════════
print("\n[4/6] Evaluating …")

y_val = y[first_test_start:]
ens_val = np.maximum(0, meta_model.predict(meta_X[first_test_start:]))

mape = float(np.mean(np.abs((y_val - ens_val) / np.maximum(y_val, 1))))
rmse = float(np.sqrt(mean_squared_error(y_val, ens_val)))
r2 = float(r2_score(y_val, ens_val))
acc = max(0.0, 1.0 - mape) * 100

print(f"\n  ┌──────────────────────────────┐")
print(f"  │  MAPE     : {mape*100:6.2f}%           │")
print(f"  │  RMSE     : {rmse:8.1f}           │")
print(f"  │  R²       : {r2:8.4f}           │")
print(f"  │  Accuracy : {acc:6.2f}%           │")
print(f"  └──────────────────────────────┘")

# ══════════════════════════════════════════════
# STEP 5 — FEATURE IMPORTANCE PLOT
# ══════════════════════════════════════════════
print("\n[5/6] Saving feature importance chart …")
fi = pd.Series(final_xgb.feature_importances_,
               index=FEATURE_COLS).sort_values(ascending=False)
plt.figure(figsize=(10, 5))
fi.head(15).plot(kind="bar", color="#7c6af7")
plt.title("Top-15 Feature Importances (XGBoost)", color="white")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
print("      Saved: feature_importance.png")

# ══════════════════════════════════════════════
# STEP 6 — SAVE MODEL BUNDLE
# ══════════════════════════════════════════════
print("\n[6/6] Saving model bundle …")

keep_cols = ["product_code", "warehouse",
             "product_category", "date", "demand"] + FEATURE_COLS
df_tail_save = df.tail(500)[keep_cols].reset_index(drop=True)

bundle = {
    "final_xgb": final_xgb,
    "final_lgb": final_lgb,
    "meta_model": meta_model,
    "le_dict": le_dict,
    "feature_cols": FEATURE_COLS,
    "metrics": {
        "mape":         round(mape, 6),
        "rmse":         round(rmse, 2),
        "r2":           round(max(0.0, r2), 4),
        "accuracy_pct": round(acc, 2),
    },
    "df_tail": df_tail_save,
    "all_products": sorted(df["product_code"].unique().tolist()),
    "all_warehouses": sorted(df["warehouse"].unique().tolist()),
    "all_categories": sorted(df["product_category"].unique().tolist()),
}
joblib.dump(bundle, "demand_model.pkl")
print(
    f"      Saved demand_model.pkl  ({os.path.getsize('demand_model.pkl')//1024} KB)")
print("\n  ✓  Done! Now run:  python predict_ui.py\n")
