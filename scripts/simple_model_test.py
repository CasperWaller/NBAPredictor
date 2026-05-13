import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, roc_auc_score
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier

# Load data
train_df = pd.read_csv("data/processed/features_train.csv")
test_df = pd.read_csv("data/processed/features_test.csv")

from src.model import FEATURE_COLS

# Prepare features
available_cols = [c for c in FEATURE_COLS if c in train_df.columns]
X_train = train_df[available_cols].copy()
y_train = train_df["HOME_WIN"].values
X_test = test_df[available_cols].copy()
y_test = test_df["HOME_WIN"].values

# Simple preprocessing
imputer = SimpleImputer(strategy='median')
scaler = StandardScaler()

X_train_imp = imputer.fit_transform(X_train)
X_train_scaled = scaler.fit_transform(X_train_imp)
X_test_imp = imputer.transform(X_test)
X_test_scaled = scaler.transform(X_test_imp)

print(f"Training samples: {len(X_train)}")
print(f"Test samples: {len(X_test)}")
print(f"Features: {len(available_cols)}")

# Test 1: Single LightGBM with strong regularization
print("\n=== Testing Single LightGBM ===")
lgbm = lgb.LGBMClassifier(
    n_estimators=500,
    learning_rate=0.02,
    max_depth=4,
    num_leaves=15,
    min_child_samples=50,
    reg_alpha=1.0,
    reg_lambda=1.0,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    verbose=-1
)
lgbm.fit(X_train_scaled, y_train)
lgbm_probs = lgbm.predict_proba(X_test_scaled)[:, 1]
lgbm_auc = roc_auc_score(y_test, lgbm_probs)

# Try multiple thresholds
for t in [0.48, 0.50, 0.52, 0.54, 0.56]:
    acc = accuracy_score(y_test, (lgbm_probs >= t).astype(int))
    print(f"  T={t:.2f}: Accuracy {acc*100:.2f}%")
print(f"  ROC-AUC: {lgbm_auc:.4f}")

# Test 2: Single XGBoost with strong regularization  
print("\n=== Testing Single XGBoost ===")
xgbm = xgb.XGBClassifier(
    n_estimators=500,
    learning_rate=0.02,
    max_depth=4,
    min_child_weight=50,
    reg_alpha=1.0,
    reg_lambda=1.0,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    eval_metric='logloss',
    verbosity=0
)
xgbm.fit(X_train_scaled, y_train)
xgb_probs = xgbm.predict_proba(X_test_scaled)[:, 1]
xgb_auc = roc_auc_score(y_test, xgb_probs)

for t in [0.48, 0.50, 0.52, 0.54, 0.56]:
    acc = accuracy_score(y_test, (xgb_probs >= t).astype(int))
    print(f"  T={t:.2f}: Accuracy {acc*100:.2f}%")
print(f"  ROC-AUC: {xgb_auc:.4f}")

# Test 3: Simple average of the two
print("\n=== Testing Simple Average ===")
avg_probs = (lgbm_probs + xgb_probs) / 2
avg_auc = roc_auc_score(y_test, avg_probs)

for t in [0.48, 0.50, 0.52, 0.54, 0.56]:
    acc = accuracy_score(y_test, (avg_probs >= t).astype(int))
    print(f"  T={t:.2f}: Accuracy {acc*100:.2f}%")
print(f"  ROC-AUC: {avg_auc:.4f}")

# Test 4: CatBoost (often best on tabular)
print("\n=== Testing CatBoost ===")
catb = CatBoostClassifier(
    iterations=500,
    learning_rate=0.02,
    depth=4,
    l2_leaf_reg=5,
    random_seed=42,
    verbose=False
)
catb.fit(X_train_scaled, y_train)
cat_probs = catb.predict_proba(X_test_scaled)[:, 1]
cat_auc = roc_auc_score(y_test, cat_probs)

for t in [0.48, 0.50, 0.52, 0.54, 0.56]:
    acc = accuracy_score(y_test, (cat_probs >= t).astype(int))
    print(f"  T={t:.2f}: Accuracy {acc*100:.2f}%")
print(f"  ROC-AUC: {cat_auc:.4f}")

# Best result
print("\n=== SUMMARY ===")
print(f"LightGBM AUC: {lgbm_auc:.4f}")
print(f"XGBoost AUC: {xgb_auc:.4f}")
print(f"CatBoost AUC: {cat_auc:.4f}")
print(f"Simple Avg AUC: {avg_auc:.4f}")
print(f"Current ensemble AUC: ~0.744")
