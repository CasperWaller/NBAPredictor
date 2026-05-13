"""Feature Importance Analysis for NBA Predictor.

Computes feature importance using:
1. LightGBM/XGBoost native feature_importances_
2. Permutation importance on the calibrated ensemble
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import joblib
from sklearn.inspection import permutation_importance

from src.model import FEATURE_COLS, align_features_for_model

print("Loading model and data...")
model = joblib.load("models/calibrated_ensemble.pkl")
train_df = pd.read_csv("data/processed/features_train.csv")
test_df = pd.read_csv("data/processed/features_test.csv")

print(f"Train samples: {len(train_df)}, Test samples: {len(test_df)}")

# Get feature columns actually available
available_cols = [c for c in FEATURE_COLS if c in test_df.columns]
missing_cols = [c for c in FEATURE_COLS if c not in test_df.columns]
print(f"Available features: {len(available_cols)}, Missing: {len(missing_cols)}")
if missing_cols:
    print(f"  Missing: {missing_cols}")

# Prepare test data
X_test = test_df[available_cols].copy()
X_test = align_features_for_model(model, X_test)
y_test = test_df["HOME_WIN"]

# Calculate NaN rates for each feature
nan_rates = X_test.isna().mean()
print(f"\nFeatures with >50% NaN rate: {(nan_rates > 0.5).sum()}")
print(f"Features with >30% NaN rate: {(nan_rates > 0.3).sum()}")

# Fill NaN with median for importance calculation
X_test_filled = X_test.fillna(X_test.median())

print("\n" + "="*60)
print("STEP 1: Extract native importance from tree-based models")
print("="*60)

# Access the ensemble structure
calibrated = model
ensemble = calibrated.ensemble  # EnsembleClassifier
estimators = ensemble.estimators  # list of GridSearchCV/OptunaSearchCV

native_importance_dfs = []

for i, est in enumerate(estimators):
    best = est.best_estimator_ if hasattr(est, 'best_estimator_') else est
    
    # Check if it's a pipeline with a clf step
    if hasattr(best, 'named_steps') and 'clf' in best.named_steps:
        clf = best.named_steps['clf']
    else:
        clf = best
    
    model_name = type(clf).__name__
    
    if hasattr(clf, 'feature_importances_'):
        imp = clf.feature_importances_
        # Need to get the feature names that the model was trained on
        if hasattr(best, 'feature_names_in_'):
            feat_names = list(best.feature_names_in_)
        elif hasattr(est, 'feature_names_in_'):
            feat_names = list(est.feature_names_in_)
        else:
            feat_names = list(X_test.columns)
        
        if len(imp) == len(feat_names):
            df_imp = pd.DataFrame({
                'feature': feat_names,
                f'{model_name}_importance': imp
            })
            native_importance_dfs.append(df_imp)
            print(f"  {model_name}: extracted {len(imp)} feature importances")
        else:
            print(f"  {model_name}: feature count mismatch ({len(imp)} vs {len(feat_names)})")
    else:
        print(f"  {model_name}: no feature_importances_ attribute")

# Merge native importances if we have any
if native_importance_dfs:
    native_df = native_importance_dfs[0]
    for df in native_importance_dfs[1:]:
        native_df = native_df.merge(df, on='feature', how='outer')
    
    # Calculate mean native importance
    imp_cols = [c for c in native_df.columns if c != 'feature']
    native_df['native_mean'] = native_df[imp_cols].mean(axis=1)
    native_df = native_df.sort_values('native_mean', ascending=False)
    print(f"\nNative importance (top 20):")
    print(native_df.head(20).to_string(index=False))
else:
    native_df = None
    print("No native importance extracted")

print("\n" + "="*60)
print("STEP 2: Permutation Importance (may take a few minutes)")
print("="*60)

# Manual permutation importance since CalibratedEnsemble doesn't have fit()
def manual_permutation_importance(model, X, y, n_repeats=10, random_state=42):
    """Compute permutation importance manually."""
    rng = np.random.RandomState(random_state)
    
    # Baseline accuracy
    baseline_preds = model.predict(X)
    baseline_acc = (baseline_preds == y.values).mean()
    print(f"Baseline test accuracy: {baseline_acc:.4f}")
    
    importances = np.zeros((len(X.columns), n_repeats))
    
    for i, col in enumerate(X.columns):
        if i % 20 == 0:
            print(f"  Processing feature {i+1}/{len(X.columns)}: {col}")
        
        X_permuted = X.copy()
        for r in range(n_repeats):
            # Shuffle this column
            X_permuted[col] = rng.permutation(X[col].values)
            perm_preds = model.predict(X_permuted)
            perm_acc = (perm_preds == y.values).mean()
            importances[i, r] = baseline_acc - perm_acc
        
        # Reset for next feature
        X_permuted[col] = X[col].values
    
    return {
        'importances_mean': importances.mean(axis=1),
        'importances_std': importances.std(axis=1)
    }

print("Computing permutation importance with n_repeats=10...")
perm_imp = manual_permutation_importance(model, X_test_filled, y_test, n_repeats=10)

perm_df = pd.DataFrame({
    'feature': X_test_filled.columns,
    'perm_importance_mean': perm_imp['importances_mean'],
    'perm_importance_std': perm_imp['importances_std']
}).sort_values('perm_importance_mean', ascending=False)

print(f"\nPermutation importance (all {len(perm_df)} features):")
print(perm_df.to_string(index=False))

print("\n" + "="*60)
print("STEP 3: Combine and save results")
print("="*60)

# Merge all importance metrics
final_df = perm_df.copy()

# Add NaN rate
final_df['nan_rate'] = final_df['feature'].map(nan_rates)

# Add native importance if available
if native_df is not None:
    final_df = final_df.merge(
        native_df[['feature', 'native_mean']], 
        on='feature', 
        how='left'
    )
else:
    final_df['native_mean'] = np.nan

# Calculate coefficient of variation (instability metric)
final_df['cv'] = final_df['perm_importance_std'] / (final_df['perm_importance_mean'].abs() + 1e-6)

# Sort by permutation importance
final_df = final_df.sort_values('perm_importance_mean', ascending=False)

# Save to CSV
os.makedirs("reports", exist_ok=True)
final_df.to_csv("reports/feature_importance.csv", index=False)
print(f"Saved to reports/feature_importance.csv")

print("\n" + "="*60)
print("SUMMARY: Feature Importance Rankings")
print("="*60)

print("\n--- TOP 20 Most Important Features ---")
top20 = final_df.head(20)
for i, row in enumerate(top20.itertuples(), 1):
    print(f"{i:2d}. {row.feature:45s} perm={row.perm_importance_mean:+.5f} (±{row.perm_importance_std:.5f}) nan={row.nan_rate:.1%}")

print("\n--- BOTTOM 30 Features (candidates for removal) ---")
bottom30 = final_df.tail(30).iloc[::-1]  # Reverse to show worst first
for i, row in enumerate(bottom30.itertuples(), 1):
    print(f"{i:2d}. {row.feature:45s} perm={row.perm_importance_mean:+.5f} (±{row.perm_importance_std:.5f}) nan={row.nan_rate:.1%}")

# Identify features to potentially remove
print("\n--- FEATURES WITH NEGATIVE OR NEAR-ZERO IMPORTANCE (<0.001) ---")
low_importance = final_df[final_df['perm_importance_mean'] < 0.001]
print(f"Found {len(low_importance)} features with importance < 0.001")
for row in low_importance.itertuples():
    print(f"  {row.feature:45s} perm={row.perm_importance_mean:+.5f}")

print("\n--- FEATURES WITH HIGH NaN RATE (>30%) ---")
high_nan = final_df[final_df['nan_rate'] > 0.3]
print(f"Found {len(high_nan)} features with >30% NaN rate")
for row in high_nan.itertuples():
    print(f"  {row.feature:45s} nan={row.nan_rate:.1%} perm={row.perm_importance_mean:+.5f}")

print("\n--- UNSTABLE FEATURES (high CV) ---")
unstable = final_df[final_df['cv'] > 2.0].sort_values('cv', ascending=False)
print(f"Found {len(unstable)} features with CV > 2.0")
for row in unstable.head(20).itertuples():
    print(f"  {row.feature:45s} CV={row.cv:.2f} perm={row.perm_importance_mean:+.5f}")

print("\nDone!")
