import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import accuracy_score, confusion_matrix

# Load model and data
model = joblib.load("models/calibrated_ensemble.pkl")
test_df = pd.read_csv("data/processed/features_test.csv")

from src.model import FEATURE_COLS, align_features_for_model

# Prepare test data
available_cols = [c for c in FEATURE_COLS if c in test_df.columns]
X_test = test_df[available_cols].copy()
X_test = align_features_for_model(model, X_test)
X_test = X_test.fillna(X_test.median())
y_test = test_df["HOME_WIN"].values

# Get predictions - use optimal threshold from training
import json
threshold_path = "models/threshold.json"
if os.path.exists(threshold_path):
    with open(threshold_path) as f:
        threshold = json.load(f).get("threshold", 0.50)
else:
    threshold = 0.50
print(f"Using threshold: {threshold}")

probs = model.predict_proba(X_test)[:, 1]
preds = (probs >= threshold).astype(int)

# Add predictions to dataframe
test_df = test_df.copy()
test_df["PRED_HOME_WIN"] = preds
test_df["PRED_PROB"] = probs
test_df["CORRECT"] = (test_df["PRED_HOME_WIN"] == test_df["HOME_WIN"]).astype(int)
test_df["CONFIDENCE"] = np.abs(test_df["PRED_PROB"] - 0.5)

# Separate correct and incorrect predictions
correct = test_df[test_df["CORRECT"] == 1]
incorrect = test_df[test_df["CORRECT"] == 0]

print(f"Total games: {len(test_df)}")
print(f"Correct: {len(correct)} ({len(correct)/len(test_df)*100:.1f}%)")
print(f"Incorrect: {len(incorrect)} ({len(incorrect)/len(test_df)*100:.1f}%)")
print()

# Analyze by confidence
print("=== ERRORS BY CONFIDENCE ===")
for conf_low, conf_high, label in [(0, 0.05, "Low (<55%)"), (0.05, 0.15, "Medium (55-65%)"), (0.15, 0.5, "High (>65%)")]:
    subset = test_df[(test_df["CONFIDENCE"] >= conf_low) & (test_df["CONFIDENCE"] < conf_high)]
    if len(subset) > 0:
        acc = subset["CORRECT"].mean()
        print(f"{label}: {len(subset)} games, {acc*100:.1f}% accuracy")

# Analyze by home/away favorite
print("\n=== ERRORS BY FAVORITE TYPE ===")
# Home favorite = positive ELO diff
if "DIFF_ELO" in test_df.columns:
    home_fav = test_df[test_df["DIFF_ELO"] > 0]
    away_fav = test_df[test_df["DIFF_ELO"] < 0]
    neutral = test_df[test_df["DIFF_ELO"] == 0]
    
    print(f"Home favorite: {len(home_fav)} games, {home_fav['CORRECT'].mean()*100:.1f}% accuracy")
    print(f"Away favorite: {len(away_fav)} games, {away_fav['CORRECT'].mean()*100:.1f}% accuracy")

# Analyze by rest days
print("\n=== ERRORS BY REST DIFFERENTIAL ===")
for col in ["DIFF_REST_DAYS", "HOME_REST_DAYS", "AWAY_REST_DAYS"]:
    if col in test_df.columns:
        rest_col = test_df[col]
        if col == "DIFF_REST_DAYS":
            # Home team has more rest
            more_rest = test_df[rest_col > 0]
            less_rest = test_df[rest_col < 0]
            equal = test_df[rest_col == 0]
            print(f"Home more rest: {len(more_rest)} games, {more_rest['CORRECT'].mean()*100:.1f}% acc")
            print(f"Home less rest: {len(less_rest)} games, {less_rest['CORRECT'].mean()*100:.1f}% acc")
            print(f"Equal rest: {len(equal)} games, {equal['CORRECT'].mean()*100:.1f}% acc")
        break

# Analyze by back-to-back
print("\n=== ERRORS BY BACK-TO-BACK ===")
for col in ["HOME_IS_B2B", "AWAY_IS_B2B"]:
    if col in test_df.columns:
        b2b = test_df[test_df[col] == 1]
        not_b2b = test_df[test_df[col] == 0]
        print(f"{col}=1: {len(b2b)} games, {b2b['CORRECT'].mean()*100:.1f}% accuracy")
        print(f"{col}=0: {len(not_b2b)} games, {not_b2b['CORRECT'].mean()*100:.1f}% accuracy")

# Analyze by playoff vs regular
print("\n=== ERRORS BY GAME TYPE ===")
if "IS_PLAYOFF" in test_df.columns:
    playoff = test_df[test_df["IS_PLAYOFF"] == 1]
    regular = test_df[test_df["IS_PLAYOFF"] == 0]
    print(f"Playoff: {len(playoff)} games, {playoff['CORRECT'].mean()*100:.1f}% accuracy")
    print(f"Regular: {len(regular)} games, {regular['CORRECT'].mean()*100:.1f}% accuracy")

# Analyze by ELO gap magnitude
print("\n=== ERRORS BY ELO GAP ===")
if "DIFF_ELO" in test_df.columns:
    test_df["ELO_GAP_ABS"] = np.abs(test_df["DIFF_ELO"])
    for gap_low, gap_high, label in [(0, 50, "Close (<50)"), (50, 100, "Medium (50-100)"), (100, 200, "Large (100-200)"), (200, 1000, "Huge (>200)")]:
        subset = test_df[(test_df["ELO_GAP_ABS"] >= gap_low) & (test_df["ELO_GAP_ABS"] < gap_high)]
        if len(subset) > 0:
            acc = subset["CORRECT"].mean()
            print(f"{label}: {len(subset)} games, {acc*100:.1f}% accuracy")

# Find the worst error patterns
print("\n=== MOST COMMON ERROR PATTERNS ===")
print("Games where model was MOST confident but WRONG:")
confident_errors = incorrect.nlargest(10, "CONFIDENCE")
for _, row in confident_errors.iterrows():
    home = row.get("HOME_TEAM_ABBREVIATION", "?")
    away = row.get("AWAY_TEAM_ABBREVIATION", "?")
    prob = row["PRED_PROB"]
    actual = "Home" if row["HOME_WIN"] == 1 else "Away"
    print(f"  {away} @ {home}: Predicted {prob*100:.1f}% home win, Actual: {actual} won")

# Deep dive on away favorite errors
print("\n=== AWAY FAVORITE ANALYSIS (KEY FINDING) ===")
if "DIFF_ELO" in test_df.columns:
    away_fav = test_df[test_df["DIFF_ELO"] < 0].copy()
    away_fav["AWAY_FAV_STRENGTH"] = -away_fav["DIFF_ELO"]  # positive = stronger away fav
    
    # Break down by strength of away favorite
    for gap_low, gap_high, label in [(0, 50, "Slight away fav (0-50)"), (50, 100, "Moderate away fav (50-100)"), (100, 200, "Strong away fav (100-200)"), (200, 1000, "Huge away fav (>200)")]:
        subset = away_fav[(away_fav["AWAY_FAV_STRENGTH"] >= gap_low) & (away_fav["AWAY_FAV_STRENGTH"] < gap_high)]
        if len(subset) > 0:
            acc = subset["CORRECT"].mean()
            home_win_rate = subset["HOME_WIN"].mean()
            pred_home_rate = subset["PRED_HOME_WIN"].mean()
            print(f"{label}: {len(subset)} games, {acc*100:.1f}% acc, actual home win: {home_win_rate*100:.1f}%, pred home: {pred_home_rate*100:.1f}%")
    
    # Check if model overrates home advantage for away favorites
    away_fav_errors = away_fav[away_fav["CORRECT"] == 0]
    # Error where model predicted home win but away won (model overrated home)
    overrated_home = away_fav_errors[(away_fav_errors["PRED_HOME_WIN"] == 1) & (away_fav_errors["HOME_WIN"] == 0)]
    # Error where model predicted away win but home won (model underrated home)
    underrated_home = away_fav_errors[(away_fav_errors["PRED_HOME_WIN"] == 0) & (away_fav_errors["HOME_WIN"] == 1)]
    print(f"\nAway favorite error breakdown:")
    print(f"  Overrated home (pred home, actual away): {len(overrated_home)}")
    print(f"  Underrated home (pred away, actual home): {len(underrated_home)}")

# Analyze interaction: B2B + favorite status
print("\n=== B2B + FAVORITE INTERACTIONS ===")
if "DIFF_ELO" in test_df.columns and "HOME_IS_B2B" in test_df.columns:
    # Home favorite on B2B
    hf_b2b = test_df[(test_df["DIFF_ELO"] > 0) & (test_df["HOME_IS_B2B"] == 1)]
    hf_no_b2b = test_df[(test_df["DIFF_ELO"] > 0) & (test_df["HOME_IS_B2B"] == 0)]
    print(f"Home favorite + Home B2B: {len(hf_b2b)} games, {hf_b2b['CORRECT'].mean()*100:.1f}% acc")
    print(f"Home favorite + Home rested: {len(hf_no_b2b)} games, {hf_no_b2b['CORRECT'].mean()*100:.1f}% acc")
    
    # Away favorite with away B2B
    af_away_b2b = test_df[(test_df["DIFF_ELO"] < 0) & (test_df["AWAY_IS_B2B"] == 1)]
    af_away_rested = test_df[(test_df["DIFF_ELO"] < 0) & (test_df["AWAY_IS_B2B"] == 0)]
    print(f"Away favorite + Away B2B: {len(af_away_b2b)} games, {af_away_b2b['CORRECT'].mean()*100:.1f}% acc")
    print(f"Away favorite + Away rested: {len(af_away_rested)} games, {af_away_rested['CORRECT'].mean()*100:.1f}% acc")

# Check prediction calibration
print("\n=== CALIBRATION CHECK ===")
for prob_low, prob_high in [(0.3, 0.4), (0.4, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9)]:
    subset = test_df[(test_df["PRED_PROB"] >= prob_low) & (test_df["PRED_PROB"] < prob_high)]
    if len(subset) > 0:
        actual = subset["HOME_WIN"].mean()
        expected = (prob_low + prob_high) / 2
        print(f"Predicted {prob_low*100:.0f}-{prob_high*100:.0f}%: {len(subset)} games, actual home win: {actual*100:.1f}%")

# Save full error analysis
incorrect.to_csv("reports/error_analysis.csv", index=False)
print("\nFull error details saved to reports/error_analysis.csv")
