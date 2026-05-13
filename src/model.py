import json
import os
import warnings
import numpy as np
import joblib
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit, KFold, GridSearchCV, cross_val_predict

# Optional: Optuna for Bayesian hyperparameter search over wider continuous spaces.
# Falls back to GridSearchCV if not installed.
try:
    import optuna
    from optuna.integration import OptunaSearchCV
    from optuna.distributions import FloatDistribution, IntDistribution, CategoricalDistribution
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    _OPTUNA_AVAILABLE = True
except ImportError:
    _OPTUNA_AVAILABLE = False

MODEL_PATH = os.path.join("models", "best_model.pkl")
ENSEMBLE_PATH = os.path.join("models", "ensemble.pkl")
STACKING_PATH = os.path.join("models", "stacking_ensemble.pkl")
CALIBRATED_ENSEMBLE_PATH = os.path.join("models", "calibrated_ensemble.pkl")
PLAYOFF_MODEL_PATH = os.path.join("models", "playoff_model.pkl")

FEATURE_COLS = [
    # ==========================================================================
    # PRUNED FEATURE SET (May 2026)
    # Removed ~75 low-importance features based on permutation importance analysis.
    # See reports/feature_importance.csv for full analysis.
    # ==========================================================================
    
    # Core ELO ratings — DIFF_ELO is the #1 feature (perm=0.034)
    "DIFF_ELO",
    "HOME_ELO",
    "AWAY_ELO",
    
    # Win percentage differentials (keep 10-game, drop 3 and 5 window - redundant)
    "DIFF_WIN_PCT_10",  # perm=0.0032
    
    # Roster depth — top 3-5 features by importance
    "HOME_ROSTER_DEPTH_PIE",  # perm=0.0070
    "DIFF_ROSTER_DEPTH_PIE",  # perm=0.0051
    
    # Paint scoring — strong signal
    "DIFF_OPP_PTS_PAINT_10",  # perm=0.0079
    "AWAY_PTS_PAINT_ROLL_10",  # perm=0.0034
    "DIFF_PTS_PAINT_10",  # perm=0.0018
    "HOME_PTS_PAINT_ROLL_10",  # perm=0.0007
    
    # Lineup and star features — mixed but some strong
    "AWAY_LINEUP_STAR_SCORE",  # perm=0.0039
    "HOME_LINEUP_PIE_ROLL_10",  # perm=0.0037
    "DIFF_STAR_IMPACT_SCORE",  # perm=0.0032
    "AWAY_LINEUP_PIE_ROLL_10",  # perm=0.0017
    "AWAY_STAR_MIN_PCT",  # perm=0.0018
    
    # Form and momentum
    "HOME_WIN_PCT_ROLL_10",  # perm=0.0031
    "HOME_PLUS_MINUS_ROLL_10",  # perm=0.0030
    "HOME_NET_RATING_MOMENTUM",  # perm=0.0027
    "AWAY_PLUS_MINUS_ROLL_5",  # perm=0.0026
    "AWAY_NET_RATING_ROLL_3",  # perm=0.0025
    "AWAY_WIN_PCT_ROLL_3",  # perm=0.0024
    "HOME_WIN_PCT_EWMA_10",  # perm=0.0024
    "AWAY_NET_RATING_EWMA_10",  # perm=0.0022
    "AWAY_PLUS_MINUS_ROLL_10",  # perm=0.0016
    "DIFF_NET_RATING_3",  # perm=0.0016
    "AWAY_WIN_PCT_ROLL_10",  # perm=0.0012
    "DIFF_NET_RATING_MOMENTUM",  # perm=0.0012
    "AWAY_NET_RATING_HEALTHY_ROLL_5",  # perm=0.0028
    "AWAY_WIN_PCT_HEALTHY_ROLL_5",  # perm=0.0010
    
    # Schedule and fatigue — keep only proven ones
    "HOME_IS_B2B",  # perm=0.0030
    "HOME_SOS_ROLL_10",  # perm=0.0027
    "DIFF_PLAYER_MIN_LOAD_7D",  # perm=0.0015
    "AWAY_PLAYER_MIN_LOAD_7D",  # perm=0.0009
    "AWAY_LOSS_STREAK",  # perm=0.0009
    
    # Defensive stats
    "DIFF_STL_10",  # perm=0.0029
    "DIFF_BLK_10",  # perm=0.0021
    "DIFF_FG3_PCT_10",  # perm=0.0020
    "DIFF_DREB_PCT_10",  # perm=0.0018
    "DIFF_DEF_RATING_10",  # perm=0.0018
    "DIFF_OREB_PCT_10",  # perm=0.0015
    
    # Travel and venue
    "AWAY_TRAVEL_MILES",  # perm=0.0024
    "DIFF_PTS_2ND_CHANCE_10",  # perm=0.0024
    "AWAY_TIME_ZONE_DELTA",  # perm=0.0018
    "DIFF_OPP_PTS_FB_10",  # perm=0.0018
    "AWAY_IS_ALTITUDE_VENUE",  # perm=0.0014
    "HOME_TRAVEL_MILES",  # perm=0.0014
    "AWAY_TRAVEL_MILES_ROLL_3",  # perm=0.0013
    "DIFF_TRAVEL_MILES_3",  # perm=0.0016
    
    # Estimated ratings (pre-season priors)
    "DIFF_E_NET_RATING",  # perm=0.0024
    "DIFF_E_DEF_RATING",  # perm=0.0020
    "AWAY_E_OFF_RATING",  # perm=0.0020
    "DIFF_E_OFF_RATING",  # perm=0.0012
    "HOME_E_NET_RATING",  # perm=0.0013
    
    # EWMA and rating differentials
    "DIFF_NET_RATING_EWMA_10",  # perm=0.0018
    "DIFF_H_WIN_RATE_10",  # perm=0.0018
    "DIFF_SOS_10",  # perm=0.0017
    "HOME_OFF_RATING_ROLL_10",  # perm=0.0016
    "AWAY_PYTH_WIN_PCT_ROLL_10",  # perm=0.0016
    "AWAY_PACE_ROLL_10",  # perm=0.0016
    "HOME_PACE_ROLL_10",  # perm=0.0016
    "AWAY_EFG_PCT_ROLL_10",  # perm=0.0016
    "AWAY_PIE_ROLL_10",  # perm=0.0017
    "AWAY_NET_RATING_MOMENTUM",  # perm=0.0017
    "AWAY_OFF_RATING_MOMENTUM",  # perm=0.0016
    "AWAY_STAR_IMPACT_SCORE",  # perm=0.0016
    
    # Clutch performance
    "HOME_CLUTCH_WIN_RATE_10",  # perm=0.0016
    "AWAY_CLUTCH_WIN_RATE_10",  # perm=0.0014
    
    # Away/Home context (reduced)
    "HOME_EFG_PCT_ROLL_10",  # perm=0.0011
    "HOME_PTS_FB_ROLL_10",  # perm=0.0013
    "DIFF_A_WIN_RATE_10",  # perm=0.0013
    "AWAY_MUST_WIN",  # perm=0.0013
    "AWAY_ROAD_TRIP_LEN",  # perm=0.0011
    "DIFF_WIN_PCT_EWMA_10",  # perm=0.0011
    "DIFF_PTS_OFF_TOV_10",  # perm=0.0009
    "DIFF_NET_RATING_HEALTHY_ROLL_5",  # perm=0.0009
    "AWAY_E_NET_RATING",  # perm=0.0009
    "AWAY_SOS_ROLL_10",  # perm=0.0009
    "DIFF_PACE_10",  # perm=0.0009
    "DIFF_DEF_RATING_5",  # perm=0.0009
    "AWAY_PTS_FB_ROLL_10",  # perm=0.0009
    "HOME_TRAVEL_MILES_ROLL_3",  # perm=0.0009
    "DIFF_MUST_WIN",  # perm=0.0008
    "HOME_IS_ALTITUDE_GAME",  # perm=0.0008
    
    # Playoff context (kept despite low importance - theoretically important)
    "SERIES_GAME_NUM",  # perm=0.0007
    "IS_PLAYOFF",  # perm=-0.0005 (kept for theoretical importance)
    "HOME_SERIES_WINS",  # perm=0.0001
    
    # Interactions (keep only top one)
    "INT_PLAYOFF_X_ELO",  # perm=0.0003
    
    # Seasonal context
    "SEASON_PHASE",  # perm=0.0004
    
    # =========================================================================
    # PRUNED FEATURES (commented out) — low/negative permutation importance
    # =========================================================================
    # Vegas lines: 100% NaN in test set
    # "HOME_SPREAD",  # Pruned: 100% NaN
    # "HOME_OPEN_SPREAD",  # Pruned: 100% NaN
    # "SPREAD_MOVEMENT",  # Pruned: 100% NaN
    # "OVER_UNDER",  # Pruned: 100% NaN
    # "HOME_COVER_PCT_ROLL_10", "AWAY_COVER_PCT_ROLL_10", "DIFF_COVER_PCT_10",  # Pruned: 100% NaN
    
    # RAPTOR features: 100% NaN in test set
    # "HOME_TEAM_RAPTOR_SUM", "AWAY_TEAM_RAPTOR_SUM", "DIFF_TEAM_RAPTOR_SUM",  # Pruned: 100% NaN
    # "HOME_STAR_RAPTOR", "AWAY_STAR_RAPTOR", "DIFF_STAR_RAPTOR",  # Pruned: 100% NaN
    
    # Referee features: 93.5% NaN
    # "REF_HOME_WIN_RATE",  # Pruned: 93.5% NaN, perm=-0.0005
    # "REF_HOME_WIN_RATE_STD",  # Pruned: 93.5% NaN
    
    # Redundant rolling windows (keeping 10-game only, dropping 3 and 5)
    # "DIFF_OFF_RATING_10",  # Pruned: perm=-0.0016
    # "DIFF_OFF_RATING_5",  # Pruned: perm=-0.00008
    # "DIFF_OFF_RATING_3",  # Pruned: perm=0.0006
    # "DIFF_NET_RATING_10",  # Pruned: perm=-0.0010
    # "DIFF_NET_RATING_5",  # Pruned: perm=0.0007
    # "DIFF_WIN_PCT_5",  # Pruned: perm=-0.0013
    # "DIFF_WIN_PCT_3",  # Pruned: perm=0.00008
    # "DIFF_EFG_PCT_10",  # Pruned: perm=-0.0006
    # "DIFF_EFG_PCT_5",  # Pruned: perm=0.0012
    # "DIFF_EFG_PCT_3",  # Pruned: perm=0.0005
    # "HOME_WIN_PCT_ROLL_5",  # Pruned: perm=-0.0005
    # "HOME_WIN_PCT_ROLL_3",  # Pruned: perm=-0.0002
    # "AWAY_WIN_PCT_ROLL_5",  # Pruned: perm=0.0007
    # "HOME_NET_RATING_ROLL_10",  # Pruned: perm=0.0007
    # "HOME_NET_RATING_ROLL_3",  # Pruned: perm=-0.0002
    # "HOME_DEF_RATING_ROLL_10",  # Pruned: perm=0.0006
    # "AWAY_NET_RATING_ROLL_10",  # Pruned: perm=-0.0003
    # "AWAY_DEF_RATING_ROLL_10",  # Pruned: perm=0.0002
    # "AWAY_OFF_RATING_ROLL_10",  # Pruned: perm=0.0005
    # "HOME_PLUS_MINUS_ROLL_5",  # Pruned: perm=-0.0009
    
    # Negative importance features
    # "DIFF_OFF_RATING_MOMENTUM",  # Pruned: perm=-0.0006
    # "DIFF_TS_PCT_10",  # Pruned: perm=-0.0015
    # "DIFF_TM_TOV_PCT_10",  # Pruned: perm=0.0003
    # "DIFF_AST_RATIO_10",  # Pruned: perm=0.00008
    # "DIFF_PIE_10",  # Pruned: perm=-0.0012
    # "DIFF_REST_DAYS",  # Pruned: perm=-0.0008
    # "DIFF_WIN_STREAK",  # Pruned: perm=0.0004
    # "DIFF_LOSS_STREAK",  # Pruned: perm=0.0003
    # "DIFF_ROAD_TRIP_LEN",  # Pruned: perm=-0.0005
    # "DIFF_STAR_ACTIVE",  # Pruned: perm=-0.0005
    # "DIFF_STAR_MIN_PCT",  # Pruned: perm=0.0003 (high NaN rate 28%)
    # "DIFF_LINEUP_STAR_SCORE",  # Pruned: perm=-0.0007
    # "DIFF_LINEUP_PIE_10",  # Pruned: perm=-0.00008
    # "DIFF_NET_RATING_EWMA_5",  # Pruned: perm=0.0 (high variance)
    # "DIFF_OFF_RATING_EWMA_10",  # Pruned: perm=0.0003
    # "DIFF_WIN_PCT_EWMA_5",  # Pruned: perm=-0.0015
    # "DIFF_TOV_10",  # Pruned: perm=-0.0002
    # "DIFF_PYTH_WIN_PCT_10",  # Pruned: perm=-0.00008
    # "DIFF_NET_RATING_Z_10",  # Pruned: perm=0.0006
    # "DIFF_OFF_RATING_Z_10",  # Pruned: perm=-0.0010
    # "DIFF_PTS_FB_10",  # Pruned: perm=-0.00008
    # "DIFF_PLUS_MINUS_5",  # Pruned: perm=0.0007
    # "DIFF_PLUS_MINUS_10",  # Pruned: perm=0.0003
    # "DIFF_WIN_PCT_HEALTHY_ROLL_5",  # Pruned: perm=-0.0002
    # "DIFF_OPP_ADJ_NET_10",  # Pruned: perm=0.0005
    # "DIFF_OPP_ADJ_DEF_10",  # Pruned: perm=-0.0002
    # "DIFF_PLAYOFF_WIN_RATE",  # Pruned: perm=-0.0024 (most negative!)
    # "DIFF_CLUTCH_WIN_RATE_10",  # Pruned: perm=0.0006 (high NaN 19%)
    # "DIFF_IS_3IN4",  # Pruned: perm=0.0 (high variance)
    # "DIFF_TRAVEL_MILES",  # Pruned: perm=0.0002
    # "DIFF_TIME_ZONE_DELTA",  # Pruned: perm=0.0005
    
    # Home context pruned
    # "HOME_PIE_ROLL_10",  # Pruned: perm=0.0003
    # "HOME_H_WIN_RATE_ROLL_10",  # Pruned: perm=-0.0005
    # "HOME_REST_DAYS",  # Pruned: perm=0.00008
    # "HOME_WIN_STREAK",  # Pruned: perm=-0.0005
    # "HOME_GAME_NUM",  # Pruned: perm=0.0005
    # "HOME_STAR_ACTIVE",  # Pruned: perm=0.0002
    # "HOME_STAR_MIN_PCT",  # Pruned: perm=0.0005 (high NaN 16%)
    # "HOME_LINEUP_STAR_SCORE",  # Pruned: perm=-0.0005
    # "HOME_LOSS_STREAK",  # Pruned: perm=-0.0005
    # "HOME_ROAD_TRIP_LEN",  # Pruned: perm=-0.0002
    # "HOME_NET_RATING_EWMA_10",  # Pruned: perm=-0.0009
    # "HOME_NET_RATING_EWMA_5",  # Pruned: perm=0.0005
    # "HOME_OFF_RATING_EWMA_10",  # Pruned: perm=0.0004
    # "HOME_OFF_RATING_MOMENTUM",  # Pruned: perm=0.0005
    # "HOME_IS_3IN4",  # Pruned: perm=-0.0002
    # "HOME_NET_RATING_Z_ROLL_10",  # Pruned: perm=-0.0002
    # "HOME_PYTH_WIN_PCT_ROLL_10",  # Pruned: perm=0.0007
    # "HOME_NET_RATING_HEALTHY_ROLL_5",  # Pruned: perm=0.0007
    # "HOME_WIN_PCT_HEALTHY_ROLL_5",  # Pruned: perm=-0.0011
    # "HOME_OPP_ADJ_NET_10",  # Pruned: perm=-0.0005
    # "HOME_OPP_ADJ_DEF_10",  # Pruned: perm=-0.00008
    # "HOME_PO_H_WIN_RATE",  # Pruned: perm=-0.0011
    # "HOME_STAR_IMPACT_SCORE",  # Pruned: perm=-0.0002
    # "HOME_PLAYER_MIN_LOAD_7D",  # Pruned: perm=-0.0021 (2nd most negative!)
    # "HOME_TIME_ZONE_DELTA",  # Pruned: perm=0.0007
    # "HOME_E_OFF_RATING",  # Pruned: perm=0.0002
    # "HOME_E_DEF_RATING",  # Pruned: perm=0.0006
    
    # Away context pruned
    # "AWAY_WIN_PCT_EWMA_10",  # Pruned: perm=0.0002
    # "AWAY_OFF_RATING_EWMA_10",  # Pruned: perm=-0.0002
    # "AWAY_NET_RATING_EWMA_5",  # Pruned: perm=-0.0006
    # "AWAY_REST_DAYS",  # Pruned: perm=0.0005
    # "AWAY_IS_B2B",  # Pruned: perm=-0.0013
    # "AWAY_WIN_STREAK",  # Pruned: perm=0.0002
    # "AWAY_GAME_NUM",  # Pruned: perm=0.0006
    # "AWAY_STAR_ACTIVE",  # Pruned: perm=-0.0013
    # "AWAY_A_WIN_RATE_ROLL_10",  # Pruned: perm=0.0004
    # "AWAY_IS_3IN4",  # Pruned: perm=0.0004
    # "AWAY_NET_RATING_Z_ROLL_10",  # Pruned: perm=0.0006
    # "AWAY_ROSTER_DEPTH_PIE",  # Pruned: perm=0.0 (high variance)
    # "AWAY_OPP_ADJ_NET_10",  # Pruned: perm=0.0005
    # "AWAY_OPP_ADJ_DEF_10",  # Pruned: perm=-0.0006
    # "AWAY_PO_A_WIN_RATE",  # Pruned: perm=-0.0003
    # "AWAY_E_DEF_RATING",  # Pruned: perm=0.0002
    
    # Interaction terms pruned
    # "INT_ELO_X_FORM",  # Pruned: perm=0.0006 (high variance CV=3.4)
    # "INT_HOME_B2B_X_FORM",  # Pruned: perm=0.0003
    # "INT_SERIES_X_ELO",  # Pruned: perm=0.0002
    # "INT_STAR_X_FORM",  # Pruned: perm=-0.0010
    
    # Road favorite features (May 2026)
    # Error analysis showed model underestimates home upsets vs road favorites by ~30%
    # 172 errors where model predicted away (road fav) but home won, vs 46 inverse errors
    "ROAD_FAVORITE",  # Binary flag: 1 when away team has higher ELO
    "ROAD_FAV_STRENGTH",  # How much stronger road team is (continuous)
    "HOME_UPSET_POTENTIAL",  # log1p(road_fav_strength) - captures upset likelihood
    "HOME_FAV_B2B",  # Home favorite on back-to-back (5.8% accuracy drop observed)
    "BOTH_B2B",  # Both teams on B2B - fatigue may cancel out
    
    # Playoff context pruned
    # "AWAY_SERIES_WINS",  # Pruned: perm=-0.00008
    # "SERIES_LEAD",  # Pruned: perm=-0.00008
    # "HOME_MUST_WIN",  # Pruned: perm=0.0
    # "SERIES_HOME_LEVERAGE",  # Pruned: perm=0.0
    # "IS_ELIMINATION_GAME",  # Pruned: perm=-0.00008
    # "IS_BUBBLE_GAME",  # Pruned: perm=0.0
    
    # H2H and misc pruned
    # "HOME_H2H_WIN_RATE",  # Pruned: perm=0.0002
    # "PACE_MISMATCH",  # Pruned: perm=-0.0005
]

TARGET_COL = "HOME_WIN"

# Playoff-specific feature set: base features + within-series rolling stats
PLAYOFF_FEATURE_COLS = FEATURE_COLS + [
    "HOME_SERIES_OFF_RTG",
    "AWAY_SERIES_OFF_RTG",
    "HOME_SERIES_DEF_RTG",
    "AWAY_SERIES_DEF_RTG",
    "HOME_SERIES_NET_RTG",
    "AWAY_SERIES_NET_RTG",
    "DIFF_SERIES_NET_RTG",
    "HOME_SERIES_WIN_PCT",
    "AWAY_SERIES_WIN_PCT",
]


class StackingEnsemble:
    """2-level stacking: base model OOF predictions → meta-learner logistic regression."""

    def __init__(self, base_models: list, meta_learner):
        self.base_models = base_models
        self.meta_learner = meta_learner

    def _base_preds(self, X) -> np.ndarray:
        return np.column_stack([m.predict_proba(X)[:, 1] for m in self.base_models])

    def predict_proba(self, X) -> np.ndarray:
        return self.meta_learner.predict_proba(self._base_preds(X))

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class CalibratedEnsemble:
    """Ensemble with isotonic regression calibration fitted on OOF predictions.

    Using OOF probs for calibration is superior to a held-out slice because:
    - Every training sample contributes to calibration (not just the last 20%)
    - OOF predictions are truly out-of-sample for each fold's test data
    """

    def __init__(self, ensemble, calibrator: IsotonicRegression):
        self.ensemble = ensemble
        self.calibrator = calibrator

    def predict_proba(self, X) -> np.ndarray:
        raw = self.ensemble.predict_proba(X)[:, 1]
        cal = np.clip(self.calibrator.predict(raw), 0.0, 1.0)
        return np.column_stack([1.0 - cal, cal])

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class EnsembleClassifier:
    """Weighted average of predict_proba from multiple fitted estimators."""

    def __init__(self, estimators: list, weights: list = None):
        self.estimators = estimators
        self.weights = weights  # None → uniform

    def predict_proba(self, X) -> np.ndarray:
        probs = np.array([est.predict_proba(X) for est in self.estimators])
        if self.weights is not None:
            w = np.array(self.weights)[:, None, None]
            return (probs * w).sum(axis=0) / w.sum()
        return probs.mean(axis=0)

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def _make_lr_pipeline(C: float, penalty: str, l1_ratio: float = None) -> Pipeline:
    lr_kwargs = dict(
        C=C, penalty=penalty, solver="saga",
        max_iter=5000, class_weight="balanced", random_state=42,
    )
    if penalty == "elasticnet":
        lr_kwargs["l1_ratio"] = l1_ratio
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(**lr_kwargs)),
    ])


def _lr_heavy_pipeline() -> tuple:
    """Maximally regularized — relies on the few strongest signals."""
    pipeline = _make_lr_pipeline(C=0.001, penalty="l2")
    param_grid = {"clf__C": [0.0005, 0.001, 0.003]}
    return pipeline, param_grid, "LR-Heavy"


def _lr_medium_pipeline() -> tuple:
    """Balanced regularization — current best single model."""
    pipeline = _make_lr_pipeline(C=0.01, penalty="l2")
    param_grid = [
        {"clf__penalty": ["l2"], "clf__C": [0.005, 0.01, 0.02, 0.05]},
        {"clf__penalty": ["elasticnet"], "clf__C": [0.005, 0.01, 0.02],
         "clf__l1_ratio": [0.3, 0.5]},
    ]
    return pipeline, param_grid, "LR-Medium"


def _lr_sparse_pipeline() -> tuple:
    """High L1 ratio — automatic feature selection, zeroes correlated features."""
    pipeline = _make_lr_pipeline(C=0.01, penalty="elasticnet", l1_ratio=0.7)
    param_grid = {"clf__C": [0.005, 0.01, 0.02, 0.05], "clf__l1_ratio": [0.6, 0.7, 0.8]}
    return pipeline, param_grid, "LR-Sparse"


def _lr_light_pipeline() -> tuple:
    """Light regularization — uses the full feature set, more sensitive to recent patterns."""
    pipeline = _make_lr_pipeline(C=0.1, penalty="l2")
    param_grid = {"clf__C": [0.05, 0.1, 0.2, 0.5]}
    return pipeline, param_grid, "LR-Light"


def _lgbm_pipeline() -> tuple:
    """LightGBM — non-linear interactions, native NaN handling, no scaling required."""
    from lightgbm import LGBMClassifier
    pipeline = Pipeline([
        ("clf", LGBMClassifier(
            n_estimators=500, learning_rate=0.02,
            subsample=0.8, colsample_bytree=0.8,
            random_state=42, verbose=-1, n_jobs=-1,
        ))
    ])
    param_grid = {
        "clf__num_leaves":        [31, 63],
        "clf__min_child_samples": [30, 80],
        "clf__reg_alpha":         [0.0, 0.1],
    }
    return pipeline, param_grid, "LGBM"


def _mlp_pipeline() -> tuple:
    """Multi-layer perceptron — smooth decision boundaries, different inductive bias from trees."""
    from sklearn.neural_network import MLPClassifier
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            max_iter=400,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=15,
        ))
    ])
    param_grid = {
        "clf__alpha": [0.01, 0.1],
        "clf__learning_rate_init": [0.001, 0.005],
    }
    return pipeline, param_grid, "MLP"


def _xgb_pipeline() -> tuple:
    """XGBoost — different boosting algorithm, complementary to LGBM in ensemble."""
    from xgboost import XGBClassifier
    pipeline = Pipeline([
        ("clf", XGBClassifier(
            n_estimators=500, learning_rate=0.02,
            subsample=0.8, colsample_bytree=0.8,
            eval_metric="logloss", random_state=42,
            verbosity=0, n_jobs=-1,
        ))
    ])
    param_grid = {
        "clf__max_depth":    [4, 6],
        "clf__min_child_weight": [10, 30],
        "clf__reg_alpha":    [0.0, 0.5],
    }
    return pipeline, param_grid, "XGB"


def _catboost_pipeline() -> tuple:
    """CatBoost — ordered boosting with symmetric trees; more resistant to overfitting than LGBM/XGB.
    Requires imputation because CatBoost doesn't handle NaN natively via Pipeline."""
    from catboost import CatBoostClassifier
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", CatBoostClassifier(
            iterations=500, learning_rate=0.02,
            depth=6, random_seed=42,
            verbose=0, eval_metric="AUC",
            thread_count=-1,
        )),
    ])
    param_grid = {
        "clf__depth":        [4, 6],
        "clf__l2_leaf_reg":  [1, 5],
    }
    return pipeline, param_grid, "CatBoost"


# Models whose sklearn fit() does not accept sample_weight
_NO_SAMPLE_WEIGHT = {"MLP"}
# Only use Optuna for models with large/continuous parameter spaces
_OPTUNA_MODELS = {"LGBM", "XGB", "CatBoost", "MLP"}


def compute_recency_weights(train_df: pd.DataFrame, lam: float = 2.0) -> np.ndarray:
    """Exponential recency weights so recent games have more influence.

    weight_i = exp(λ × (date_i − min_date) / total_span)
    Normalised so mean weight = 1 (no change to effective sample size).
    λ=2.0 gives the most recent games ~7× the weight of the oldest.
    """
    if "GAME_DATE" not in train_df.columns:
        return np.ones(len(train_df))
    dates = pd.to_datetime(train_df["GAME_DATE"])
    t0, t1 = dates.min(), dates.max()
    span = max((t1 - t0).days, 1)
    weights = np.exp(lam * (dates - t0).dt.days / span)
    return (weights / weights.mean()).values


def _get_optuna_distributions(name: str) -> dict:
    """Return Optuna parameter distributions for the given model name.

    Covers a wider continuous space than the coarse GridSearch grids,
    especially beneficial for tree models with many interacting parameters.
    """
    if not _OPTUNA_AVAILABLE:
        return {}
    if name == "LGBM":
        return {
            "clf__num_leaves":        IntDistribution(20, 120),
            "clf__min_child_samples": IntDistribution(20, 100),
            "clf__reg_alpha":         FloatDistribution(0.0, 0.5),
            "clf__reg_lambda":        FloatDistribution(0.0, 1.0),
            "clf__learning_rate":     FloatDistribution(0.01, 0.05, log=True),
            "clf__colsample_bytree":  FloatDistribution(0.6, 1.0),
            "clf__subsample":         FloatDistribution(0.6, 1.0),
        }
    if name == "XGB":
        return {
            "clf__max_depth":        IntDistribution(3, 7),
            "clf__min_child_weight": IntDistribution(5, 50),
            "clf__reg_alpha":        FloatDistribution(0.0, 1.0),
            "clf__reg_lambda":       FloatDistribution(0.1, 5.0, log=True),
            "clf__learning_rate":    FloatDistribution(0.01, 0.05, log=True),
            "clf__colsample_bytree": FloatDistribution(0.6, 1.0),
            "clf__subsample":        FloatDistribution(0.6, 1.0),
        }
    if name == "CatBoost":
        return {
            "clf__depth":         IntDistribution(3, 7),
            "clf__l2_leaf_reg":   FloatDistribution(0.5, 10.0, log=True),
            "clf__learning_rate": FloatDistribution(0.01, 0.05, log=True),
            "clf__border_count":  IntDistribution(32, 128),
        }
    if name == "MLP":
        return {
            "clf__alpha":              FloatDistribution(1e-4, 1.0, log=True),
            "clf__learning_rate_init": FloatDistribution(1e-4, 1e-2, log=True),
            "clf__hidden_layer_sizes": CategoricalDistribution(
                [(64, 32), (128, 64), (64, 32, 16), (128,)]
            ),
        }
    return {}


def train_model(train_df: pd.DataFrame, n_optuna_trials: int = 50):
    available = [c for c in FEATURE_COLS if c in train_df.columns]
    missing = [c for c in FEATURE_COLS if c not in train_df.columns]
    if missing:
        print(f"  Warning: missing features (skipped): {missing}")

    X_train = train_df[available]
    y_train = train_df[TARGET_COL]

    # --- Recency sample weights: upweight recent games ---
    recency_weights = compute_recency_weights(train_df)
    print(f"  Recency weights: min={recency_weights.min():.2f}, "
          f"max={recency_weights.max():.2f}, mean={recency_weights.mean():.2f}")

    # --- Temporal validation slice (last 20% by date) for threshold & calibration ---
    # Using the most recent ~20% gives a distribution closer to the test season
    # than using all-years OOF ensemble probabilities.
    if "GAME_DATE" in train_df.columns:
        val_cutoff = pd.to_datetime(train_df["GAME_DATE"]).quantile(0.8)
        val_mask = (pd.to_datetime(train_df["GAME_DATE"]) >= val_cutoff).values
    else:
        n = len(train_df)
        val_mask = np.zeros(n, dtype=bool)
        val_mask[int(n * 0.8):] = True
    val_X = X_train[val_mask]
    val_y = y_train[val_mask]
    print(f"  Validation slice: {val_mask.sum()} games (last ~20% by date) "
          f"for threshold/calibration")

    tscv = TimeSeriesSplit(n_splits=5)
    candidates = [
        _lr_heavy_pipeline(),
        _lr_medium_pipeline(),
        _lr_sparse_pipeline(),
        _lr_light_pipeline(),
        _lgbm_pipeline(),
        _xgb_pipeline(),
        _catboost_pipeline(),
        _mlp_pipeline(),
    ]

    best_score = -1
    best_search = None
    best_name = None
    all_searches = []

    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)

    for pipeline, param_grid, name in candidates:
        print(f"\nTuning {name}...")
        # Skip sample_weight for models that don't support it (e.g. MLP)
        sw_params = ({} if name in _NO_SAMPLE_WEIGHT
                     else {"clf__sample_weight": recency_weights})
        optuna_dist = _get_optuna_distributions(name)
        if _OPTUNA_AVAILABLE and name in _OPTUNA_MODELS and optuna_dist:
            search = OptunaSearchCV(
                pipeline, optuna_dist, cv=tscv, scoring="roc_auc",
                n_trials=n_optuna_trials, n_jobs=-1, verbose=0,
                random_state=42,
            )
        else:
            search = GridSearchCV(
                pipeline, param_grid, cv=tscv,
                scoring="roc_auc", n_jobs=-1, verbose=0,
            )
        search.fit(X_train, y_train, **sw_params)
        all_searches.append(search)
        print(f"  Best CV AUC: {search.best_score_:.4f}  params: {search.best_params_}")

        if search.best_score_ > best_score:
            best_score = search.best_score_
            best_search = search
            best_name = name

    cv_scores = np.array([s.best_score_ for s in all_searches])
    # Near-uniform softmax weights: the AUC spread between members (~0.02) is
    # small enough that diversity benefit outweighs quality differentiation —
    # MLP/LGBM make different errors from the LR models, so averaging them in
    # cancels noise even though they individually score lower. The stacking
    # meta-learner (trained separately) handles adaptive weighting optimally.
    exp_scores = np.exp(cv_scores - cv_scores.max())
    weights = (exp_scores / exp_scores.sum()).tolist()
    ensemble = EnsembleClassifier(all_searches, weights=weights)

    model_names = [c[2] for c in candidates]
    print(f"\nEnsemble weights (softmax of CV AUC):")
    for name_w, score, w in zip(model_names, cv_scores, weights):
        print(f"  {name_w}: CV AUC {score:.4f} -> weight {w:.3f}")
    print(f"\nBest individual: {best_name}  (CV AUC {best_score:.4f})")

    # --- Stacking: OOF predictions using KFold(shuffle=False) ---
    # KFold(shuffle=False) on chronologically sorted data creates sequential blocks,
    # so each sample appears in exactly one test fold (required by cross_val_predict).
    # TimeSeriesSplit cannot be used here: it leaves the earliest ~n/(k+1) samples
    # uncovered, which cross_val_predict rejects with "only works for partitions".
    # Hyperparameters are already fixed by the TimeSeriesSplit tuning above;
    # this pass only generates the stacking features for the meta-learner.
    print("\nBuilding stacking ensemble (OOF predictions)...")
    kf_oof = KFold(n_splits=5, shuffle=False)
    oof_preds = np.zeros((len(X_train), len(all_searches)))
    for i, search in enumerate(all_searches):
        oof_preds[:, i] = cross_val_predict(
            search.best_estimator_, X_train, y_train,
            cv=kf_oof, method="predict_proba",
        )[:, 1]
        print(f"  {model_names[i]} OOF done")

    meta_lr = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
    meta_lr.fit(oof_preds, y_train)
    stacking = StackingEnsemble(all_searches, meta_lr)
    print(f"  Meta-learner coefficients: {dict(zip(model_names, meta_lr.coef_[0].round(3)))}")

    # --- Calibrate ensemble using OOF probabilities (isotonic regression) ---
    # OOF probs are truly out-of-sample for each fold — better than a held-out
    # validation slice where the models were also trained on those samples.
    # IsotonicRegression learns a monotone mapping: raw_prob → calibrated_prob.
    print("\nCalibrating ensemble probabilities on OOF predictions...")
    weights_arr = np.array(weights)
    ensemble_oof_probs = (oof_preds * weights_arr[None, :]).sum(axis=1) / weights_arr.sum()
    iso_cal = IsotonicRegression(out_of_bounds="clip")
    iso_cal.fit(ensemble_oof_probs, y_train)
    calibrated_ensemble = CalibratedEnsemble(ensemble, iso_cal)
    print(f"  Calibration fitted on {len(y_train)} OOF predictions")

    # --- Threshold optimization on validation slice ---
    # Using the most recent ~20% of training data (by date) produces a threshold
    # tuned to the current era's home-win distribution rather than the full
    # 15-year OOF distribution. Falls back to OOF if val slice is too small.
    thresholds = np.linspace(0.40, 0.60, 41)
    if len(val_y) >= 50:
        val_probs = calibrated_ensemble.predict_proba(val_X)[:, 1]
        val_accs = [((val_probs >= t).astype(int) == val_y.values).mean()
                    for t in thresholds]
        best_t = float(thresholds[np.argmax(val_accs)])
        print(f"\n  Optimal threshold (val slice, {len(val_y)} games): {best_t:.2f}  "
              f"(val acc: {max(val_accs):.4f} | at 0.50: {val_accs[20]:.4f})")
    else:
        oof_accs = [((ensemble_oof_probs >= t).astype(int) == y_train.values).mean()
                    for t in thresholds]
        best_t = float(thresholds[np.argmax(oof_accs)])
        print(f"\n  Optimal threshold (OOF fallback): {best_t:.2f}  "
              f"(OOF acc: {max(oof_accs):.4f})")

    os.makedirs("models", exist_ok=True)
    with open(os.path.join("models", "threshold.json"), "w") as _f:
        json.dump({"threshold": best_t}, _f)
    print(f"  Saved threshold to models/threshold.json")
    joblib.dump(best_search, MODEL_PATH)
    joblib.dump(ensemble, ENSEMBLE_PATH)
    joblib.dump(stacking, STACKING_PATH)
    joblib.dump(calibrated_ensemble, CALIBRATED_ENSEMBLE_PATH)
    print(f"Saved: {MODEL_PATH}, {ENSEMBLE_PATH}, {STACKING_PATH}, {CALIBRATED_ENSEMBLE_PATH}")

    print("\nTraining dedicated playoff model...")
    try:
        train_playoff_model(train_df, n_trials=max(1, n_optuna_trials // 2))
    except Exception as _pe:
        print(f"  Warning: playoff model training failed: {_pe}")

    return best_search, ensemble, stacking


def train_playoff_model(df_all: pd.DataFrame, n_trials: int = 20):
    """
    Train a specialized model on playoff games only.

    Uses the same ensemble architecture but:
    - Only trains on IS_PLAYOFF == 1 games
    - Uses heavier recency weighting (lambda=0.05 instead of 0.02)
    - Uses all playoff feature columns including within-series stats
    - n_splits=3 (smaller dataset ~1,300 games)
    - Saves to PLAYOFF_MODEL_PATH
    """
    if "IS_PLAYOFF" not in df_all.columns:
        print("  Skipping playoff model: IS_PLAYOFF column not found.")
        return None

    po_df = df_all[df_all["IS_PLAYOFF"] == 1].copy()
    print(f"  Playoff training games: {len(po_df)}")
    if len(po_df) < 100:
        print("  Skipping playoff model: fewer than 100 playoff games in training set.")
        return None

    available = [c for c in PLAYOFF_FEATURE_COLS if c in po_df.columns]
    missing = [c for c in PLAYOFF_FEATURE_COLS if c not in po_df.columns]
    if missing:
        print(f"  Playoff features not in data (skipped): {missing}")

    X_po = po_df[available]
    y_po = po_df[TARGET_COL]

    recency_weights = compute_recency_weights(po_df, lam=0.05)
    print(f"  Recency weights (lam=0.05): min={recency_weights.min():.2f}, "
          f"max={recency_weights.max():.2f}")

    tscv = TimeSeriesSplit(n_splits=3)
    candidates = [
        _lr_heavy_pipeline(),
        _lr_medium_pipeline(),
        _lr_sparse_pipeline(),
        _lr_light_pipeline(),
        _lgbm_pipeline(),
        _xgb_pipeline(),
        _catboost_pipeline(),
        _mlp_pipeline(),
    ]

    all_searches = []
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)

    for pipeline, param_grid, name in candidates:
        print(f"  Tuning {name} (playoff)...")
        sw_params = ({} if name in _NO_SAMPLE_WEIGHT
                     else {"clf__sample_weight": recency_weights})
        optuna_dist = _get_optuna_distributions(name)
        if _OPTUNA_AVAILABLE and name in _OPTUNA_MODELS and optuna_dist:
            search = OptunaSearchCV(
                pipeline, optuna_dist, cv=tscv, scoring="roc_auc",
                n_trials=n_trials, n_jobs=-1, verbose=0,
                random_state=42,
            )
        else:
            search = GridSearchCV(
                pipeline, param_grid, cv=tscv,
                scoring="roc_auc", n_jobs=-1, verbose=0,
            )
        search.fit(X_po, y_po, **sw_params)
        all_searches.append(search)
        print(f"    Best CV AUC: {search.best_score_:.4f}  params: {search.best_params_}")

    cv_scores = np.array([s.best_score_ for s in all_searches])
    exp_scores = np.exp(cv_scores - cv_scores.max())
    weights = (exp_scores / exp_scores.sum()).tolist()
    ensemble = EnsembleClassifier(all_searches, weights=weights)

    model_names = [c[2] for c in candidates]
    print(f"\n  Playoff ensemble weights (softmax of CV AUC):")
    for name_w, score, w in zip(model_names, cv_scores, weights):
        print(f"    {name_w}: CV AUC {score:.4f} -> weight {w:.3f}")

    # OOF calibration with KFold(n_splits=3)
    print("  Calibrating playoff ensemble on OOF predictions...")
    kf_oof = KFold(n_splits=3, shuffle=False)
    oof_preds = np.zeros((len(X_po), len(all_searches)))
    for i, search in enumerate(all_searches):
        oof_preds[:, i] = cross_val_predict(
            search.best_estimator_, X_po, y_po,
            cv=kf_oof, method="predict_proba",
        )[:, 1]

    weights_arr = np.array(weights)
    ensemble_oof_probs = (oof_preds * weights_arr[None, :]).sum(axis=1) / weights_arr.sum()
    iso_cal = IsotonicRegression(out_of_bounds="clip")
    iso_cal.fit(ensemble_oof_probs, y_po)
    calibrated_po = CalibratedEnsemble(ensemble, iso_cal)
    print(f"  Calibration fitted on {len(y_po)} OOF predictions")

    os.makedirs("models", exist_ok=True)
    joblib.dump(calibrated_po, PLAYOFF_MODEL_PATH)
    print(f"  Playoff model saved to {PLAYOFF_MODEL_PATH}")
    return calibrated_po


def load_model(path: str = MODEL_PATH):
    return joblib.load(path)


def load_ensemble(path: str = ENSEMBLE_PATH):
    return joblib.load(path)


def load_stacking(path: str = STACKING_PATH):
    return joblib.load(path)


def get_feature_cols(df: pd.DataFrame) -> list:
    return [c for c in FEATURE_COLS if c in df.columns]


def _get_model_feature_names(model) -> list | None:
    """Walk the model hierarchy to find the feature names used at training time."""
    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)
    if hasattr(model, "best_estimator_") and hasattr(model.best_estimator_, "feature_names_in_"):
        return list(model.best_estimator_.feature_names_in_)
    # CalibratedEnsemble wraps an EnsembleClassifier
    if hasattr(model, "ensemble"):
        return _get_model_feature_names(model.ensemble)
    if hasattr(model, "estimators") and model.estimators:
        base = model.estimators[0]
        if hasattr(base, "feature_names_in_"):
            return list(base.feature_names_in_)
        if hasattr(base, "best_estimator_") and hasattr(base.best_estimator_, "feature_names_in_"):
            return list(base.best_estimator_.feature_names_in_)
    if hasattr(model, "base_models") and model.base_models:
        base = model.base_models[0]
        if hasattr(base, "feature_names_in_"):
            return list(base.feature_names_in_)
        if hasattr(base, "best_estimator_") and hasattr(base.best_estimator_, "feature_names_in_"):
            return list(base.best_estimator_.feature_names_in_)
    return None


def align_features_for_model(model, X: pd.DataFrame) -> pd.DataFrame:
    names = _get_model_feature_names(model)
    if not names:
        return X

    missing = [c for c in names if c not in X.columns]
    extra = [c for c in X.columns if c not in names]

    if missing or extra:
        if missing:
            print(f"  Warning: model expects missing features, filling with NaN: {missing}")
        if extra:
            print(f"  Warning: dropping unseen features for model: {extra}")

    X_aligned = X.copy()
    for col in missing:
        X_aligned[col] = np.nan
    return X_aligned[names]
