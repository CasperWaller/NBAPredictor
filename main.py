import argparse
import sys


def cmd_fetch(_args):
    from src.fetch import build_raw_dataset
    build_raw_dataset()


def cmd_fetch_odds(_args):
    from src.odds import fetch_sbr_odds
    fetch_sbr_odds()


def cmd_fetch_raptor(_args):
    from src.player_ratings import fetch_raptor
    fetch_raptor()


def cmd_fetch_refs(_args):
    from src.fetch import fetch_referee_data
    fetch_referee_data()


def cmd_fetch_clutch(_args):
    from src.fetch import build_clutch_dataset
    build_clutch_dataset()


def cmd_fetch_misc(_args):
    from src.fetch import build_misc_dataset
    build_misc_dataset()


def cmd_fetch_hustle(_args):
    from src.fetch import build_hustle_dataset
    build_hustle_dataset()


def cmd_fetch_estimated_metrics(_args):
    from src.fetch import build_estimated_metrics_dataset
    build_estimated_metrics_dataset()


def cmd_preprocess(_args):
    from src.preprocess import run_preprocessing
    run_preprocessing()


def cmd_train(args):
    import pandas as pd
    from src.model import train_model
    n_trials = getattr(args, "n_trials", 50) or 50
    train_df = pd.read_csv("data/processed/features_train.csv", dtype={"GAME_ID": str})
    train_model(train_df, n_optuna_trials=n_trials)


def _load_best_model(feature_cols, X_test, y_test):
    import os
    from src.model import (load_model, load_ensemble, load_stacking,
                           CALIBRATED_ENSEMBLE_PATH, PLAYOFF_MODEL_PATH, TARGET_COL)
    from src.evaluate import compare_and_select
    import joblib

    individual = load_model()
    stacking = None
    calibrated_ensemble = None
    playoff_model = None
    try:
        ensemble = load_ensemble()
    except FileNotFoundError:
        return individual
    try:
        stacking = load_stacking()
    except FileNotFoundError:
        pass
    try:
        calibrated_ensemble = joblib.load(CALIBRATED_ENSEMBLE_PATH)
    except FileNotFoundError:
        pass
    try:
        if os.path.exists(PLAYOFF_MODEL_PATH):
            playoff_model = joblib.load(PLAYOFF_MODEL_PATH)
    except Exception:
        pass
    best_model, _ = compare_and_select(
        individual, ensemble, X_test, y_test,
        stacking=stacking, calibrated_ensemble=calibrated_ensemble,
        playoff_model=playoff_model,
    )
    return best_model


def cmd_evaluate(_args):
    import pandas as pd
    from src.model import get_feature_cols, TARGET_COL
    from src.evaluate import evaluate_model, plot_all

    test_df = pd.read_csv("data/processed/features_test.csv", dtype={"GAME_ID": str})
    feature_cols = get_feature_cols(test_df)
    X_test = test_df[feature_cols]
    y_test = test_df[TARGET_COL]

    best_model = _load_best_model(feature_cols, X_test, y_test)
    evaluate_model(best_model, X_test, y_test)
    plot_all(best_model, X_test, y_test, feature_names=feature_cols)


def cmd_predict(args):
    from src.model import get_feature_cols, TARGET_COL
    from src.predict import predict_game
    import pandas as pd

    test_df = pd.read_csv("data/processed/features_test.csv", dtype={"GAME_ID": str})
    feature_cols = get_feature_cols(test_df)
    y_test = test_df[TARGET_COL]
    X_test = test_df[feature_cols]

    model = _load_best_model(feature_cols, X_test, y_test)
    predict_game(args.home, args.away, model, feature_cols,
                 is_playoff=getattr(args, "playoff", False),
                 spread=getattr(args, "spread", None))


def cmd_run_all(args):
    cmd_fetch(args)
    cmd_preprocess(args)
    cmd_train(args)
    cmd_evaluate(args)


def main():
    parser = argparse.ArgumentParser(
        description="NBA Game Predictor",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Commands:
  fetch        Fetch raw game logs and advanced boxscores from nba_api
               (~2-3 hours first run; subsequent runs are instant via file cache)
  preprocess   Engineer features and split into train/test sets (~30s)
  train        Train 8-model ensemble with Optuna tuning (~25 min full, ~5 min with --n-trials 5)
  evaluate     Evaluate model on test set and save plots to reports/figures/
  run-all      Run the full pipeline end-to-end

Example:
  python main.py run-all
        """,
    )
    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("fetch",      help="Fetch raw data from nba_api")
    subparsers.add_parser("fetch-odds",   help="Scrape historical NBA odds from SBR (~30s)")
    subparsers.add_parser("fetch-raptor", help="Download FiveThirtyEight RAPTOR player ratings (~5s)")
    subparsers.add_parser("fetch-refs",   help="Fetch referee assignments per game via NBA API (~2-3hr)")
    subparsers.add_parser("fetch-clutch", help="Fetch per-season clutch stats for all teams (~2 min)")
    subparsers.add_parser("fetch-misc",   help="Fetch per-game misc stats (paint/FB/2nd-chance pts) (~5 min)")
    subparsers.add_parser("fetch-hustle", help="Fetch per-game hustle stats (deflections, contested shots, box-outs) (~5 min)")
    subparsers.add_parser("fetch-estimated-metrics", help="Fetch season-level estimated team metrics (E_NET_RATING etc.) (~1 min)")
    subparsers.add_parser("preprocess", help="Engineer features and split data")
    train_parser = subparsers.add_parser("train", help="Train 8-model ensemble (LR×4, LGBM, XGB, CatBoost, MLP)")
    train_parser.add_argument("--n-trials", type=int, default=50,
                              help="Optuna trials per tree/MLP model (default 50; use 5-10 for a quick smoke-test)")
    subparsers.add_parser("evaluate",   help="Evaluate model and save plots")
    subparsers.add_parser("run-all",    help="Run full pipeline end-to-end")
    predict_parser = subparsers.add_parser("predict", help="Predict a single game")
    predict_parser.add_argument("--home", required=True, help="Home team abbreviation (e.g. LAL)")
    predict_parser.add_argument("--away", required=True, help="Away team abbreviation (e.g. GSW)")
    predict_parser.add_argument("--playoff", action="store_true", help="Activate playoff series context")
    predict_parser.add_argument("--spread", type=float, default=None,
                                help="Vegas closing spread from home team perspective "
                                     "(e.g. -5.5 if home is favored by 5.5, +3 if away is favored)")

    args = parser.parse_args()

    dispatch = {
        "fetch":      cmd_fetch,
        "fetch-odds":   cmd_fetch_odds,
        "fetch-raptor": cmd_fetch_raptor,
        "fetch-refs":   cmd_fetch_refs,
        "fetch-clutch": cmd_fetch_clutch,
        "fetch-misc":   cmd_fetch_misc,
        "fetch-hustle": cmd_fetch_hustle,
        "fetch-estimated-metrics": cmd_fetch_estimated_metrics,
        "preprocess": cmd_preprocess,
        "train":      cmd_train,
        "evaluate":   cmd_evaluate,
        "run-all":    cmd_run_all,
        "predict":    cmd_predict,
    }

    if args.command in dispatch:
        dispatch[args.command](args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
