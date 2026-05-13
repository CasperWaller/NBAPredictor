import glob
import json
import os
import warnings
import numpy as np
import pandas as pd
import requests

FEATURES_PATH = os.path.join("data", "processed", "features.csv")


def _load_threshold() -> float:
    path = os.path.join("models", "threshold.json")
    if os.path.exists(path):
        with open(path) as f:
            return float(json.load(f).get("threshold", 0.5))
    return 0.5


def _load_team_rotation(team_abbr: str, features_df: pd.DataFrame, top_n: int = 8):
    """Return a list of (player_name_lower, pie_roll) for the team's top-N rotation players.
    Returns empty list if player data is unavailable."""
    PLAYER_DIR_PATH = os.path.join("data", "raw", "player_advanced")
    files = sorted(glob.glob(os.path.join(PLAYER_DIR_PATH, "*.csv")))
    if not files:
        return []
    try:
        from nba_api.stats.static import players as nba_players_static
        id_to_name = {str(p["id"]): p["full_name"].lower()
                      for p in nba_players_static.get_players()}
    except Exception:
        return []

    home_ids = features_df[features_df["HOME_TEAM_ABBREVIATION"] == team_abbr]["HOME_TEAM_ID"]
    away_ids = features_df[features_df["AWAY_TEAM_ABBREVIATION"] == team_abbr]["AWAY_TEAM_ID"]
    if home_ids.empty and away_ids.empty:
        return []
    team_id = str((home_ids if not home_ids.empty else away_ids).iloc[-1])

    try:
        player_df = pd.concat(
            [pd.read_csv(f, dtype={"GAME_ID": str, "TEAM_ID": str}) for f in files[-4:]],
            ignore_index=True,
        )
    except Exception:
        return []

    team_df = player_df[player_df["TEAM_ID"] == team_id].copy()
    if team_df.empty:
        return []

    team_df["PIE_ROLL"] = team_df.groupby("PLAYER_ID")["PIE"].transform(
        lambda x: x.shift(1).rolling(10, min_periods=3).mean()
    )
    latest = (team_df.sort_values("GAME_ID")
              .groupby("PLAYER_ID")["PIE_ROLL"].last()
              .dropna()
              .sort_values(ascending=False)
              .head(top_n))

    rotation = []
    for pid, pie in latest.items():
        name = id_to_name.get(str(int(pid)))
        if name:
            rotation.append((name, float(pie)))
    return rotation


def _apply_injury_overrides(home_stats, away_stats, home_abbr, away_abbr,
                             injuries, features_df):
    """Scale availability features by how much rotation PIE is missing due to injuries.

    Handles the full top-8 rotation — not just the star. Three role players out
    can matter as much as losing the star, and this now captures that.
    """
    home_stats = home_stats.copy()
    away_stats = away_stats.copy()

    for abbr, stats in [(home_abbr, home_stats), (away_abbr, away_stats)]:
        out_names = [p["name"].lower() for p in injuries.get(abbr, [])
                     if p["status"].upper() == "OUT"]
        if not out_names:
            continue

        rotation = _load_team_rotation(abbr, features_df, top_n=8)
        if not rotation:
            continue

        total_pie = sum(pie for _, pie in rotation)
        if total_pie <= 0:
            continue

        absent_pie = 0.0
        absent_names = []
        for rank, (name, pie) in enumerate(rotation):
            last = name.split()[-1]
            if any(last in out for out in out_names):
                absent_pie += pie
                absent_names.append((rank + 1, name, pie))

        if not absent_names:
            continue

        pct_missing = absent_pie / total_pie

        for rank, name, pie in absent_names:
            print(f"  [Injury override] {abbr} #{rank} rotation player "
                  f"'{name.title()}' OUT (PIE={pie:.3f})")
        print(f"  [Injury override] {abbr}: {pct_missing:.1%} of rotation PIE missing — "
              f"scaling availability features")

        # Scale ROSTER_DEPTH_PIE proportionally
        cur_rdp = stats.get("ROSTER_DEPTH_PIE", np.nan)
        if not pd.isna(cur_rdp):
            stats["ROSTER_DEPTH_PIE"] = float(cur_rdp) * (1 - pct_missing)

        # If any of top-3 are out, reduce lineup star score
        top3_missing = sum(pie for rank, _, pie in absent_names if rank <= 3)
        top3_pie = sum(pie for _, pie in rotation[:3])
        if top3_pie > 0 and top3_missing > 0:
            top3_pct = top3_missing / top3_pie
            cur_score = stats.get("LINEUP_STAR_SCORE", np.nan)
            if not pd.isna(cur_score):
                stats["LINEUP_STAR_SCORE"] = float(cur_score) * (1 - top3_pct * 0.8)

        # If the #1 player (star) is out, zero out star-specific features
        if any(rank == 1 for rank, _, _ in absent_names):
            stats["STAR_ACTIVE"] = 0.0
            stats["STAR_MIN_PCT"] = 0.0

    return home_stats, away_stats
ESPN_INJURIES_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"

_TEAM_NAME_TO_ABBR = {
    "Atlanta Hawks": "ATL", "Boston Celtics": "BOS", "Brooklyn Nets": "BKN",
    "Charlotte Hornets": "CHA", "Chicago Bulls": "CHI", "Cleveland Cavaliers": "CLE",
    "Dallas Mavericks": "DAL", "Denver Nuggets": "DEN", "Detroit Pistons": "DET",
    "Golden State Warriors": "GSW", "Houston Rockets": "HOU", "Indiana Pacers": "IND",
    "LA Clippers": "LAC", "Los Angeles Lakers": "LAL", "Memphis Grizzlies": "MEM",
    "Miami Heat": "MIA", "Milwaukee Bucks": "MIL", "Minnesota Timberwolves": "MIN",
    "New Orleans Pelicans": "NOP", "New York Knicks": "NYK", "Oklahoma City Thunder": "OKC",
    "Orlando Magic": "ORL", "Philadelphia 76ers": "PHI", "Phoenix Suns": "PHX",
    "Portland Trail Blazers": "POR", "Sacramento Kings": "SAC", "San Antonio Spurs": "SAS",
    "Toronto Raptors": "TOR", "Utah Jazz": "UTA", "Washington Wizards": "WAS",
}


def fetch_injury_report() -> dict:
    """Returns {team_abbr: [{"name": ..., "status": ...}]} for OUT/Doubtful players."""
    try:
        resp = requests.get(ESPN_INJURIES_URL, timeout=10)
        data = resp.json()
    except Exception as e:
        print(f"  Warning: could not fetch injury report ({e})")
        return {}

    report = {}
    for entry in data.get("injuries", []):
        team_name = entry.get("displayName", "")
        abbr = _TEAM_NAME_TO_ABBR.get(team_name)
        if not abbr:
            continue
        players = []
        for inj in entry.get("injuries", []):
            status = inj.get("status", "")
            if status.upper() in ("OUT", "DOUBTFUL"):
                players.append({"name": inj["athlete"]["displayName"], "status": status})
        if players:
            report[abbr] = players
    return report


def _diff_stat_key(diff_col: str) -> str:
    """Map DIFF_X_N → X_ROLL_N, DIFF_X → X."""
    key = diff_col[5:]  # strip "DIFF_"
    parts = key.rsplit("_", 1)
    if len(parts) == 2 and parts[1].isdigit():
        return f"{parts[0]}_ROLL_{parts[1]}"
    return key


def get_team_latest_stats(features_df: pd.DataFrame, team_abbr: str) -> pd.Series:
    """
    Extracts the team's most recent rolling stats from features.csv.
    Looks in both HOME and AWAY columns; picks whichever game is more recent.
    """
    home_rows = features_df[features_df["HOME_TEAM_ABBREVIATION"] == team_abbr]
    away_rows = features_df[features_df["AWAY_TEAM_ABBREVIATION"] == team_abbr]

    if home_rows.empty and away_rows.empty:
        available = sorted(set(
            features_df["HOME_TEAM_ABBREVIATION"].tolist() +
            features_df["AWAY_TEAM_ABBREVIATION"].tolist()
        ))
        raise ValueError(
            f"Team '{team_abbr}' not found. Available abbreviations:\n  {available}"
        )

    best_perspective, best_row = None, None
    for perspective, rows in [("HOME", home_rows), ("AWAY", away_rows)]:
        if not rows.empty:
            row = rows.iloc[-1]
            if best_row is None or row["GAME_DATE"] > best_row["GAME_DATE"]:
                best_perspective, best_row = perspective, row

    prefix = best_perspective + "_"
    stats = {col[len(prefix):]: best_row[col]
             for col in best_row.index if col.startswith(prefix)}
    stats["_last_game"] = best_row["GAME_DATE"]
    return pd.Series(stats)


def get_series_context(features_df: pd.DataFrame, home_abbr: str, away_abbr: str) -> dict:
    """
    Looks up current playoff series state for the matchup from features.csv.
    Returns dict with SERIES_GAME_NUM, HOME_SERIES_WINS, AWAY_SERIES_WINS, SERIES_LEAD.
    Falls back to all-zeros (regular season / series not yet started).
    """
    defaults = {
        "SERIES_GAME_NUM": 0,
        "HOME_SERIES_WINS": 0,
        "AWAY_SERIES_WINS": 0,
        "SERIES_LEAD": 0,
    }
    needed = {"SERIES_GAME_NUM", "HOME_SERIES_WINS", "AWAY_SERIES_WINS", "SERIES_LEAD",
              "HOME_TEAM_ABBREVIATION", "AWAY_TEAM_ABBREVIATION", "IS_PLAYOFF"}
    if not needed.issubset(features_df.columns):
        return defaults

    playoff_rows = features_df[features_df["IS_PLAYOFF"] == 1]
    if playoff_rows.empty:
        return defaults

    mask = (
        (playoff_rows["HOME_TEAM_ABBREVIATION"] == home_abbr) &
        (playoff_rows["AWAY_TEAM_ABBREVIATION"] == away_abbr)
    ) | (
        (playoff_rows["HOME_TEAM_ABBREVIATION"] == away_abbr) &
        (playoff_rows["AWAY_TEAM_ABBREVIATION"] == home_abbr)
    )
    series_rows = playoff_rows[mask]
    if series_rows.empty:
        return defaults

    last = series_rows.iloc[-1]
    # Determine next game number: last recorded game + 1
    game_num = int(last["SERIES_GAME_NUM"]) + 1

    # Accumulate wins from the last row (post-game state)
    if last["HOME_TEAM_ABBREVIATION"] == home_abbr:
        home_w = int(last["HOME_SERIES_WINS"]) + (1 if last.get("HOME_WIN", 0) == 1 else 0)
        away_w = int(last["AWAY_SERIES_WINS"]) + (1 if last.get("HOME_WIN", 0) == 0 else 0)
    else:
        # Teams are flipped vs. our prediction request
        home_w = int(last["AWAY_SERIES_WINS"]) + (1 if last.get("HOME_WIN", 0) == 0 else 0)
        away_w = int(last["HOME_SERIES_WINS"]) + (1 if last.get("HOME_WIN", 0) == 1 else 0)

    return {
        "SERIES_GAME_NUM": game_num,
        "HOME_SERIES_WINS": home_w,
        "AWAY_SERIES_WINS": away_w,
        "SERIES_LEAD": home_w - away_w,
    }


def build_feature_vector(home_stats: pd.Series, away_stats: pd.Series,
                         feature_cols: list, series_ctx: dict = None,
                         spread: float = None) -> pd.DataFrame:
    if series_ctx is None:
        series_ctx = {}
    series_cols = {"SERIES_GAME_NUM", "HOME_SERIES_WINS", "AWAY_SERIES_WINS", "SERIES_LEAD"}
    row = {}
    for col in feature_cols:
        if col in ("IS_BUBBLE_GAME", "IS_PLAYOFF"):
            row[col] = 0
        elif col == "HOME_SPREAD":
            row[col] = spread if spread is not None else np.nan
        elif col in series_cols:
            row[col] = series_ctx.get(col, 0)
        elif col.startswith("HOME_"):
            row[col] = home_stats.get(col[5:], np.nan)
        elif col.startswith("AWAY_"):
            row[col] = away_stats.get(col[5:], np.nan)
        elif col.startswith("DIFF_"):
            key = _diff_stat_key(col)
            h = home_stats.get(key, np.nan)
            a = away_stats.get(key, np.nan)
            row[col] = (h - a) if not (pd.isna(h) or pd.isna(a)) else np.nan
        else:
            row[col] = np.nan
    return pd.DataFrame([row])[feature_cols]


def predict_game(home_abbr: str, away_abbr: str, model, feature_cols: list,
                 is_playoff: bool = False, spread: float = None) -> float:
    from src.model import align_features_for_model
    features_df = pd.read_csv(FEATURES_PATH, dtype={"GAME_ID": str})
    features_df = features_df.sort_values("GAME_DATE").reset_index(drop=True)

    home_abbr = home_abbr.upper()
    away_abbr = away_abbr.upper()

    print(f"\nPredicting: {home_abbr} (home) vs {away_abbr} (away)")
    print("-" * 45)

    home_stats = get_team_latest_stats(features_df, home_abbr)
    away_stats = get_team_latest_stats(features_df, away_abbr)

    from datetime import datetime
    today = datetime.today().date()
    for abbr, stats in [(home_abbr, home_stats), (away_abbr, away_stats)]:
        last_game = stats.get("_last_game", None)
        if last_game:
            last_date = pd.to_datetime(last_game).date()
            days_stale = (today - last_date).days
            staleness = f"  *** {days_stale}d stale — run fetch+preprocess for fresh stats ***" if days_stale > 5 else ""
            print(f"  {abbr} stats through: {last_game}{staleness}")
        else:
            print(f"  {abbr} stats through: unknown")

    series_ctx = {"SERIES_GAME_NUM": 0, "HOME_SERIES_WINS": 0, "AWAY_SERIES_WINS": 0, "SERIES_LEAD": 0}
    if is_playoff:
        series_ctx = get_series_context(features_df, home_abbr, away_abbr)
        if series_ctx["SERIES_GAME_NUM"] > 0:
            print(f"  Series: Game {series_ctx['SERIES_GAME_NUM']} | "
                  f"{home_abbr} leads {series_ctx['HOME_SERIES_WINS']}-{series_ctx['AWAY_SERIES_WINS']}"
                  if series_ctx["SERIES_LEAD"] > 0 else
                  (f"  Series: Game {series_ctx['SERIES_GAME_NUM']} | "
                   f"Tied {series_ctx['HOME_SERIES_WINS']}-{series_ctx['AWAY_SERIES_WINS']}"
                   if series_ctx["SERIES_LEAD"] == 0 else
                   f"  Series: Game {series_ctx['SERIES_GAME_NUM']} | "
                   f"{away_abbr} leads {series_ctx['AWAY_SERIES_WINS']}-{series_ctx['HOME_SERIES_WINS']}"))

    print("\nFetching injury report...")
    injuries = fetch_injury_report()
    home_inj = injuries.get(home_abbr, [])
    away_inj = injuries.get(away_abbr, [])

    if home_inj:
        names = ", ".join(f"{p['name']} ({p['status']})" for p in home_inj)
        print(f"  {home_abbr} injuries: {names}")
    if away_inj:
        names = ", ".join(f"{p['name']} ({p['status']})" for p in away_inj)
        print(f"  {away_abbr} injuries: {names}")
    if not home_inj and not away_inj:
        print("  No OUT/Doubtful players reported")

    home_stats, away_stats = _apply_injury_overrides(
        home_stats, away_stats, home_abbr, away_abbr, injuries, features_df
    )

    if spread is not None:
        print(f"  Vegas spread: {home_abbr} {'−' if spread < 0 else '+'}{abs(spread)}")
    else:
        print("  Vegas spread: not provided (model will use historical median)")

    X = build_feature_vector(home_stats, away_stats, feature_cols, series_ctx, spread=spread)
    X = align_features_for_model(model, X)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prob_home = model.predict_proba(X)[0][1]

    threshold = _load_threshold()
    print(f"\n{'-' * 45}")
    print(f"  {home_abbr} win probability: {prob_home:.1%}")
    print(f"  {away_abbr} win probability: {1 - prob_home:.1%}")
    favourite = home_abbr if prob_home >= threshold else away_abbr
    winner_p = prob_home if favourite == home_abbr else (1.0 - prob_home)
    print(f"  Predicted winner:  {favourite} ({winner_p:.1%})  "
          f"[home if P(home) >= {threshold:.2f}]")
    print(f"{'-' * 45}")

    return prob_home
