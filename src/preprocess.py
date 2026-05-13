import glob
import math
import os
import pandas as pd
import numpy as np

# lat, lon, UTC standard offset (hours). Eastern=−5, Central=−6, Mountain=−7, Pacific=−8
# Phoenix (PHX) never observes DST → fixed −7.
ARENA_INFO = {
    "ATL": (33.757, -84.396, -5),  "BOS": (42.366, -71.062, -5),
    "BKN": (40.683, -73.975, -5),  "CHA": (35.225, -80.839, -5),
    "CHI": (41.881, -87.674, -6),  "CLE": (41.497, -81.688, -5),
    "DAL": (32.790, -96.810, -6),  "DEN": (39.749, -105.008, -7),
    "DET": (42.341, -83.055, -5),  "GSW": (37.768, -122.388, -8),
    "HOU": (29.751, -95.363, -6),  "IND": (39.764, -86.155, -5),
    "LAC": (34.043, -118.267, -8), "LAL": (34.043, -118.267, -8),
    "MEM": (35.138, -90.051, -6),  "MIA": (25.781, -80.188, -5),
    "MIL": (43.043, -87.917, -6),  "MIN": (44.979, -93.276, -6),
    "NOP": (29.949, -90.082, -6),  "NYK": (40.750, -73.994, -5),
    "OKC": (35.464, -97.516, -6),  "ORL": (28.539, -81.384, -5),
    "PHI": (39.901, -75.172, -5),  "PHX": (33.446, -112.071, -7),
    "POR": (45.532, -122.667, -8), "SAC": (38.580, -121.499, -8),
    "SAS": (29.427, -98.438, -6),  "TOR": (43.643, -79.379, -5),
    "UTA": (40.768, -111.901, -7), "WAS": (38.898, -77.021, -5),
}


def _haversine_miles(lat1, lon1, lat2, lon2) -> float:
    R = 3958.8  # Earth radius in miles
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

RAW_FULL_PATH = os.path.join("data", "raw", "full_raw.csv")
PLAYER_DIR = os.path.join("data", "raw", "player_advanced")
CLUTCH_DIR = os.path.join("data", "raw", "clutch")
MISC_DIR   = os.path.join("data", "raw", "misc")
PROCESSED_DIR = os.path.join("data", "processed")
FEATURES_PATH = os.path.join(PROCESSED_DIR, "features.csv")
TRAIN_PATH = os.path.join(PROCESSED_DIR, "features_train.csv")
TEST_PATH = os.path.join(PROCESSED_DIR, "features_test.csv")

TEST_SEASONS = ["2025-26"]
ROLLING_WINDOWS = [3, 5, 10]

STATS_TO_ROLL = [
    "OFF_RATING", "DEF_RATING", "NET_RATING", "PACE",
    "EFG_PCT", "TS_PCT", "AST_RATIO", "TM_TOV_PCT",
    "OREB_PCT", "DREB_PCT", "PIE",
    "PTS", "PLUS_MINUS", "FG_PCT", "FG3_PCT", "FT_PCT",
    "AST", "STL", "BLK", "TOV", "REB",
    "LINEUP_PIE",
    "PYTH_WIN_PCT", "NET_RATING_Z", "OFF_RATING_Z",
    "PTS_PAINT", "PTS_FB", "PTS_OFF_TOV", "PTS_2ND_CHANCE",
    "OPP_PTS_PAINT", "OPP_PTS_FB",
    # Cumulative travel fatigue: rolling mean of miles over last N games
    "TRAVEL_MILES",
]

DIFF_STATS = [
    ("PLAYER_MIN_LOAD_7D", None),
    ("OFF_RATING", 10), ("OFF_RATING", 5),
    ("DEF_RATING", 10), ("DEF_RATING", 5),
    ("NET_RATING", 10), ("NET_RATING", 5),
    ("WIN_PCT", 10), ("WIN_PCT", 5),
    ("EFG_PCT", 10), ("EFG_PCT", 5),
    ("TS_PCT", 10),
    ("TM_TOV_PCT", 10),
    ("OREB_PCT", 10),
    ("DREB_PCT", 10),
    ("AST_RATIO", 10),
    ("PACE", 10),
    ("PIE", 10),
    ("SOS", 10),
    ("H_WIN_RATE", 10),
    ("A_WIN_RATE", 10),
    ("LINEUP_PIE", 10),
    ("NET_RATING", 3), ("OFF_RATING", 3),
    ("WIN_PCT", 3), ("EFG_PCT", 3),
    ("WIN_STREAK", None),
    ("LOSS_STREAK", None),
    ("ROAD_TRIP_LEN", None),
    ("NET_RATING_MOMENTUM", None),
    ("OFF_RATING_MOMENTUM", None),
    ("STAR_ACTIVE", None),
    ("STAR_MIN_PCT", None),
    ("LINEUP_STAR_SCORE", None),
    ("CLUTCH_WIN_RATE_10", None),
    ("TRAVEL_MILES", None),
    ("TIME_ZONE_DELTA", None),
    ("ELO", None),
    ("IS_3IN4", None),
    ("TEAM_RAPTOR_SUM", None),
    ("STAR_RAPTOR", None),
    # Box score defensive stats
    ("TOV", 10), ("STL", 10), ("BLK", 10), ("FG3_PCT", 10),
    # Misc scoring zones and transition
    ("PTS_PAINT", 10), ("PTS_FB", 10), ("PTS_OFF_TOV", 10), ("PTS_2ND_CHANCE", 10),
    ("OPP_PTS_PAINT", 10), ("OPP_PTS_FB", 10),
    # Pythagorean win expectation and season-normalized ratings
    ("PYTH_WIN_PCT", 10), ("NET_RATING_Z", 10), ("OFF_RATING_Z", 10),
    # Full rotation quality (top-8 players, minutes-weighted PIE)
    ("ROSTER_DEPTH_PIE", None),
    # Healthy rolling stats (computed only from star-active games)
    ("NET_RATING_HEALTHY_ROLL_5", None),
    ("OFF_RATING_HEALTHY_ROLL_5", None),
    ("WIN_PCT_HEALTHY_ROLL_5", None),
    # Point differential (more stable signal than W/L for close games)
    ("PLUS_MINUS", 5), ("PLUS_MINUS", 10),
    # Continuous injury impact score
    ("STAR_IMPACT_SCORE", None),
    # Cumulative road-trip fatigue: rolling avg travel miles (Tier 3)
    ("TRAVEL_MILES", 3),
    # Hustle stats: prior-season per-game averages (season-level, no rolling window)
    ("CONTESTED_SHOTS", None), ("DEFLECTIONS", None), ("CHARGES_DRAWN", None),
    ("SCREEN_ASSISTS", None), ("BOX_OUTS", None),
    # Prior-season estimated metrics (regression-adjusted, no window needed)
    ("E_NET_RATING", None), ("E_OFF_RATING", None), ("E_DEF_RATING", None), ("E_PACE", None),
    # Within-series performance against current playoff opponent
    ("SERIES_NET_RTG", None),
]

EWMA_DIFF_STATS = [
    ("NET_RATING_EWMA", 10), ("NET_RATING_EWMA", 5),
    ("OFF_RATING_EWMA", 10),
    ("WIN_PCT_EWMA", 10), ("WIN_PCT_EWMA", 5),
]


def load_and_sort_raw(path: str = RAW_FULL_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"GAME_ID": str, "TEAM_ID": str})
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
    df = df.sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)
    return df


def derive_home_away(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["IS_HOME"] = df["MATCHUP"].str.contains(r"vs\.", regex=True)
    return df


def compute_rest_days(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy().sort_values(["TEAM_ID", "GAME_DATE"])
    df["REST_DAYS"] = (
        df.groupby("TEAM_ID")["GAME_DATE"]
        .diff().dt.days.clip(upper=7).fillna(3)
    )
    df["IS_B2B"] = (df["REST_DAYS"] <= 1).astype(int)
    return df.sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)


def compute_travel_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute travel distance (miles) and timezone shift for each team-game.

    For each game, a team's 'arena location' is:
      - Their own arena  if playing at home (IS_HOME=True)
      - The home team's arena if playing away
    TRAVEL_MILES  = haversine distance from previous game's arena to current.
    TIME_ZONE_DELTA = current arena TZ offset − previous arena TZ offset
                      (positive → flying east → harder; negative → west → easier).
    IS_ALTITUDE_VENUE = 1 for away teams visiting Denver (elevation impact).
    """
    if "TEAM_ABBREVIATION" not in df.columns or "IS_HOME" not in df.columns:
        df = df.copy()
        for c in ("TRAVEL_MILES", "TIME_ZONE_DELTA", "IS_ALTITUDE_VENUE"):
            df[c] = np.nan
        return df

    df = df.copy().sort_values(["TEAM_ID", "GAME_DATE"]).reset_index(drop=True)

    # Build lookup: GAME_ID → home team abbreviation
    home_rows = df[df["IS_HOME"]][["GAME_ID", "TEAM_ABBREVIATION"]].drop_duplicates()
    game_home_abbr = home_rows.set_index("GAME_ID")["TEAM_ABBREVIATION"].to_dict()

    # Current game's arena team: own team if home, home team if away
    current_arena = np.where(
        df["IS_HOME"],
        df["TEAM_ABBREVIATION"],
        df["GAME_ID"].map(game_home_abbr),
    )

    def _lat(abr):
        info = ARENA_INFO.get(abr)
        return info[0] if info else np.nan

    def _lon(abr):
        info = ARENA_INFO.get(abr)
        return info[1] if info else np.nan

    def _tz(abr):
        info = ARENA_INFO.get(abr)
        return info[2] if info else np.nan

    cur_lat = np.array([_lat(a) for a in current_arena])
    cur_lon = np.array([_lon(a) for a in current_arena])
    cur_tz  = np.array([_tz(a)  for a in current_arena])

    df["_CUR_LAT"] = cur_lat
    df["_CUR_LON"] = cur_lon
    df["_CUR_TZ"]  = cur_tz

    prev_lat = df.groupby("TEAM_ID")["_CUR_LAT"].shift(1)
    prev_lon = df.groupby("TEAM_ID")["_CUR_LON"].shift(1)
    prev_tz  = df.groupby("TEAM_ID")["_CUR_TZ"].shift(1)

    travel_miles = [
        _haversine_miles(plat, plon, clat, clon)
        if not any(math.isnan(v) for v in [plat, plon, clat, clon]) else np.nan
        for plat, plon, clat, clon in zip(prev_lat, prev_lon, cur_lat, cur_lon)
    ]
    df["TRAVEL_MILES"] = travel_miles
    df["TIME_ZONE_DELTA"] = (cur_tz - prev_tz.values)
    df["IS_ALTITUDE_VENUE"] = (
        (~df["IS_HOME"]) & (df["GAME_ID"].map(game_home_abbr) == "DEN")
    ).astype(int)

    df = df.drop(columns=["_CUR_LAT", "_CUR_LON", "_CUR_TZ"])
    return df.sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)


def compute_schedule_clusters(df: pd.DataFrame) -> pd.DataFrame:
    """Flag games that are the 3rd contest in a 4-day span (harder than a single B2B)."""
    df = df.copy().sort_values(["TEAM_ID", "GAME_DATE"])
    prev_rest = df.groupby("TEAM_ID")["REST_DAYS"].shift(1)
    df["IS_3IN4"] = ((df["REST_DAYS"] + prev_rest) <= 3).fillna(False).astype(int)
    return df.sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)


def compute_clutch_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Rolling clutch win rate: win% in games decided by ≤5 points over last 20 games.
    Uses 20-game window so there are enough close games (~5-6) to estimate reliably.
    shift(1) prevents leakage."""
    if "PLUS_MINUS" not in df.columns:
        df = df.copy()
        df["CLUTCH_WIN_RATE_10"] = np.nan
        return df

    df = df.copy().sort_values(["TEAM_ID", "GAME_DATE"])
    pm = df.groupby("TEAM_ID")["PLUS_MINUS"].transform(lambda x: x.shift(1))
    close = (pm.abs() <= 5).astype(float)
    close_win = ((pm > 0) & (pm.abs() <= 5)).astype(float)

    close_sum = close.groupby(df["TEAM_ID"]).transform(
        lambda x: x.rolling(20, min_periods=5).sum()
    )
    win_sum = close_win.groupby(df["TEAM_ID"]).transform(
        lambda x: x.rolling(20, min_periods=5).sum()
    )
    df["CLUTCH_WIN_RATE_10"] = np.where(close_sum >= 3, win_sum / close_sum, np.nan)

    return df.sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)


def compute_pythagorean_and_normalized(df: pd.DataFrame) -> pd.DataFrame:
    """Pythagorean win expectation and season-normalized ratings.

    PYTH_WIN_PCT: points-based win probability (more stable than actual W/L).
    OFF_RATING_Z / NET_RATING_Z: deviation from previous season's league mean,
    making cross-season comparisons fair (league average OFFRTG rose ~10 pts 2010→2024).
    """
    df = df.copy()

    if "PTS" in df.columns and "PLUS_MINUS" in df.columns:
        pts = df["PTS"].clip(lower=1)
        opp = (df["PTS"] - df["PLUS_MINUS"]).clip(lower=1)
        exp = 13.91
        df["PYTH_WIN_PCT"] = pts ** exp / (pts ** exp + opp ** exp)
    else:
        df["PYTH_WIN_PCT"] = np.nan

    seasons = sorted(df["SEASON"].unique())
    for stat in ["OFF_RATING", "NET_RATING"]:
        if stat not in df.columns:
            df[f"{stat}_Z"] = np.nan
            continue
        season_means = df.groupby("SEASON")[stat].mean()
        prev_mean_map = {
            s: float(season_means.iloc[max(0, i - 1)])
            for i, s in enumerate(seasons)
        }
        df[f"{stat}_Z"] = df[stat] - df["SEASON"].map(prev_mean_map)

    return df


def compute_game_num_in_season(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy().sort_values(["TEAM_ID", "SEASON", "GAME_DATE"])
    df["GAME_NUM"] = df.groupby(["TEAM_ID", "SEASON"]).cumcount() + 1
    return df.sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)


def compute_win_streak(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy().sort_values(["TEAM_ID", "GAME_DATE"])

    def streak(series):
        shifted = series.shift(1).fillna(0).tolist()
        result, current = [], 0
        for val in shifted:
            current = current + 1 if val == 1 else 0
            result.append(current)
        return pd.Series(result, index=series.index)

    df["WIN_STREAK"] = df.groupby("TEAM_ID")["WIN"].transform(streak)
    return df.sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)


def compute_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["WIN"] = (df["WL"] == "W").astype(float)

    roll_cols = [c for c in STATS_TO_ROLL if c in df.columns] + ["WIN"]
    for stat in roll_cols:
        for window in ROLLING_WINDOWS:
            df[f"{stat}_ROLL_{window}"] = (
                df.groupby("TEAM_ID")[stat]
                .transform(lambda x: x.shift(1).rolling(window, min_periods=3).mean())
            )

    df["WIN_PCT_ROLL_3"] = df["WIN_ROLL_3"]
    df["WIN_PCT_ROLL_5"] = df["WIN_ROLL_5"]
    df["WIN_PCT_ROLL_10"] = df["WIN_ROLL_10"]

    # Exponentially-weighted rolling averages for the 3 most predictive stats.
    # EWMA gives recent games more weight than equal-weight rolling means.
    for stat, col_prefix in [("NET_RATING", "NET_RATING_EWMA"), ("OFF_RATING", "OFF_RATING_EWMA"),
                              ("WIN", "WIN_PCT_EWMA")]:
        if stat in df.columns:
            for span in [5, 10]:
                df[f"{col_prefix}_{span}"] = df.groupby("TEAM_ID")[stat].transform(
                    lambda x, s=span: x.shift(1).ewm(span=s, min_periods=3).mean()
                )

    df = compute_win_streak(df)
    return df


def _build_raptor_name_map(nba_names: np.ndarray, raptor_names: set) -> dict:
    """Map nba_api normalised player names to FiveThirtyEight RAPTOR names.

    Uses exact match first, then falls back to difflib fuzzy matching at 88%
    similarity to handle spelling differences (e.g. accents, Jr./Sr. suffixes).
    A static override dict covers the most common known mismatches.
    """
    from difflib import get_close_matches

    overrides = {
        "nene hilario": "nene",
        "metta world peace": "ron artest",
        "ron artest": "metta world peace",
        "otto porter jr.": "otto porter",
        "gary payton ii": "gary payton",
        "wendell carter jr.": "wendell carter",
        "jaren jackson jr.": "jaren jackson",
        "michael porter jr.": "michael porter",
        "larry nance jr.": "larry nance",
        "glen rice jr.": "glen rice",
        "tim hardaway jr.": "tim hardaway",
        "dennis smith jr.": "dennis smith",
        "marvin bagley iii": "marvin bagley",
        "kevin porter jr.": "kevin porter",
        "markelle fultz": "markelle fultz",
    }

    name_map: dict = {}
    for n in nba_names:
        if n is None or (isinstance(n, float) and np.isnan(n)):
            continue
        n_str = str(n)
        if n_str in raptor_names:
            name_map[n_str] = n_str
        elif n_str in overrides and overrides[n_str] in raptor_names:
            name_map[n_str] = overrides[n_str]
        else:
            hits = get_close_matches(n_str, raptor_names, n=1, cutoff=0.88)
            if hits:
                name_map[n_str] = hits[0]
    return name_map


def compute_team_raptor(df: pd.DataFrame) -> pd.DataFrame:
    """Add TEAM_RAPTOR_SUM and STAR_RAPTOR using FiveThirtyEight RAPTOR joined to player game logs.

    Joins on normalised player name with fuzzy fallback to handle spelling mismatches
    between nba_api and FiveThirtyEight (e.g. accents, Jr./Sr. suffixes).
    Uses shift(1) on previous game's roster — no leakage. NaN before 2014-15.
    """
    from src.player_ratings import load_raptor
    from nba_api.stats.static import players as nba_players

    raptor = load_raptor()
    files = glob.glob(os.path.join(PLAYER_DIR, "*.csv"))
    if raptor.empty or not files:
        df = df.copy()
        df["TEAM_RAPTOR_SUM"] = np.nan
        df["STAR_RAPTOR"] = np.nan
        return df

    # Build PLAYER_ID (int) → normalised full name using nba_api static data
    id_to_name = {p["id"]: p["full_name"].lower().strip()
                  for p in nba_players.get_players()}

    player_df = pd.concat(
        [pd.read_csv(f, dtype={"GAME_ID": str, "TEAM_ID": str}) for f in files],
        ignore_index=True,
    )
    player_df["player_name"] = player_df["PLAYER_ID"].map(id_to_name)

    # Build fuzzy name mapping: nba_api name → closest RAPTOR name
    raptor_name_set = set(raptor["player_name"].dropna().unique())
    nba_name_arr = player_df["player_name"].dropna().unique()
    name_map = _build_raptor_name_map(nba_name_arr, raptor_name_set)
    player_df["player_name"] = player_df["player_name"].map(name_map).fillna(
        player_df["player_name"]
    )

    pre_map = player_df["player_name"].notna().sum()
    matched = player_df["player_name"].isin(raptor_name_set).sum()
    print(f"  RAPTOR name mapping: {len(name_map)} nba_api names mapped; "
          f"{matched}/{pre_map} player-games have a matching RAPTOR name")

    game_info = df[["GAME_ID", "GAME_DATE", "TEAM_ID", "SEASON"]].drop_duplicates().copy()
    game_info["RAPTOR_SEASON"] = game_info["SEASON"].apply(
        lambda s: int(str(s).split("-")[0]) + 1
    )

    player_df = player_df.merge(
        game_info[["GAME_ID", "TEAM_ID", "GAME_DATE", "RAPTOR_SEASON"]],
        on=["GAME_ID", "TEAM_ID"], how="left",
    )

    # Join RAPTOR by normalised name + season
    player_df = player_df.merge(
        raptor.rename(columns={"season": "RAPTOR_SEASON"}),
        on=["player_name", "RAPTOR_SEASON"], how="left",
    )

    agg = (player_df.dropna(subset=["raptor_total"])
           .groupby(["GAME_ID", "TEAM_ID"])["raptor_total"]
           .agg(TEAM_RAPTOR_SUM="sum", STAR_RAPTOR="max")
           .reset_index())

    agg = agg.merge(game_info[["GAME_ID", "TEAM_ID", "GAME_DATE"]],
                    on=["GAME_ID", "TEAM_ID"], how="left")
    agg = agg.sort_values(["TEAM_ID", "GAME_DATE"])
    agg["TEAM_RAPTOR_SUM"] = agg.groupby("TEAM_ID")["TEAM_RAPTOR_SUM"].shift(1)
    agg["STAR_RAPTOR"] = agg.groupby("TEAM_ID")["STAR_RAPTOR"].shift(1)

    df = df.merge(agg[["GAME_ID", "TEAM_ID", "TEAM_RAPTOR_SUM", "STAR_RAPTOR"]],
                  on=["GAME_ID", "TEAM_ID"], how="left")
    covered = df["TEAM_RAPTOR_SUM"].notna().mean()
    print(f"  RAPTOR coverage: {covered:.1%} of team-games")
    return df.sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)


def compute_playoff_win_rates(df: pd.DataFrame) -> pd.DataFrame:
    """Rolling win rate in playoff home/away games specifically.
    Playoff home advantage (~60%) differs from regular season (~56%), so a team's
    track record in playoff home or away games is a distinct predictive signal."""
    if "IS_PLAYOFF" not in df.columns or "WIN" not in df.columns:
        df = df.copy()
        df["PO_H_WIN_RATE"] = np.nan
        df["PO_A_WIN_RATE"] = np.nan
        return df

    df = df.copy().sort_values(["TEAM_ID", "GAME_DATE"])

    for col, is_home in [("PO_H_WIN_RATE", True), ("PO_A_WIN_RATE", False)]:
        subset = df[(df["IS_PLAYOFF"] == 1) & (df["IS_HOME"] == is_home)].copy()
        if subset.empty:
            df[col] = np.nan
            continue
        subset[col] = (
            subset.groupby("TEAM_ID")["WIN"]
            .transform(lambda x: x.shift(1).rolling(10, min_periods=3).mean())
        )
        df = df.merge(subset[["GAME_ID", "TEAM_ID", col]],
                      on=["GAME_ID", "TEAM_ID"], how="left")
        df = df.sort_values(["TEAM_ID", "GAME_DATE"])
        df[col] = df.groupby("TEAM_ID")[col].ffill()

    return df.sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)


def compute_home_away_win_rates(df: pd.DataFrame) -> pd.DataFrame:
    """Rolling win rate computed only using home games (H) or away games (A),
    then forward-filled to all game rows so every row carries the latest value."""
    df = df.copy().sort_values(["TEAM_ID", "GAME_DATE"])

    for tag, mask in [("H", True), ("A", False)]:
        col = f"{tag}_WIN_RATE_ROLL_10"

        loc_df = df[df["IS_HOME"] == mask].copy()
        loc_df = loc_df.sort_values(["TEAM_ID", "GAME_DATE"])
        loc_df[col] = (
            loc_df.groupby("TEAM_ID")["WIN"]
            .transform(lambda x: x.shift(1).rolling(10, min_periods=3).mean())
        )

        # Merge back: location games get the value, other games get NaN
        df = df.merge(loc_df[["GAME_ID", "TEAM_ID", col]], on=["GAME_ID", "TEAM_ID"], how="left")

        # Forward-fill within each team so non-location games carry the last known rate
        df = df.sort_values(["TEAM_ID", "GAME_DATE"])
        df[col] = df.groupby("TEAM_ID")[col].ffill()

    return df.sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)


def compute_loss_streak(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy().sort_values(["TEAM_ID", "GAME_DATE"])

    def streak(series):
        shifted = series.shift(1).fillna(1).tolist()
        result, current = [], 0
        for val in shifted:
            current = current + 1 if val == 0 else 0
            result.append(current)
        return pd.Series(result, index=series.index)

    df["LOSS_STREAK"] = df.groupby("TEAM_ID")["WIN"].transform(streak)
    return df.sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)


def compute_road_trip_length(df: pd.DataFrame) -> pd.DataFrame:
    """Consecutive away games played before the current game.
    Resets to 0 whenever the team plays at home."""
    df = df.copy().sort_values(["TEAM_ID", "GAME_DATE"])

    def consec_away(series):
        shifted = series.shift(1).fillna(True).tolist()
        result, current = [], 0
        for is_home in shifted:
            current = 0 if is_home else current + 1
            result.append(current)
        return pd.Series(result, index=series.index)

    df["ROAD_TRIP_LEN"] = df.groupby("TEAM_ID")["IS_HOME"].transform(consec_away)
    return df.sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)


def compute_star_availability(df: pd.DataFrame) -> pd.DataFrame:
    """
    Injury proxy: for each team-game N, identifies the team's current star player
    (highest rolling PIE using games 1..N-1) and checks if they appeared in game N-1.
    STAR_ACTIVE = 1 means the star played last game (likely available).
    STAR_ACTIVE = 0 means absent (possible injury, load management, suspension).
    """
    files = glob.glob(os.path.join(PLAYER_DIR, "*.csv"))
    if not files:
        print("  Warning: no player data found, skipping star availability.")
        df = df.copy()
        df["STAR_ACTIVE"] = np.nan
        df["STAR_MIN_PCT"] = np.nan
        return df

    player_df = pd.concat(
        [pd.read_csv(f, dtype={"GAME_ID": str, "TEAM_ID": str}) for f in files],
        ignore_index=True,
    )

    game_dates = df[["GAME_ID", "GAME_DATE", "TEAM_ID"]].drop_duplicates()
    player_df = player_df.merge(game_dates, on=["GAME_ID", "TEAM_ID"], how="left")
    player_df = player_df.dropna(subset=["GAME_DATE"])
    player_df["GAME_DATE"] = pd.to_datetime(player_df["GAME_DATE"])
    player_df = player_df.sort_values(["TEAM_ID", "GAME_DATE"]).reset_index(drop=True)

    # Parse MIN: "MM:SS" string → decimal float (may already be float for older cached files)
    if "MIN" in player_df.columns:
        def _parse_min(v):
            if pd.isna(v):
                return np.nan
            s = str(v).strip()
            if ":" in s:
                parts = s.split(":")
                try:
                    return float(parts[0]) + float(parts[1]) / 60.0
                except (ValueError, IndexError):
                    return np.nan
            try:
                return float(s)
            except ValueError:
                return np.nan
        player_df["MIN_DEC"] = player_df["MIN"].apply(_parse_min)
        player_df["MIN_ROLL"] = (
            player_df.groupby(["TEAM_ID", "PLAYER_ID"])["MIN_DEC"]
            .transform(lambda x: x.shift(1).rolling(10, min_periods=3).mean())
        )
    else:
        player_df["MIN_DEC"] = np.nan
        player_df["MIN_ROLL"] = np.nan

    # Rolling avg PIE per player — shift(1) prevents leakage
    player_df["PIE_ROLL"] = (
        player_df.groupby(["TEAM_ID", "PLAYER_ID"])["PIE"]
        .transform(lambda x: x.shift(1).rolling(10, min_periods=3).mean())
    )

    # For each team-game, find the player with the highest rolling PIE = "star"
    star_df = (
        player_df.dropna(subset=["PIE_ROLL"])
        .sort_values("PIE_ROLL", ascending=False)
        .groupby(["TEAM_ID", "GAME_ID"], as_index=False)
        .first()[["TEAM_ID", "GAME_ID", "GAME_DATE", "PLAYER_ID"]]
        .rename(columns={"PLAYER_ID": "STAR_ID"})
    )
    star_df = star_df.sort_values(["TEAM_ID", "GAME_DATE"]).reset_index(drop=True)

    # Previous game ID per team — that's the game we check for star appearance
    star_df["PREV_GAME_ID"] = star_df.groupby("TEAM_ID")["GAME_ID"].shift(1)

    # Fast lookup: did (TEAM_ID, GAME_ID, PLAYER_ID) appear?
    appeared = set(zip(player_df["TEAM_ID"], player_df["GAME_ID"], player_df["PLAYER_ID"]))

    star_df["STAR_ACTIVE"] = [
        (1.0 if (tid, pg, sid) in appeared else 0.0)
        if (pg == pg and sid == sid)  # both non-NaN
        else np.nan
        for tid, pg, sid in zip(
            star_df["TEAM_ID"], star_df["PREV_GAME_ID"], star_df["STAR_ID"]
        )
    ]

    # STAR_MIN_PCT: star's minutes in prev game / rolling avg minutes
    # Captures partial load management (continuous signal vs binary STAR_ACTIVE)
    if "MIN_DEC" in player_df.columns:
        prev_min_df = player_df[["TEAM_ID", "GAME_ID", "PLAYER_ID", "MIN_DEC"]].copy()
        roll_min_df = player_df[["TEAM_ID", "GAME_ID", "PLAYER_ID", "MIN_ROLL"]].copy()
        star_df = star_df.merge(
            prev_min_df.rename(columns={"GAME_ID": "PREV_GAME_ID", "PLAYER_ID": "STAR_ID",
                                        "MIN_DEC": "STAR_PREV_MIN"}),
            on=["TEAM_ID", "PREV_GAME_ID", "STAR_ID"], how="left"
        )
        star_df = star_df.merge(
            roll_min_df.rename(columns={"PLAYER_ID": "STAR_ID", "MIN_ROLL": "STAR_ROLL_MIN"}),
            on=["TEAM_ID", "GAME_ID", "STAR_ID"], how="left"
        )
        star_df["STAR_MIN_PCT"] = np.where(
            (star_df["STAR_ROLL_MIN"] > 0) & star_df["STAR_ROLL_MIN"].notna()
            & star_df["STAR_PREV_MIN"].notna(),
            star_df["STAR_PREV_MIN"] / star_df["STAR_ROLL_MIN"],
            np.nan,
        )
    else:
        star_df["STAR_MIN_PCT"] = np.nan

    # --- LINEUP_STAR_SCORE: top-3 players, PIE-weighted availability ---
    top3_df = (
        player_df.dropna(subset=["PIE_ROLL"])
        .sort_values("PIE_ROLL", ascending=False)
        .groupby(["TEAM_ID", "GAME_ID"], as_index=False)
        .head(3)[["TEAM_ID", "GAME_ID", "GAME_DATE", "PLAYER_ID", "PIE_ROLL"]]
    )

    tg = top3_df[["TEAM_ID", "GAME_ID", "GAME_DATE"]].drop_duplicates().sort_values(
        ["TEAM_ID", "GAME_DATE"]
    )
    tg["PREV_GAME_ID"] = tg.groupby("TEAM_ID")["GAME_ID"].shift(1)
    top3_df = top3_df.merge(tg[["TEAM_ID", "GAME_ID", "PREV_GAME_ID"]], on=["TEAM_ID", "GAME_ID"], how="left")

    top3_df["ACTIVE"] = [
        (1.0 if (tid, pg, pid) in appeared else 0.0)
        if (pg == pg and pid == pid)
        else np.nan
        for tid, pg, pid in zip(top3_df["TEAM_ID"], top3_df["PREV_GAME_ID"], top3_df["PLAYER_ID"])
    ]

    def _weighted_score(grp):
        if grp["ACTIVE"].isna().any():
            return np.nan
        total = grp["PIE_ROLL"].sum()
        return (grp["PIE_ROLL"] * grp["ACTIVE"]).sum() / total if total > 0 else np.nan

    scores = (
        top3_df.groupby(["TEAM_ID", "GAME_ID"])
        .apply(_weighted_score)
        .reset_index(name="LINEUP_STAR_SCORE")
    )

    # ROSTER_DEPTH_PIE: minutes-weighted PIE of top-8 rotation players.
    # Captures bench depth differences that LINEUP_STAR_SCORE (top-3) misses.
    top8_df = (
        player_df.dropna(subset=["PIE_ROLL"])
        .sort_values("PIE_ROLL", ascending=False)
        .groupby(["TEAM_ID", "GAME_ID"], as_index=False)
        .head(8)[["TEAM_ID", "GAME_ID", "PIE_ROLL", "MIN_ROLL"]]
    )
    roster_pie = (
        top8_df.groupby(["TEAM_ID", "GAME_ID"])[["PIE_ROLL", "MIN_ROLL"]]
        .apply(lambda g: (g["PIE_ROLL"] * g["MIN_ROLL"].fillna(0)).sum()
               / max(g["MIN_ROLL"].fillna(0).sum(), 1e-9))
        .reset_index(name="ROSTER_DEPTH_PIE")
    )

    # STAR_IMPACT_SCORE: continuous injury signal = star's minutes_share × rolling PIE.
    # More informative than binary STAR_ACTIVE: captures partial load management and
    # multi-player injuries by weighting availability by actual on-court impact.
    star_pie = (
        player_df[["TEAM_ID", "GAME_ID", "PLAYER_ID", "PIE_ROLL"]]
        .rename(columns={"PLAYER_ID": "STAR_ID"})
    )
    star_df_full = star_df.merge(
        star_pie, on=["TEAM_ID", "GAME_ID", "STAR_ID"], how="left"
    )
    star_df["STAR_IMPACT_SCORE"] = (
        star_df_full["STAR_MIN_PCT"].fillna(0) * star_df_full["PIE_ROLL"].fillna(0)
    )

    df = df.copy()
    df = df.merge(
        star_df[["TEAM_ID", "GAME_ID", "STAR_ACTIVE", "STAR_MIN_PCT", "STAR_IMPACT_SCORE"]],
        on=["TEAM_ID", "GAME_ID"], how="left"
    )
    df = df.merge(scores, on=["TEAM_ID", "GAME_ID"], how="left")
    df = df.merge(roster_pie, on=["TEAM_ID", "GAME_ID"], how="left")
    return df.sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)


def compute_healthy_rolling(df: pd.DataFrame) -> pd.DataFrame:
    """Rolling stats using only games where STAR_ACTIVE=1.
    When a star sits out, their absence drags down the team's rolling averages even
    for future games when they return healthy. This gives a clean 'healthy team' baseline."""
    stat_map = [
        ("NET_RATING", "NET_RATING_HEALTHY_ROLL_5"),
        ("OFF_RATING", "OFF_RATING_HEALTHY_ROLL_5"),
        ("WIN",        "WIN_PCT_HEALTHY_ROLL_5"),
    ]
    df = df.copy().sort_values(["TEAM_ID", "GAME_DATE"])

    if "STAR_ACTIVE" not in df.columns:
        for _, col_out in stat_map:
            df[col_out] = np.nan
        return df.sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)

    healthy = df[df["STAR_ACTIVE"] == 1].copy()

    for raw_stat, col_out in stat_map:
        if raw_stat not in healthy.columns:
            df[col_out] = np.nan
            continue
        healthy[col_out] = healthy.groupby("TEAM_ID")[raw_stat].transform(
            lambda x: x.shift(1).rolling(5, min_periods=3).mean()
        )
        df = df.merge(
            healthy[["GAME_ID", "TEAM_ID", col_out]],
            on=["GAME_ID", "TEAM_ID"], how="left",
        )
        df[col_out] = df.groupby("TEAM_ID")[col_out].ffill()

    return df.sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)


def compute_momentum(df: pd.DataFrame) -> pd.DataFrame:
    """Linear slope of NET_RATING and OFF_RATING over the last 5 games.
    Captures whether a team is trending up or down beyond what averages show."""
    df = df.copy().sort_values(["TEAM_ID", "GAME_DATE"])

    def rolling_slope(series, window=5):
        def slope(y):
            if len(y) < 3:
                return np.nan
            return np.polyfit(np.arange(len(y)), y, 1)[0]
        return series.shift(1).rolling(window, min_periods=3).apply(slope, raw=True)

    for stat in ["NET_RATING", "OFF_RATING"]:
        if stat in df.columns:
            col = f"{stat}_MOMENTUM"
            df[col] = df.groupby("TEAM_ID")[stat].transform(
                lambda x: rolling_slope(x, window=5)
            )

    return df.sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)


def compute_rolling_minutes_load(df: pd.DataFrame) -> pd.DataFrame:
    """Compute rolling 7-day team minutes load per team-game (excludes the current game).

    Uses the raw MIN column (team total player-minutes, typically 240 per regulation game).
    A team that played 3 games in the last 7 days has a load of ~720, signalling fatigue
    beyond what back-to-back flags capture.
    """
    df = df.copy().sort_values(["TEAM_ID", "GAME_DATE"])
    df["_GD_DT"] = pd.to_datetime(df["GAME_DATE"])

    if "MIN" not in df.columns:
        df["PLAYER_MIN_LOAD_7D"] = 0.0
        return df.drop(columns=["_GD_DT"]).sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)

    df["_MIN_NUM"] = pd.to_numeric(df["MIN"], errors="coerce").fillna(240.0)

    result_parts = []
    for _team_id, grp in df.groupby("TEAM_ID", sort=False):
        grp = grp.sort_values("_GD_DT").copy()
        dates = grp["_GD_DT"].values.astype("datetime64[D]")
        mins = grp["_MIN_NUM"].values
        loads = np.empty(len(grp), dtype=float)
        for i in range(len(grp)):
            cutoff = dates[i] - np.timedelta64(7, "D")
            mask = (dates >= cutoff) & (dates < dates[i])
            loads[i] = float(mins[mask].sum())
        grp["PLAYER_MIN_LOAD_7D"] = loads
        result_parts.append(grp)

    df = pd.concat(result_parts)
    df = df.drop(columns=["_GD_DT", "_MIN_NUM"])
    return df.sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)


def add_elimination_flag(game_df: pd.DataFrame) -> pd.DataFrame:
    """Flag playoff games where at least one team faces elimination (one loss = out).

    A team faces elimination when the opponent holds 3 wins in the best-of-7 series.
    IS_ELIMINATION_GAME is 0 for all regular-season games.
    """
    if not {"HOME_SERIES_WINS", "AWAY_SERIES_WINS"}.issubset(game_df.columns):
        game_df = game_df.copy()
        game_df["IS_ELIMINATION_GAME"] = 0
        return game_df

    playoff_flag = game_df.get("IS_PLAYOFF", pd.Series(0, index=game_df.index))
    game_df = game_df.copy()
    game_df["IS_ELIMINATION_GAME"] = (
        ((game_df["HOME_SERIES_WINS"] == 3) | (game_df["AWAY_SERIES_WINS"] == 3)) &
        (playoff_flag == 1)
    ).astype(int)
    return game_df


def _per_team_hca(df: pd.DataFrame) -> dict:
    """Compute per-team home court advantage in ELO points from historical win rates.
    A team with a larger home/away differential gets a higher HCA than the flat 100-pt default."""
    home_wr = df[df["IS_HOME"]].groupby("TEAM_ID")["WIN"].mean()
    away_wr = df[~df["IS_HOME"]].groupby("TEAM_ID")["WIN"].mean()
    hca = {}
    for tid in set(home_wr.index) | set(away_wr.index):
        hw = home_wr.get(tid, 0.5)
        aw = away_wr.get(tid, 0.5)
        # NBA average differential ~0.15 → 100 ELO pts; clamp to [0, 300]
        hca[str(tid)] = float(np.clip((hw - aw) / 0.15 * 100, 0, 300))
    return hca


def compute_elo_ratings(df: pd.DataFrame, hca_map: dict = None) -> pd.DataFrame:
    """Adds pre-game ELO rating for each team-game row.

    ELO is a cumulative quality estimate updated after every game.
    Home team gets a per-team HCA advantage (defaults to 100 pts) in expected-win calculation.
    Each season, ELO regresses 1/3 of the way back to 1505 to account for roster turnover.
    The stored ELO is the value *before* the game resolves (leakage-free)."""
    K = 20
    HOME_ADVANTAGE = 100
    INITIAL_ELO = 1500
    MEAN_ELO = 1505
    REGRESSION = 1 / 3

    df = df.copy().sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)
    df["ELO"] = np.nan

    elo_map: dict = {}
    current_season = None
    # Buffer: game_id -> list of (df_idx, team_id, is_home, win)
    pending: dict = {}

    for idx, row in df.iterrows():
        team_id = str(row["TEAM_ID"])
        season = row["SEASON"]
        game_id = row["GAME_ID"]

        # Regress ELO toward mean at start of each new season
        if season != current_season:
            current_season = season
            for tid in elo_map:
                elo_map[tid] += REGRESSION * (MEAN_ELO - elo_map[tid])

        if team_id not in elo_map:
            elo_map[team_id] = INITIAL_ELO

        # Record pre-game ELO (leakage-free)
        df.at[idx, "ELO"] = elo_map[team_id]

        win_val = row.get("WIN", np.nan)
        is_home = row["IS_HOME"]
        if game_id not in pending:
            pending[game_id] = []
        pending[game_id].append((idx, team_id, is_home, win_val))

        # Once both teams are buffered, update ELO for the game
        if len(pending[game_id]) == 2:
            entries = pending.pop(game_id)
            home = next((e for e in entries if e[2] == 1), None)
            away = next((e for e in entries if e[2] == 0), None)
            if home is None or away is None:
                continue
            _, home_tid, _, home_win = home
            _, away_tid, _, _ = away

            elo_h = elo_map[home_tid]
            elo_a = elo_map[away_tid]
            hca = hca_map.get(home_tid, HOME_ADVANTAGE) if hca_map else HOME_ADVANTAGE
            expected_h = 1 / (1 + 10 ** ((elo_a - elo_h - hca) / 400))
            actual_h = float(home_win) if not pd.isna(home_win) else 0.5

            elo_map[home_tid] = elo_h + K * (actual_h - expected_h)
            elo_map[away_tid] = elo_a + K * ((1 - actual_h) - (1 - expected_h))

    return df.sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)


def compute_sos(df: pd.DataFrame) -> pd.DataFrame:
    """Strength of schedule: rolling avg of opponent NET_RATING_ROLL_10."""
    df = df.copy()
    opp = df[["GAME_ID", "TEAM_ID", "NET_RATING_ROLL_10"]].rename(
        columns={"TEAM_ID": "OPP_ID", "NET_RATING_ROLL_10": "OPP_NET_ROLL_10"}
    )
    df = df.merge(opp, on="GAME_ID", how="left")
    df = df[df["TEAM_ID"] != df["OPP_ID"]].copy()

    df = df.sort_values(["TEAM_ID", "GAME_DATE"])
    df["SOS_ROLL_10"] = (
        df.groupby("TEAM_ID")["OPP_NET_ROLL_10"]
        .transform(lambda x: x.shift(1).rolling(10, min_periods=3).mean())
    )
    df.drop(columns=["OPP_ID", "OPP_NET_ROLL_10"], inplace=True)
    return df.sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)


def compute_opp_adjusted_net_rating(df: pd.DataFrame) -> pd.DataFrame:
    """Schedule-corrected rolling net rating: NET_RATING_ROLL_10 − SOS_ROLL_10.

    A team beating average opponents by 8 pts/100 while facing top-10 offences is
    more impressive than the same margin against bottom-10 opponents.
    Requires compute_sos() and compute_rolling_features() to have run first.
    """
    df = df.copy()
    if "NET_RATING_ROLL_10" in df.columns and "SOS_ROLL_10" in df.columns:
        df["OPP_ADJ_NET_10"] = df["NET_RATING_ROLL_10"] - df["SOS_ROLL_10"]
    else:
        df["OPP_ADJ_NET_10"] = np.nan
    return df


def compute_opp_adjusted_def_rating(df: pd.DataFrame) -> pd.DataFrame:
    """Schedule-corrected rolling defensive rating: DEF_RATING_ROLL_10 − OPP_OFF_SOS_10.

    A team holding good offenses to 108 pts/100 is more impressive than the same
    figure against bad offenses. OPP_OFF_SOS_10 = rolling avg of opponents'
    OFF_RATING_ROLL_10 over the last 10 games (shifted to avoid leakage).
    Lower OPP_ADJ_DEF_10 = better defence (same direction as raw DEF_RATING).
    """
    df = df.copy()
    if "OFF_RATING_ROLL_10" not in df.columns or "DEF_RATING_ROLL_10" not in df.columns:
        df["OPP_ADJ_DEF_10"] = np.nan
        return df

    opp = df[["GAME_ID", "TEAM_ID", "OFF_RATING_ROLL_10"]].rename(
        columns={"TEAM_ID": "OPP_ID", "OFF_RATING_ROLL_10": "OPP_OFF_ROLL_10"}
    )
    df = df.merge(opp, on="GAME_ID", how="left")
    df = df[df["TEAM_ID"] != df["OPP_ID"]].copy()

    df = df.sort_values(["TEAM_ID", "GAME_DATE"])
    df["OPP_OFF_SOS_10"] = (
        df.groupby("TEAM_ID")["OPP_OFF_ROLL_10"]
        .transform(lambda x: x.shift(1).rolling(10, min_periods=3).mean())
    )
    df["OPP_ADJ_DEF_10"] = df["DEF_RATING_ROLL_10"] - df["OPP_OFF_SOS_10"]
    df.drop(columns=["OPP_ID", "OPP_OFF_ROLL_10", "OPP_OFF_SOS_10"], inplace=True)
    return df.sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)


def add_season_phase(df: pd.DataFrame) -> pd.DataFrame:
    """Encode season phase as a numeric feature for the per-team DataFrame.

    0 = early season (games 1–20): rolling windows unreliable, roster unsettled
    1 = mid season (21–60): stable estimate window
    2 = late regular season (61–82): load management, resting
    3 = playoffs (>82 or GAME_ID prefix 004)

    Uses GAME_NUM if available, otherwise defaults to 1 (mid-season).
    """
    df = df.copy()
    if "GAME_NUM" not in df.columns:
        df["SEASON_PHASE"] = 1.0
        return df

    phase = np.select(
        [df["GAME_NUM"] <= 20, df["GAME_NUM"] <= 60, df["GAME_NUM"] <= 82],
        [0.0, 1.0, 2.0],
        default=3.0,
    )
    # Playoff games have a distinct GAME_ID prefix (004*) — override if flagged
    if "IS_PLAYOFF" in df.columns:
        phase = np.where(df["IS_PLAYOFF"] == 1, 3.0, phase)
    df["SEASON_PHASE"] = phase
    return df


def pivot_to_game_level(df: pd.DataFrame) -> pd.DataFrame:
    home_df = df[df["IS_HOME"]].copy()
    away_df = df[~df["IS_HOME"]].copy()

    rename_home = {c: f"HOME_{c}" for c in home_df.columns if c not in ["GAME_ID", "GAME_DATE", "SEASON"]}
    rename_away = {c: f"AWAY_{c}" for c in away_df.columns if c not in ["GAME_ID", "GAME_DATE", "SEASON"]}

    home_df = home_df.rename(columns=rename_home)
    away_df = away_df.rename(columns=rename_away)

    return home_df.merge(away_df, on=["GAME_ID", "GAME_DATE", "SEASON"], how="inner")


def compute_differential_features(game_df: pd.DataFrame) -> pd.DataFrame:
    game_df = game_df.copy()

    for stat, window in DIFF_STATS:
        if window is None:
            home_col, away_col = f"HOME_{stat}", f"AWAY_{stat}"
            diff_col = f"DIFF_{stat}"
        else:
            home_col = f"HOME_{stat}_ROLL_{window}"
            away_col = f"AWAY_{stat}_ROLL_{window}"
            diff_col = f"DIFF_{stat}_{window}"

        if home_col in game_df.columns and away_col in game_df.columns:
            game_df[diff_col] = game_df[home_col] - game_df[away_col]

    if "HOME_REST_DAYS" in game_df.columns and "AWAY_REST_DAYS" in game_df.columns:
        game_df["DIFF_REST_DAYS"] = game_df["HOME_REST_DAYS"] - game_df["AWAY_REST_DAYS"]

    if "HOME_PACE_ROLL_10" in game_df.columns and "AWAY_PACE_ROLL_10" in game_df.columns:
        game_df["PACE_MISMATCH"] = (game_df["HOME_PACE_ROLL_10"] - game_df["AWAY_PACE_ROLL_10"]).abs()

    if "HOME_PO_H_WIN_RATE" in game_df.columns and "AWAY_PO_A_WIN_RATE" in game_df.columns:
        game_df["DIFF_PLAYOFF_WIN_RATE"] = game_df["HOME_PO_H_WIN_RATE"] - game_df["AWAY_PO_A_WIN_RATE"]


    for stat, window in EWMA_DIFF_STATS:
        home_col = f"HOME_{stat}_{window}"
        away_col = f"AWAY_{stat}_{window}"
        diff_col = f"DIFF_{stat}_{window}"
        if home_col in game_df.columns and away_col in game_df.columns:
            game_df[diff_col] = game_df[home_col] - game_df[away_col]

    # Opponent-adjusted net rating differential
    if "HOME_OPP_ADJ_NET_10" in game_df.columns and "AWAY_OPP_ADJ_NET_10" in game_df.columns:
        game_df["DIFF_OPP_ADJ_NET_10"] = (
            game_df["HOME_OPP_ADJ_NET_10"] - game_df["AWAY_OPP_ADJ_NET_10"]
        )

    # STAR_IMPACT_SCORE differential
    if "HOME_STAR_IMPACT_SCORE" in game_df.columns and "AWAY_STAR_IMPACT_SCORE" in game_df.columns:
        game_df["DIFF_STAR_IMPACT_SCORE"] = (
            game_df["HOME_STAR_IMPACT_SCORE"] - game_df["AWAY_STAR_IMPACT_SCORE"]
        )

    # Opponent-adjusted defensive rating differential (Tier 4)
    if "HOME_OPP_ADJ_DEF_10" in game_df.columns and "AWAY_OPP_ADJ_DEF_10" in game_df.columns:
        game_df["DIFF_OPP_ADJ_DEF_10"] = (
            game_df["HOME_OPP_ADJ_DEF_10"] - game_df["AWAY_OPP_ADJ_DEF_10"]
        )

    return game_df


def add_target(game_df: pd.DataFrame) -> pd.DataFrame:
    game_df = game_df.copy()
    game_df["HOME_WIN"] = (game_df["HOME_WL"] == "W").astype(int)
    return game_df


def add_bubble_flag(game_df: pd.DataFrame) -> pd.DataFrame:
    game_df = game_df.copy()
    game_df["IS_BUBBLE_GAME"] = (
        (game_df["SEASON"] == "2019-20") &
        (game_df["GAME_DATE"] >= "2020-07-30")
    ).astype(int)
    return game_df


def add_playoff_flag(game_df: pd.DataFrame) -> pd.DataFrame:
    game_df = game_df.copy()
    if "HOME_IS_PLAYOFF" in game_df.columns:
        game_df["IS_PLAYOFF"] = game_df["HOME_IS_PLAYOFF"].fillna(0).astype(int)
    else:
        game_df["IS_PLAYOFF"] = game_df["GAME_ID"].str.startswith("004").astype(int)
    return game_df


def compute_h2h_features(game_df: pd.DataFrame) -> pd.DataFrame:
    """Rolling head-to-head win rate for the home team vs this specific opponent.
    Uses the last 10 meetings regardless of venue, shift(1) to prevent leakage.
    NaN (first-ever meeting) is filled with 0.5 (no prior information)."""
    game_df = game_df.copy().sort_values(["GAME_DATE", "GAME_ID"])

    # Build long format: one row per team perspective per game
    home_view = game_df[["GAME_ID", "GAME_DATE", "HOME_TEAM_ID", "AWAY_TEAM_ID", "HOME_WIN"]].copy()
    home_view.columns = ["GAME_ID", "GAME_DATE", "TEAM", "OPP", "WIN"]

    away_view = game_df[["GAME_ID", "GAME_DATE", "AWAY_TEAM_ID", "HOME_TEAM_ID", "HOME_WIN"]].copy()
    away_view.columns = ["GAME_ID", "GAME_DATE", "TEAM", "OPP", "WIN"]
    away_view["WIN"] = 1 - away_view["WIN"]

    long_df = pd.concat([home_view, away_view], ignore_index=True).sort_values(["GAME_DATE", "GAME_ID"])

    long_df["H2H_WIN_RATE"] = (
        long_df.groupby(["TEAM", "OPP"])["WIN"]
        .transform(lambda x: x.shift(1).rolling(10, min_periods=1).mean())
    )

    # Pull home team's rate back into game_df
    home_h2h = long_df.merge(
        game_df[["GAME_ID", "HOME_TEAM_ID", "AWAY_TEAM_ID"]],
        left_on=["GAME_ID", "TEAM", "OPP"],
        right_on=["GAME_ID", "HOME_TEAM_ID", "AWAY_TEAM_ID"],
        how="inner",
    )[["GAME_ID", "H2H_WIN_RATE"]].rename(columns={"H2H_WIN_RATE": "HOME_H2H_WIN_RATE"})

    game_df = game_df.merge(home_h2h, on="GAME_ID", how="left")
    game_df["HOME_H2H_WIN_RATE"] = game_df["HOME_H2H_WIN_RATE"].fillna(0.5)
    return game_df


def compute_within_series_stats(game_df: pd.DataFrame) -> pd.DataFrame:
    """
    For each playoff game, compute rolling stats for each team
    against this specific opponent in the current series.

    Adds columns:
    - HOME_SERIES_OFF_RTG: home team's avg offensive rating in this series (excluding current game)
    - AWAY_SERIES_OFF_RTG: same for away team
    - HOME_SERIES_DEF_RTG: home team's avg defensive rating in this series
    - AWAY_SERIES_DEF_RTG: same for away team
    - HOME_SERIES_NET_RTG: home off - def (or direct net rating avg)
    - AWAY_SERIES_NET_RTG: away off - def
    - DIFF_SERIES_NET_RTG: home - away
    - HOME_SERIES_WIN_PCT: home team win% in this series so far
    - AWAY_SERIES_WIN_PCT: away team win% in this series so far

    Regular season games get NaN for all columns.
    """
    game_df = game_df.copy().sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)

    new_cols = [
        "HOME_SERIES_OFF_RTG", "AWAY_SERIES_OFF_RTG",
        "HOME_SERIES_DEF_RTG", "AWAY_SERIES_DEF_RTG",
        "HOME_SERIES_NET_RTG", "AWAY_SERIES_NET_RTG",
        "DIFF_SERIES_NET_RTG",
        "HOME_SERIES_WIN_PCT", "AWAY_SERIES_WIN_PCT",
    ]
    for col in new_cols:
        game_df[col] = np.nan

    playoff_mask = game_df.get("IS_PLAYOFF", pd.Series(0, index=game_df.index)) == 1
    if not playoff_mask.any():
        return game_df

    has_off = "HOME_OFF_RATING" in game_df.columns and "AWAY_OFF_RATING" in game_df.columns
    has_def = "HOME_DEF_RATING" in game_df.columns and "AWAY_DEF_RATING" in game_df.columns
    has_net = "HOME_NET_RATING" in game_df.columns and "AWAY_NET_RATING" in game_df.columns
    has_pts = "HOME_PTS" in game_df.columns and "AWAY_PTS" in game_df.columns

    playoff = game_df[playoff_mask].copy()
    playoff["_SK"] = playoff.apply(
        lambda r: (
            r["SEASON"],
            min(str(r["HOME_TEAM_ID"]), str(r["AWAY_TEAM_ID"])),
            max(str(r["HOME_TEAM_ID"]), str(r["AWAY_TEAM_ID"])),
        ),
        axis=1,
    )

    def _nanmean(lst):
        vals = [v for v in lst if pd.notna(v)]
        return float(np.mean(vals)) if vals else np.nan

    for _key, grp in playoff.groupby("_SK", sort=True):
        grp = grp.sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=False)
        # "index" column now holds original game_df integer positions

        for i in range(1, len(grp)):  # game 0 has no prior series games
            df_idx = grp.iloc[i]["index"]
            row = grp.iloc[i]
            home_team = str(row["HOME_TEAM_ID"])
            away_team = str(row["AWAY_TEAM_ID"])

            h_off, h_def, h_net, h_wins = [], [], [], []
            a_off, a_def, a_net, a_wins = [], [], [], []

            for j in range(i):
                p = grp.iloc[j]
                ph = str(p["HOME_TEAM_ID"])

                # Accumulate stats for the current game's home team
                if ph == home_team:
                    if has_off:
                        h_off.append(p["HOME_OFF_RATING"])
                    if has_def:
                        h_def.append(p["HOME_DEF_RATING"])
                    if has_net:
                        h_net.append(p["HOME_NET_RATING"])
                    elif has_pts:
                        h_net.append(p["HOME_PTS"] - p["AWAY_PTS"])
                    h_wins.append(1 if p["HOME_WIN"] == 1 else 0)
                else:
                    if has_off:
                        h_off.append(p["AWAY_OFF_RATING"])
                    if has_def:
                        h_def.append(p["AWAY_DEF_RATING"])
                    if has_net:
                        h_net.append(p["AWAY_NET_RATING"])
                    elif has_pts:
                        h_net.append(p["AWAY_PTS"] - p["HOME_PTS"])
                    h_wins.append(0 if p["HOME_WIN"] == 1 else 1)

                # Accumulate stats for the current game's away team
                if ph == away_team:
                    if has_off:
                        a_off.append(p["HOME_OFF_RATING"])
                    if has_def:
                        a_def.append(p["HOME_DEF_RATING"])
                    if has_net:
                        a_net.append(p["HOME_NET_RATING"])
                    elif has_pts:
                        a_net.append(p["HOME_PTS"] - p["AWAY_PTS"])
                    a_wins.append(1 if p["HOME_WIN"] == 1 else 0)
                else:
                    if has_off:
                        a_off.append(p["AWAY_OFF_RATING"])
                    if has_def:
                        a_def.append(p["AWAY_DEF_RATING"])
                    if has_net:
                        a_net.append(p["AWAY_NET_RATING"])
                    elif has_pts:
                        a_net.append(p["AWAY_PTS"] - p["HOME_PTS"])
                    a_wins.append(0 if p["HOME_WIN"] == 1 else 1)

            h_off_m = _nanmean(h_off)
            h_def_m = _nanmean(h_def)
            h_net_m = (_nanmean(h_net) if h_net
                       else (h_off_m - h_def_m
                             if pd.notna(h_off_m) and pd.notna(h_def_m) else np.nan))
            a_off_m = _nanmean(a_off)
            a_def_m = _nanmean(a_def)
            a_net_m = (_nanmean(a_net) if a_net
                       else (a_off_m - a_def_m
                             if pd.notna(a_off_m) and pd.notna(a_def_m) else np.nan))

            game_df.at[df_idx, "HOME_SERIES_OFF_RTG"] = h_off_m
            game_df.at[df_idx, "HOME_SERIES_DEF_RTG"] = h_def_m
            game_df.at[df_idx, "HOME_SERIES_NET_RTG"] = h_net_m
            game_df.at[df_idx, "HOME_SERIES_WIN_PCT"] = _nanmean(h_wins) if h_wins else np.nan
            game_df.at[df_idx, "AWAY_SERIES_OFF_RTG"] = a_off_m
            game_df.at[df_idx, "AWAY_SERIES_DEF_RTG"] = a_def_m
            game_df.at[df_idx, "AWAY_SERIES_NET_RTG"] = a_net_m
            game_df.at[df_idx, "AWAY_SERIES_WIN_PCT"] = _nanmean(a_wins) if a_wins else np.nan
            if pd.notna(h_net_m) and pd.notna(a_net_m):
                game_df.at[df_idx, "DIFF_SERIES_NET_RTG"] = h_net_m - a_net_m

    covered = game_df["HOME_SERIES_NET_RTG"].notna().sum()
    print(f"  Within-series stats: {covered} playoff games with prior series data")
    return game_df


def compute_series_context(game_df: pd.DataFrame) -> pd.DataFrame:
    """For each playoff game, compute pre-game series state (no leakage).
    Regular season games get 0 for all columns."""
    game_df = game_df.copy().sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)

    game_df["SERIES_GAME_NUM"] = 0
    game_df["HOME_SERIES_WINS"] = 0
    game_df["AWAY_SERIES_WINS"] = 0
    game_df["SERIES_LEAD"] = 0

    playoff_mask = game_df["IS_PLAYOFF"] == 1
    if not playoff_mask.any():
        return game_df

    playoff = game_df[playoff_mask].copy()

    series_key = playoff.apply(
        lambda r: (
            r["SEASON"],
            min(str(r["HOME_TEAM_ID"]), str(r["AWAY_TEAM_ID"])),
            max(str(r["HOME_TEAM_ID"]), str(r["AWAY_TEAM_ID"])),
        ),
        axis=1,
    )
    playoff["_SERIES_KEY"] = series_key

    records = {}
    for _key, grp in playoff.groupby("_SERIES_KEY", sort=True):
        grp = grp.sort_values(["GAME_DATE", "GAME_ID"])
        cum_home, cum_away = 0, 0
        for i, (idx, row) in enumerate(grp.iterrows()):
            records[idx] = {
                "SERIES_GAME_NUM": i + 1,
                "HOME_SERIES_WINS": cum_home,
                "AWAY_SERIES_WINS": cum_away,
                "SERIES_LEAD": cum_home - cum_away,
            }
            if row["HOME_WIN"] == 1:
                cum_home += 1
            else:
                cum_away += 1

    for col in ("SERIES_GAME_NUM", "HOME_SERIES_WINS", "AWAY_SERIES_WINS", "SERIES_LEAD"):
        game_df[col] = game_df[col].astype(float)
        game_df.loc[list(records.keys()), col] = [records[idx][col] for idx in records]

    # Elimination pressure flags: 1 when the team faces elimination if they lose this game.
    # AWAY_SERIES_WINS==3 → home is one loss away from being swept; HOME_AWAY_WINS==3 → away faces same.
    # SERIES_HOME_LEVERAGE captures "down in series and playing late" — the desperation multiplier.
    game_df["HOME_MUST_WIN"] = (
        (game_df["IS_PLAYOFF"] == 1) & (game_df["AWAY_SERIES_WINS"] == 3)
    ).astype(int)
    game_df["AWAY_MUST_WIN"] = (
        (game_df["IS_PLAYOFF"] == 1) & (game_df["HOME_SERIES_WINS"] == 3)
    ).astype(int)
    game_df["SERIES_HOME_LEVERAGE"] = np.where(
        (game_df["IS_PLAYOFF"] == 1) & (game_df["SERIES_LEAD"] < 0),
        game_df["SERIES_GAME_NUM"] * (-game_df["SERIES_LEAD"]),
        0,
    )
    # DIFF computed here because compute_differential_features runs before this function
    game_df["DIFF_MUST_WIN"] = (
        game_df["HOME_MUST_WIN"].astype(float) - game_df["AWAY_MUST_WIN"].astype(float)
    )

    return game_df


def compute_interaction_features(game_df: pd.DataFrame) -> pd.DataFrame:
    """Polynomial interaction terms for compounding effects that a linear model can't capture.
    All inputs must already be computed (call after compute_differential_features)."""
    game_df = game_df.copy()

    if "DIFF_ELO" in game_df.columns and "DIFF_NET_RATING_EWMA_10" in game_df.columns:
        game_df["INT_ELO_X_FORM"] = game_df["DIFF_ELO"] * game_df["DIFF_NET_RATING_EWMA_10"]

    if "IS_PLAYOFF" in game_df.columns and "DIFF_ELO" in game_df.columns:
        game_df["INT_PLAYOFF_X_ELO"] = game_df["IS_PLAYOFF"] * game_df["DIFF_ELO"]

    if "HOME_IS_B2B" in game_df.columns and "DIFF_NET_RATING_EWMA_10" in game_df.columns:
        game_df["INT_HOME_B2B_X_FORM"] = game_df["HOME_IS_B2B"] * game_df["DIFF_NET_RATING_EWMA_10"]

    if "SERIES_LEAD" in game_df.columns and "DIFF_ELO" in game_df.columns:
        game_df["INT_SERIES_X_ELO"] = game_df["SERIES_LEAD"] * game_df["DIFF_ELO"]

    if "DIFF_STAR_IMPACT_SCORE" in game_df.columns and "DIFF_NET_RATING_EWMA_10" in game_df.columns:
        game_df["INT_STAR_X_FORM"] = game_df["DIFF_STAR_IMPACT_SCORE"] * game_df["DIFF_NET_RATING_EWMA_10"]

    # --------------------------------------------------------------------------
    # Road favorite features (May 2026)
    # Error analysis shows model severely underestimates home upsets vs road favorites:
    # - 172 errors: predicted away win, actual home win (underrated home)
    # - 46 errors: predicted home win, actual away win (overrated home)
    # Model miscalibrated especially for strong road favorites (predicted 7% home, actual 37%).
    # --------------------------------------------------------------------------
    if "DIFF_ELO" in game_df.columns:
        # ROAD_FAVORITE: 1 when away team has higher ELO (DIFF_ELO < 0)
        game_df["ROAD_FAVORITE"] = (game_df["DIFF_ELO"] < 0).astype(int)
        
        # ROAD_FAV_STRENGTH: how much stronger the road team is (0 for home favorite games)
        # Positive = stronger road favorite, captures upset potential magnitude
        game_df["ROAD_FAV_STRENGTH"] = np.clip(-game_df["DIFF_ELO"], 0, None)
        
        # HOME_UPSET_POTENTIAL: interaction of road favorite strength with home court
        # Higher = more upset potential (strong road fav + home court = undervalued)
        # Uses log1p to dampen extreme values while preserving signal
        game_df["HOME_UPSET_POTENTIAL"] = np.log1p(game_df["ROAD_FAV_STRENGTH"])
    
    # Home favorite on B2B: these games have 5.8% worse accuracy, add explicit interaction
    if "DIFF_ELO" in game_df.columns and "HOME_IS_B2B" in game_df.columns:
        game_df["HOME_FAV_B2B"] = (
            (game_df["DIFF_ELO"] > 0).astype(int) * game_df["HOME_IS_B2B"]
        )
    
    # Both teams on B2B: fatigue effects may cancel out differently
    if "HOME_IS_B2B" in game_df.columns and "AWAY_IS_B2B" in game_df.columns:
        game_df["BOTH_B2B"] = (
            game_df["HOME_IS_B2B"] * game_df["AWAY_IS_B2B"]
        )

    return game_df


def compute_referee_features(game_df: pd.DataFrame) -> pd.DataFrame:
    """Join rolling referee home-win rates onto game_df.

    For each game, looks up the 3 assigned officials and uses their rolling
    home-win rate over the previous 100 games they officiated as a feature.
    A crew with REF_HOME_WIN_RATE > 0.62 has a documented pro-home bias.
    shift(1) prevents leakage (current game not included in the rolling window).
    """
    from src.fetch import load_referee_data
    ref_df = load_referee_data()
    if ref_df.empty:
        game_df = game_df.copy()
        game_df["REF_HOME_WIN_RATE"] = np.nan
        game_df["REF_HOME_WIN_RATE_STD"] = np.nan
        return game_df

    game_df = game_df.copy()

    # Build per-game home-win flag
    gid_home_win = game_df.set_index("GAME_ID")["HOME_WIN"].to_dict()
    ref_df = ref_df[ref_df["GAME_ID"].isin(gid_home_win)].copy()
    ref_df["HOME_WIN"] = ref_df["GAME_ID"].map(gid_home_win)
    ref_df["GAME_DATE"] = ref_df["GAME_ID"].map(game_df.set_index("GAME_ID")["GAME_DATE"].to_dict())
    ref_df = ref_df.dropna(subset=["HOME_WIN", "GAME_DATE"])
    ref_df["GAME_DATE"] = pd.to_datetime(ref_df["GAME_DATE"])
    ref_df = ref_df.sort_values(["OFFICIAL_ID", "GAME_DATE"]).reset_index(drop=True)

    # Rolling home-win rate per official (shift(1) = exclude current game)
    ref_df["REF_WIN_ROLL"] = (
        ref_df.groupby("OFFICIAL_ID")["HOME_WIN"]
        .transform(lambda x: x.shift(1).rolling(100, min_periods=20).mean())
    )

    # Average across the 3 officials per game
    crew_stats = (
        ref_df.groupby("GAME_ID")["REF_WIN_ROLL"]
        .agg(REF_HOME_WIN_RATE="mean", REF_HOME_WIN_RATE_STD="std")
        .reset_index()
    )
    crew_stats["REF_HOME_WIN_RATE_STD"] = crew_stats["REF_HOME_WIN_RATE_STD"].fillna(0.0)

    game_df = game_df.merge(crew_stats, on="GAME_ID", how="left")
    covered = game_df["REF_HOME_WIN_RATE"].notna().sum()
    print(f"  Referee features: {covered}/{len(game_df)} games ({100*covered/len(game_df):.1f}%)")
    return game_df


def merge_misc_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Merge per-game misc stats (paint pts, fast break pts, 2nd-chance pts, pts off turnovers)
    into the team-level dataframe before pivoting. Uses file cache in data/raw/misc/."""
    files = glob.glob(os.path.join(MISC_DIR, "*.csv"))
    if not files:
        print("  Misc stats: no cached files found, skipping.")
        return df

    misc_df = pd.concat(
        [pd.read_csv(f, dtype={"GAME_ID": str, "TEAM_ID": str}) for f in files],
        ignore_index=True,
    ).drop_duplicates(subset=["GAME_ID", "TEAM_ID"])

    misc_cols = [c for c in misc_df.columns if c not in ("GAME_ID", "TEAM_ID")]
    before = len(df)
    df = df.merge(misc_df[["GAME_ID", "TEAM_ID"] + misc_cols],
                  on=["GAME_ID", "TEAM_ID"], how="left")
    covered = df[misc_cols[0]].notna().sum() if misc_cols else 0
    print(f"  Misc stats merged: {covered}/{before} team-games ({100*covered/before:.1f}%)")
    return df


def merge_hustle_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Join prior-season hustle stats (deflections, contested shots, box-outs etc.) to team-games.

    NBA hustle tracking started in 2015-16. For a game in season S, joins the team's
    per-game hustle averages from season S-1 to avoid lookahead bias.
    Falls back gracefully to NaN if no cache exists.
    """
    from src.fetch import HUSTLE_DIR, HUSTLE_COLS
    hustle_stat_cols = [c for c in HUSTLE_COLS if c != "TEAM_ID"]
    files = glob.glob(os.path.join(HUSTLE_DIR, "*.csv"))
    if not files:
        print("  Hustle stats: no cached files found — run 'fetch-hustle' first. Skipping.")
        for col in hustle_stat_cols:
            df[col] = np.nan
        return df

    hustle_df = pd.concat(
        [pd.read_csv(f, dtype={"TEAM_ID": str}) for f in files],
        ignore_index=True,
    )

    def _next_season(s: str) -> str:
        try:
            y1, y2 = s.split("-")
            return f"{int(y1)+1}-{str(int(y2)+1).zfill(2)}"
        except Exception:
            return None

    hustle_df["APPLY_SEASON"] = hustle_df["SEASON"].apply(_next_season)
    hustle_df = hustle_df.dropna(subset=["APPLY_SEASON"])
    keep_cols = [c for c in hustle_stat_cols if c in hustle_df.columns]
    hustle_df = (
        hustle_df[["TEAM_ID", "APPLY_SEASON"] + keep_cols]
        .rename(columns={"APPLY_SEASON": "SEASON"})
        .drop_duplicates(subset=["TEAM_ID", "SEASON"])
    )

    df = df.merge(hustle_df, on=["TEAM_ID", "SEASON"], how="left")
    covered = df["DEFLECTIONS"].notna().mean() if "DEFLECTIONS" in df.columns else 0.0
    print(f"  Hustle stats merged: {covered:.1%} of team-games covered")
    return df


def merge_estimated_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Join prior-season NBA estimated team metrics (E_NET_RATING etc.) to team-games.

    For a game in season S, joins the team's estimated metrics from season S-1.
    This avoids any lookahead bias — the estimates are finalized before the new
    season starts. Falls back to NaN for the first season in the dataset.
    """
    from src.fetch import EST_METRICS_DIR, EST_METRICS_COLS
    est_stat_cols = [c for c in EST_METRICS_COLS if c != "TEAM_ID"]
    files = glob.glob(os.path.join(EST_METRICS_DIR, "*.csv"))
    if not files:
        print("  Estimated metrics: no cached files — run 'fetch-estimated-metrics' first. Skipping.")
        for col in est_stat_cols:
            df[col] = np.nan
        return df

    est_df = pd.concat(
        [pd.read_csv(f, dtype={"TEAM_ID": str}) for f in files],
        ignore_index=True,
    )

    def _next_season(s: str) -> str:
        try:
            y1, y2 = s.split("-")
            return f"{int(y1)+1}-{str(int(y2)+1).zfill(2)}"
        except Exception:
            return None

    est_df["APPLY_SEASON"] = est_df["SEASON"].apply(_next_season)
    est_df = est_df.dropna(subset=["APPLY_SEASON"])
    keep_cols = [c for c in est_stat_cols if c in est_df.columns]
    est_df = (
        est_df[["TEAM_ID", "APPLY_SEASON"] + keep_cols]
        .rename(columns={"APPLY_SEASON": "SEASON"})
        .drop_duplicates(subset=["TEAM_ID", "SEASON"])
    )

    df = df.merge(est_df, on=["TEAM_ID", "SEASON"], how="left")
    covered = df["E_NET_RATING"].notna().mean() if "E_NET_RATING" in df.columns else 0.0
    print(f"  Estimated metrics merged: {covered:.1%} of team-games covered")
    return df


def merge_clutch_stats(game_df: pd.DataFrame) -> pd.DataFrame:
    """Join previous-season clutch advanced stats onto each game (leakage-free).

    For a game in season S, uses the team's clutch NET_RATING from season S-1.
    First season in dataset falls back to NaN (imputed to median by model pipeline).
    Only regular-season clutch files are used (more games → more stable estimates).
    """
    reg_files = [
        f for f in glob.glob(os.path.join(CLUTCH_DIR, "*.csv"))
        if "_playoffs" not in os.path.basename(f)
    ]
    if not reg_files:
        return game_df

    clutch_df = pd.concat(
        [pd.read_csv(f, dtype={"TEAM_ID": str}) for f in reg_files],
        ignore_index=True,
    )

    # Map season S → applies to season S+1 games (no in-season leakage)
    def _next_season(s):
        y1, y2 = s.split("-")
        return f"{int(y1)+1}-{str(int(y2)+1).zfill(2)}"
    clutch_df["APPLY_SEASON"] = clutch_df["SEASON"].apply(_next_season)

    stat_cols = [c for c in clutch_df.columns if c not in ("TEAM_ID", "SEASON", "APPLY_SEASON")]

    # Merge home team clutch stats
    home_merge = (
        clutch_df.drop(columns=["SEASON"])
        .rename(columns={"TEAM_ID": "HOME_TEAM_ID", "APPLY_SEASON": "SEASON"})
        .rename(columns={c: f"HOME_CLUTCH_{c}" for c in stat_cols})
    )
    home_cols = ["HOME_TEAM_ID", "SEASON"] + [f"HOME_CLUTCH_{c}" for c in stat_cols]
    game_df = game_df.merge(home_merge[home_cols], on=["HOME_TEAM_ID", "SEASON"], how="left")

    # Merge away team clutch stats
    away_merge = (
        clutch_df.drop(columns=["SEASON"])
        .rename(columns={"TEAM_ID": "AWAY_TEAM_ID", "APPLY_SEASON": "SEASON"})
        .rename(columns={c: f"AWAY_CLUTCH_{c}" for c in stat_cols})
    )
    away_cols = ["AWAY_TEAM_ID", "SEASON"] + [f"AWAY_CLUTCH_{c}" for c in stat_cols]
    game_df = game_df.merge(away_merge[away_cols], on=["AWAY_TEAM_ID", "SEASON"], how="left")

    # Differentials
    for c in stat_cols:
        h, a = f"HOME_CLUTCH_{c}", f"AWAY_CLUTCH_{c}"
        if h in game_df.columns and a in game_df.columns:
            game_df[f"DIFF_CLUTCH_{c}"] = game_df[h] - game_df[a]

    covered = game_df.get("HOME_CLUTCH_NET_RATING", pd.Series()).notna().sum()
    print(f"  Clutch stats merged: {covered}/{len(game_df)} games ({100*covered/len(game_df):.1f}%)")
    return game_df


def merge_odds(game_df: pd.DataFrame) -> pd.DataFrame:
    """Left-join Vegas lines onto game_df. Adds HOME_SPREAD, OVER_UNDER, HOME_OPEN_SPREAD."""
    from src.odds import load_odds
    odds_df = load_odds()
    if odds_df.empty:
        game_df = game_df.copy()
        for col in ("HOME_SPREAD", "OVER_UNDER", "HOME_OPEN_SPREAD"):
            game_df[col] = np.nan
        return game_df

    odds_df["GAME_DATE"] = pd.to_datetime(odds_df["GAME_DATE"])
    game_df = game_df.copy()
    game_df["GAME_DATE"] = pd.to_datetime(game_df["GAME_DATE"])

    key_cols = ["GAME_DATE", "HOME_TEAM_ABBREVIATION", "AWAY_TEAM_ABBREVIATION"]
    extra = [c for c in ("HOME_SPREAD", "OVER_UNDER", "HOME_OPEN_SPREAD") if c in odds_df.columns]
    merged = game_df.merge(odds_df[key_cols + extra], on=key_cols, how="left")
    matched = merged["HOME_SPREAD"].notna().sum()
    print(f"  Vegas odds matched: {matched}/{len(merged)} games ({100 * matched / len(merged):.1f}%)")
    return merged


def compute_spread_features(game_df: pd.DataFrame) -> pd.DataFrame:
    """Compute SPREAD_MOVEMENT and rolling ATS cover rate per team."""
    game_df = game_df.copy().sort_values(["GAME_DATE", "GAME_ID"])

    if "HOME_OPEN_SPREAD" in game_df.columns and "HOME_SPREAD" in game_df.columns:
        # Positive = line moved toward home (sharp money on home)
        game_df["SPREAD_MOVEMENT"] = game_df["HOME_OPEN_SPREAD"] - game_df["HOME_SPREAD"]

    if "HOME_PTS" not in game_df.columns or "HOME_SPREAD" not in game_df.columns:
        for col in ("HOME_COVER_PCT_ROLL_10", "AWAY_COVER_PCT_ROLL_10", "DIFF_COVER_PCT_10"):
            game_df[col] = np.nan
        return game_df

    margin = game_df["HOME_PTS"].astype(float) - game_df["AWAY_PTS"].astype(float)
    spread_valid = game_df["HOME_SPREAD"].notna()

    # Home covers when actual margin beats the spread (margin + HOME_SPREAD > 0)
    game_df["_HOME_COV"] = np.where(spread_valid,
                                    ((margin + game_df["HOME_SPREAD"]) > 0).astype(float), np.nan)
    game_df["_AWAY_COV"] = np.where(spread_valid,
                                    ((margin + game_df["HOME_SPREAD"]) <= 0).astype(float), np.nan)

    home_view = game_df[["GAME_ID", "GAME_DATE", "HOME_TEAM_ID", "_HOME_COV"]].rename(
        columns={"HOME_TEAM_ID": "TEAM_ID", "_HOME_COV": "COVERED"})
    away_view = game_df[["GAME_ID", "GAME_DATE", "AWAY_TEAM_ID", "_AWAY_COV"]].rename(
        columns={"AWAY_TEAM_ID": "TEAM_ID", "_AWAY_COV": "COVERED"})

    long_df = pd.concat([home_view, away_view], ignore_index=True).sort_values(["TEAM_ID", "GAME_DATE"])
    long_df["COVER_ROLL"] = (
        long_df.groupby("TEAM_ID")["COVERED"]
        .transform(lambda x: x.shift(1).rolling(10, min_periods=3).mean())
    )

    home_cov = (long_df
                .merge(game_df[["GAME_ID", "HOME_TEAM_ID"]],
                       left_on=["GAME_ID", "TEAM_ID"], right_on=["GAME_ID", "HOME_TEAM_ID"],
                       how="inner")[["GAME_ID", "COVER_ROLL"]]
                .rename(columns={"COVER_ROLL": "HOME_COVER_PCT_ROLL_10"}))
    away_cov = (long_df
                .merge(game_df[["GAME_ID", "AWAY_TEAM_ID"]],
                       left_on=["GAME_ID", "TEAM_ID"], right_on=["GAME_ID", "AWAY_TEAM_ID"],
                       how="inner")[["GAME_ID", "COVER_ROLL"]]
                .rename(columns={"COVER_ROLL": "AWAY_COVER_PCT_ROLL_10"}))

    game_df = game_df.merge(home_cov, on="GAME_ID", how="left")
    game_df = game_df.merge(away_cov, on="GAME_ID", how="left")
    game_df["DIFF_COVER_PCT_10"] = game_df["HOME_COVER_PCT_ROLL_10"] - game_df["AWAY_COVER_PCT_ROLL_10"]
    game_df.drop(columns=["_HOME_COV", "_AWAY_COV"], inplace=True, errors="ignore")
    return game_df


def time_based_split(game_df: pd.DataFrame, test_seasons: list = TEST_SEASONS):
    test_mask = game_df["SEASON"].isin(test_seasons)
    test_df = game_df[test_mask].copy()
    test_start = test_df["GAME_DATE"].min()
    # Exclude any seasons that start after the test period begins (avoids future leakage)
    train_df = game_df[~test_mask & (game_df["GAME_DATE"] < test_start)].copy()
    assert train_df["GAME_DATE"].max() < test_df["GAME_DATE"].min(), \
        "Temporal overlap between train and test!"
    return train_df, test_df


def run_preprocessing() -> tuple:
    print("Loading raw data...")
    df = load_and_sort_raw()
    print(f"  {len(df)} rows loaded")

    print("Deriving home/away...")
    df = derive_home_away(df)

    print("Computing Pythagorean win expectation and season-normalized ratings...")
    df = compute_pythagorean_and_normalized(df)

    print("Computing travel distance and timezone shift...")
    df = compute_travel_features(df)

    print("Computing rest days and back-to-back flags...")
    df = compute_rest_days(df)

    print("Computing rolling 7-day player minutes load (fatigue signal)...")
    df = compute_rolling_minutes_load(df)

    print("Computing schedule cluster fatigue (3-in-4)...")
    df = compute_schedule_clusters(df)

    print("Computing clutch win rate (close-game performance)...")
    df = compute_clutch_stats(df)

    print("Computing game number in season...")
    df = compute_game_num_in_season(df)

    print("Merging per-game misc stats (paint/FB/2nd-chance pts)...")
    df = merge_misc_stats(df)

    print("Merging per-game hustle stats (deflections, contested shots, box-outs)...")
    df = merge_hustle_stats(df)

    print("Merging prior-season estimated team metrics (E_NET_RATING, E_DEF_RATING...)...")
    df = merge_estimated_metrics(df)

    print("Computing rolling features and win streaks...")
    df = compute_rolling_features(df)

    print("Computing loss streaks...")
    df = compute_loss_streak(df)

    print("Computing road trip lengths...")
    df = compute_road_trip_length(df)

    print("Computing star player availability (injury proxy)...")
    df = compute_star_availability(df)

    print("Computing injury-adjusted healthy rolling stats...")
    df = compute_healthy_rolling(df)

    print("Computing RAPTOR roster quality...")
    df = compute_team_raptor(df)

    print("Computing momentum features...")
    df = compute_momentum(df)

    print("Computing ELO ratings...")
    df = compute_elo_ratings(df)

    print("Computing home/away split win rates...")
    df = compute_home_away_win_rates(df)

    print("Computing playoff-specific home/away win rates...")
    df = compute_playoff_win_rates(df)

    print("Computing strength of schedule...")
    df = compute_sos(df)

    print("Computing opponent-adjusted net rating...")
    df = compute_opp_adjusted_net_rating(df)

    print("Computing opponent-adjusted defensive rating...")
    df = compute_opp_adjusted_def_rating(df)

    print("Pivoting to game level...")
    game_df = pivot_to_game_level(df)
    print(f"  {len(game_df)} games after pivot")

    print("Computing differential features...")
    game_df = compute_differential_features(game_df)

    print("Adding target and context flags...")
    game_df = add_target(game_df)

    print("Computing head-to-head features...")
    game_df = compute_h2h_features(game_df)

    game_df = add_bubble_flag(game_df)
    game_df = add_playoff_flag(game_df)

    # Derive game-level SEASON_PHASE from home team's game number.
    # Runs after add_playoff_flag so IS_PLAYOFF can correctly override late-season.
    if "HOME_GAME_NUM" in game_df.columns:
        game_df["SEASON_PHASE"] = np.select(
            [game_df["HOME_GAME_NUM"] <= 20,
             game_df["HOME_GAME_NUM"] <= 60,
             game_df["HOME_GAME_NUM"] <= 82],
            [0.0, 1.0, 2.0],
            default=3.0,
        )
        if "IS_PLAYOFF" in game_df.columns:
            game_df["SEASON_PHASE"] = np.where(
                game_df["IS_PLAYOFF"] == 1, 3.0, game_df["SEASON_PHASE"]
            )

    print("Computing playoff series context...")
    game_df = compute_series_context(game_df)

    print("Computing within-series performance stats...")
    game_df = compute_within_series_stats(game_df)

    print("Adding elimination game flag...")
    game_df = add_elimination_flag(game_df)

    print("Adding Denver altitude home-game flag...")
    if "HOME_TEAM_ABBREVIATION" in game_df.columns:
        game_df["HOME_IS_ALTITUDE_GAME"] = (
            game_df["HOME_TEAM_ABBREVIATION"] == "DEN"
        ).astype(int)
    else:
        game_df["HOME_IS_ALTITUDE_GAME"] = 0

    print("Computing interaction features...")
    game_df = compute_interaction_features(game_df)

    print("Merging previous-season clutch stats...")
    game_df = merge_clutch_stats(game_df)

    print("Merging Vegas closing lines...")
    game_df = merge_odds(game_df)

    print("Computing spread movement and ATS cover rate...")
    game_df = compute_spread_features(game_df)

    print("Merging referee crew tendencies...")
    game_df = compute_referee_features(game_df)

    roll_cols = [c for c in game_df.columns
                 if ("ROLL_5" in c or "ROLL_10" in c) and "COVER_PCT" not in c]
    before = len(game_df)
    game_df = game_df.dropna(subset=roll_cols)
    print(f"  Dropped {before - len(game_df)} rows with NaN rolling features, {len(game_df)} remain")

    print("Splitting train/test...")
    train_df, test_df = time_based_split(game_df)
    print(f"  Train: {len(train_df)} games | Test: {len(test_df)} games")

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    game_df.to_csv(FEATURES_PATH, index=False)
    train_df.to_csv(TRAIN_PATH, index=False)
    test_df.to_csv(TEST_PATH, index=False)
    print(f"\nSaved: {FEATURES_PATH}, {TRAIN_PATH}, {TEST_PATH}")
    return train_df, test_df
