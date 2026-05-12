import time
import os
import threading
import pandas as pd
from nba_api.stats.endpoints import leaguegamelog, teamgamelogs, playergamelogs

SEASONS = [
    "2010-11", "2011-12", "2012-13", "2013-14",
    "2014-15", "2015-16", "2016-17", "2017-18", "2018-19",
    "2019-20", "2020-21", "2021-22", "2022-23", "2023-24",
    "2024-25", "2025-26",
]

SLEEP_BETWEEN_REQUESTS = 2.0
REQUEST_TIMEOUT = 60
MAX_RETRIES = 5

RAW_DIR = os.path.join("data", "raw")
GAME_LOG_DIR = os.path.join(RAW_DIR, "game_logs")
ADV_DIR = os.path.join(RAW_DIR, "advanced")
PLAYER_DIR = os.path.join(RAW_DIR, "player_advanced")
RAW_FULL_PATH = os.path.join(RAW_DIR, "full_raw.csv")

ADV_COLS = [
    "GAME_ID", "TEAM_ID",
    "OFF_RATING", "DEF_RATING", "NET_RATING", "PACE",
    "EFG_PCT", "TS_PCT", "AST_RATIO", "TM_TOV_PCT",
    "OREB_PCT", "DREB_PCT", "PIE",
]

MISC_DIR = os.path.join(RAW_DIR, "misc")
MISC_COLS = [
    "GAME_ID", "TEAM_ID",
    "PTS_OFF_TOV", "PTS_2ND_CHANCE", "PTS_FB", "PTS_PAINT",
    "OPP_PTS_OFF_TOV", "OPP_PTS_2ND_CHANCE", "OPP_PTS_FB", "OPP_PTS_PAINT",
]

_SUFFIX = {"Regular Season": "", "Playoffs": "_playoffs"}


def fetch_season_game_log(season: str, season_type: str = "Regular Season") -> pd.DataFrame:
    suffix = _SUFFIX[season_type]
    save_path = os.path.join(GAME_LOG_DIR, f"game_log_{season}{suffix}.csv")
    if os.path.exists(save_path):
        return pd.read_csv(save_path, dtype={"GAME_ID": str})

    gl = leaguegamelog.LeagueGameLog(
        season=season,
        player_or_team_abbreviation="T",
        season_type_all_star=season_type,
        timeout=REQUEST_TIMEOUT,
    )
    df = gl.get_data_frames()[0]
    if df.empty:
        return df
    df["GAME_ID"] = df["GAME_ID"].astype(str).str.zfill(10)
    os.makedirs(GAME_LOG_DIR, exist_ok=True)
    df.to_csv(save_path, index=False)
    print(f"  Saved game log: {season} {season_type} ({len(df)} rows)")
    return df


def fetch_season_advanced_stats(season: str, season_type: str = "Regular Season") -> pd.DataFrame:
    suffix = _SUFFIX[season_type]
    save_path = os.path.join(ADV_DIR, f"advanced_{season}{suffix}.csv")
    if os.path.exists(save_path):
        return pd.read_csv(save_path, dtype={"GAME_ID": str, "TEAM_ID": str})

    tgl = teamgamelogs.TeamGameLogs(
        season_nullable=season,
        season_type_nullable=season_type,
        measure_type_player_game_logs_nullable="Advanced",
        timeout=REQUEST_TIMEOUT,
    )
    df = tgl.get_data_frames()[0]
    if df.empty:
        return df
    df["GAME_ID"] = df["GAME_ID"].astype(str).str.zfill(10)
    df["TEAM_ID"] = df["TEAM_ID"].astype(str)
    df = df[[c for c in ADV_COLS if c in df.columns]]

    os.makedirs(ADV_DIR, exist_ok=True)
    df.to_csv(save_path, index=False)
    print(f"  Saved advanced stats: {season} {season_type} ({len(df)} rows)")
    return df


def fetch_season_misc_stats(season: str, season_type: str = "Regular Season") -> pd.DataFrame:
    """Per-game misc stats: paint scoring, fast breaks, second-chance pts, pts off turnovers."""
    suffix = _SUFFIX[season_type]
    save_path = os.path.join(MISC_DIR, f"misc_{season}{suffix}.csv")
    if os.path.exists(save_path):
        return pd.read_csv(save_path, dtype={"GAME_ID": str, "TEAM_ID": str})

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            tgl = teamgamelogs.TeamGameLogs(
                season_nullable=season,
                season_type_nullable=season_type,
                measure_type_player_game_logs_nullable="Misc",
                timeout=REQUEST_TIMEOUT,
            )
            df = tgl.get_data_frames()[0]
            break
        except Exception as e:
            if attempt == MAX_RETRIES:
                raise
            wait = 10 * attempt
            print(f"  Retry {attempt}/{MAX_RETRIES} for {season} {season_type}: {e}. Waiting {wait}s...")
            time.sleep(wait)

    if df.empty:
        return df
    df["GAME_ID"] = df["GAME_ID"].astype(str).str.zfill(10)
    df["TEAM_ID"] = df["TEAM_ID"].astype(str)
    df = df[[c for c in MISC_COLS if c in df.columns]]
    os.makedirs(MISC_DIR, exist_ok=True)
    df.to_csv(save_path, index=False)
    print(f"  Saved misc stats: {season} {season_type} ({len(df)} rows)")
    return df


def build_misc_dataset() -> pd.DataFrame:
    """Fetch and cache per-game misc stats for all seasons and season types."""
    frames = []
    for season_type in ["Regular Season", "Playoffs"]:
        print(f"  -- {season_type} --")
        frames.extend(_fetch_all_seasons(fetch_season_misc_stats, "misc", season_type))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fetch_season_player_stats(season: str, season_type: str = "Regular Season") -> pd.DataFrame:
    """Per-game advanced stats for all players. Used to compute lineup quality."""
    suffix = _SUFFIX[season_type]
    save_path = os.path.join(PLAYER_DIR, f"player_adv_{season}{suffix}.csv")
    if os.path.exists(save_path):
        cached = pd.read_csv(save_path, dtype={"GAME_ID": str, "TEAM_ID": str})
        if "MIN" in cached.columns:
            return cached
        # Cached file is missing MIN — re-fetch to pick up the new column

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            pgl = playergamelogs.PlayerGameLogs(
                season_nullable=season,
                season_type_nullable=season_type,
                measure_type_player_game_logs_nullable="Advanced",
                timeout=REQUEST_TIMEOUT,
            )
            df = pgl.get_data_frames()[0]
            break
        except Exception as e:
            if attempt == MAX_RETRIES:
                raise
            wait = 10 * attempt
            print(f"  Retry {attempt}/{MAX_RETRIES} for {season} {season_type}: {e}. Waiting {wait}s...")
            time.sleep(wait)

    if df.empty:
        return df
    df["GAME_ID"] = df["GAME_ID"].astype(str).str.zfill(10)
    df["TEAM_ID"] = df["TEAM_ID"].astype(str)

    keep = [c for c in ["GAME_ID", "TEAM_ID", "PLAYER_ID", "MIN", "PIE"] if c in df.columns]
    df = df[keep]

    os.makedirs(PLAYER_DIR, exist_ok=True)
    df.to_csv(save_path, index=False)
    print(f"  Saved player advanced stats: {season} {season_type} ({len(df)} rows)")
    return df


def _fetch_all_seasons(fetch_fn, label: str, season_type: str) -> list:
    frames = []
    for i, season in enumerate(SEASONS):
        print(f"  [{i+1}/{len(SEASONS)}] {season}")
        try:
            df = fetch_fn(season, season_type)
            if not df.empty:
                frames.append(df)
        except Exception as e:
            print(f"  Warning: could not fetch {season} {season_type} {label}: {e}")
        time.sleep(SLEEP_BETWEEN_REQUESTS)
    return frames


def build_raw_dataset() -> pd.DataFrame:
    season_types = ["Regular Season", "Playoffs"]

    print("=== Step 1: Fetching game logs ===")
    log_frames = []
    for season_type in season_types:
        print(f"  -- {season_type} --")
        for i, season in enumerate(SEASONS):
            print(f"  [{i+1}/{len(SEASONS)}] {season}")
            try:
                df = fetch_season_game_log(season, season_type)
                if not df.empty:
                    df["SEASON"] = season
                    log_frames.append(df)
            except Exception as e:
                print(f"  Warning: {season} {season_type} game log failed: {e}")
            time.sleep(SLEEP_BETWEEN_REQUESTS)

    game_log_df = pd.concat(log_frames, ignore_index=True)
    game_log_df["GAME_ID"] = game_log_df["GAME_ID"].astype(str).str.zfill(10)
    game_log_df["TEAM_ID"] = game_log_df["TEAM_ID"].astype(str)
    game_log_df["IS_PLAYOFF"] = game_log_df["GAME_ID"].str.startswith("004").astype(int)
    print(f"  Total: {len(game_log_df)} team-game rows "
          f"({game_log_df['IS_PLAYOFF'].sum()} playoff, "
          f"{(~game_log_df['IS_PLAYOFF'].astype(bool)).sum()} regular season)")

    print(f"\n=== Step 2: Fetching team advanced stats ===")
    adv_frames = []
    for season_type in season_types:
        print(f"  -- {season_type} --")
        frames = _fetch_all_seasons(fetch_season_advanced_stats, "advanced", season_type)
        adv_frames.extend(frames)

    adv_df = pd.concat(adv_frames, ignore_index=True)
    adv_df["TEAM_ID"] = adv_df["TEAM_ID"].astype(str)

    print("  Cooling down 30s before player stats requests...")
    time.sleep(30)

    print(f"\n=== Step 3: Fetching player advanced stats ===")
    player_frames = []
    for season_type in season_types:
        print(f"  -- {season_type} --")
        frames = _fetch_all_seasons(fetch_season_player_stats, "player", season_type)
        player_frames.extend(frames)

    player_df = pd.concat(player_frames, ignore_index=True)

    lineup_pie = (
        player_df.groupby(["GAME_ID", "TEAM_ID"])["PIE"]
        .sum()
        .reset_index()
        .rename(columns={"PIE": "LINEUP_PIE"})
    )
    lineup_pie["TEAM_ID"] = lineup_pie["TEAM_ID"].astype(str)

    print("\n=== Step 4: Merging ===")
    merged = game_log_df.merge(adv_df, on=["GAME_ID", "TEAM_ID"], how="left")
    merged = merged.merge(lineup_pie, on=["GAME_ID", "TEAM_ID"], how="left")

    os.makedirs(RAW_DIR, exist_ok=True)
    merged.to_csv(RAW_FULL_PATH, index=False)
    print(f"Saved to {RAW_FULL_PATH} ({len(merged)} rows)")
    return merged


CLUTCH_DIR = os.path.join(RAW_DIR, "clutch")

_CLUTCH_KEEP = [
    "TEAM_ID", "SEASON",
    "W_PCT", "NET_RATING", "OFF_RATING", "DEF_RATING", "EFG_PCT", "PIE",
]


def fetch_clutch_stats(season: str, season_type: str = "Regular Season") -> pd.DataFrame:
    """Per-season clutch stats (Advanced) for all teams — last 5 min, score within 5 pts."""
    from nba_api.stats.endpoints import leaguedashteamclutch
    suffix = _SUFFIX[season_type]
    save_path = os.path.join(CLUTCH_DIR, f"clutch_{season}{suffix}.csv")
    if os.path.exists(save_path):
        cached = pd.read_csv(save_path, dtype={"TEAM_ID": str})
        if "NET_RATING" in cached.columns:
            return cached
        # Cached file is stale (Base stats) — re-fetch with Advanced

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            ldc = leaguedashteamclutch.LeagueDashTeamClutch(
                season=season,
                season_type_all_star=season_type,
                measure_type_detailed_defense="Advanced",
                per_mode_detailed="PerGame",
                clutch_time="Last 5 Minutes",
                point_diff="5",
                timeout=REQUEST_TIMEOUT,
            )
            df = ldc.get_data_frames()[0]
            break
        except Exception as e:
            if attempt == MAX_RETRIES:
                raise
            wait = 10 * attempt
            print(f"  Retry {attempt}/{MAX_RETRIES}: {e}. Waiting {wait}s...")
            time.sleep(wait)

    if df.empty:
        return df
    df["TEAM_ID"] = df["TEAM_ID"].astype(str)
    df["SEASON"] = season
    keep = [c for c in _CLUTCH_KEEP if c in df.columns]
    df = df[keep]
    os.makedirs(CLUTCH_DIR, exist_ok=True)
    df.to_csv(save_path, index=False)
    print(f"  Saved clutch stats: {season} {season_type} ({len(df)} rows)")
    return df


def build_clutch_dataset() -> pd.DataFrame:
    """Fetch and cache clutch stats for all seasons and season types."""
    frames = []
    for season_type in ["Regular Season", "Playoffs"]:
        print(f"  -- {season_type} --")
        for i, season in enumerate(SEASONS):
            print(f"  [{i+1}/{len(SEASONS)}] {season}")
            try:
                df = fetch_clutch_stats(season, season_type)
                if not df.empty:
                    frames.append(df)
            except Exception as e:
                print(f"  Warning: {season} {season_type} clutch failed: {e}")
            time.sleep(SLEEP_BETWEEN_REQUESTS)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


REF_DIR = os.path.join(RAW_DIR, "referee")
REF_CACHE_PATH = os.path.join(REF_DIR, "officials.csv")
_ref_lock = threading.Lock()


_SAVE_EVERY = 50  # flush to disk after this many games per worker


def fetch_referee_data(game_ids: list = None, workers: int = 3,
                       sleep_per_worker: float = 1.5) -> pd.DataFrame:
    """Fetch officials for each game from BoxScoreSummaryV2, with disk cache.

    Saves incrementally every _SAVE_EVERY games so the fetch can be safely
    interrupted and resumed — already-cached game IDs are always skipped.

    Returns DataFrame with columns: GAME_ID, OFFICIAL_ID, FIRST_NAME, LAST_NAME.
    """
    from nba_api.stats.endpoints import boxscoresummaryv2
    from concurrent.futures import ThreadPoolExecutor

    os.makedirs(REF_DIR, exist_ok=True)

    if game_ids is None:
        if not os.path.exists(RAW_FULL_PATH):
            print("  No full_raw.csv found — run 'fetch' first.")
            return pd.DataFrame()
        game_ids = (
            pd.read_csv(RAW_FULL_PATH, dtype={"GAME_ID": str}, usecols=["GAME_ID"])
            ["GAME_ID"].unique().tolist()
        )

    # Load already-cached IDs
    if os.path.exists(REF_CACHE_PATH):
        done = set(pd.read_csv(REF_CACHE_PATH, dtype={"GAME_ID": str})["GAME_ID"].unique())
    else:
        done = set()

    remaining = [g for g in game_ids if g not in done]
    total = len(game_ids)
    est_min = len(remaining) * sleep_per_worker / workers / 60
    print(f"  Referee fetch: {len(done)} cached, {len(remaining)} to fetch "
          f"(~{est_min:.0f} min with {workers} workers)")

    if not remaining:
        return pd.read_csv(REF_CACHE_PATH, dtype={"GAME_ID": str}) if os.path.exists(REF_CACHE_PATH) else pd.DataFrame()

    completed_count = [len(done)]  # mutable counter shared across threads

    def _flush(rows: list):
        """Append rows to cache CSV under lock."""
        if not rows:
            return
        new_df = pd.concat(rows, ignore_index=True)
        with _ref_lock:
            if os.path.exists(REF_CACHE_PATH):
                new_df.to_csv(REF_CACHE_PATH, mode="a", header=False, index=False)
            else:
                new_df.to_csv(REF_CACHE_PATH, index=False)

    def _fetch_one(gid: str):
        for attempt in range(1, 4):
            try:
                b = boxscoresummaryv2.BoxScoreSummaryV2(game_id=gid, timeout=30)
                officials = b.get_data_frames()[2]
                if not officials.empty:
                    officials = officials.copy()
                    officials["GAME_ID"] = gid
                    return officials[["GAME_ID", "OFFICIAL_ID", "FIRST_NAME", "LAST_NAME"]]
                return pd.DataFrame()
            except Exception:
                if attempt == 3:
                    return pd.DataFrame()
                time.sleep(5 * attempt)
        return pd.DataFrame()

    def _worker_batch(gids):
        buffer = []
        for gid in gids:
            df = _fetch_one(gid)
            if not df.empty:
                buffer.append(df)
            with _ref_lock:
                completed_count[0] += 1
                n = completed_count[0]
            if n % 100 == 0:
                print(f"  Progress: {n}/{total} ({100*n/total:.1f}%)", flush=True)
            # Flush every _SAVE_EVERY games so progress survives interruption
            if len(buffer) >= _SAVE_EVERY:
                _flush(buffer)
                buffer = []
            time.sleep(sleep_per_worker)
        _flush(buffer)  # flush remainder

    batch_size = max(1, len(remaining) // workers)
    batches = [remaining[i:i + batch_size] for i in range(0, len(remaining), batch_size)]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_worker_batch, b) for b in batches]
        for f in futures:
            f.result()  # re-raise any worker exception

    cached = pd.read_csv(REF_CACHE_PATH, dtype={"GAME_ID": str}) if os.path.exists(REF_CACHE_PATH) else pd.DataFrame()
    print(f"\n  Done. {len(cached)} referee records in cache.")
    return cached


def load_referee_data() -> pd.DataFrame:
    """Load cached officials CSV."""
    if not os.path.exists(REF_CACHE_PATH):
        return pd.DataFrame(columns=["GAME_ID", "OFFICIAL_ID", "FIRST_NAME", "LAST_NAME"])
    return pd.read_csv(REF_CACHE_PATH, dtype={"GAME_ID": str})


# ---------------------------------------------------------------------------
# Hustle Stats (per-game: deflections, contested shots, box-outs, screen assists)
# ---------------------------------------------------------------------------
HUSTLE_DIR = os.path.join(RAW_DIR, "hustle")
HUSTLE_COLS = [
    "TEAM_ID",
    "CONTESTED_SHOTS", "CONTESTED_SHOTS_2PT", "CONTESTED_SHOTS_3PT",
    "DEFLECTIONS", "CHARGES_DRAWN", "SCREEN_ASSISTS", "BOX_OUTS",
]


_HUSTLE_FIRST_SEASON = 2015  # NBA hustle tracking began in 2015-16


def fetch_season_hustle_stats(season: str) -> pd.DataFrame:
    """Season-level per-game average hustle stats for all teams via LeagueHustleStatsTeam.

    The NBA's hustle tracking began in 2015-16; seasons before that are skipped
    immediately without an API call. Like clutch and estimated metrics, these are
    joined as prior-season averages to avoid lookahead bias.
    """
    from nba_api.stats.endpoints import leaguehustlestatsteam
    # Skip pre-tracking seasons immediately (no API call needed)
    try:
        start_year = int(season.split("-")[0])
    except Exception:
        start_year = 0
    if start_year < _HUSTLE_FIRST_SEASON:
        return pd.DataFrame()

    save_path = os.path.join(HUSTLE_DIR, f"hustle_{season}.csv")
    if os.path.exists(save_path):
        return pd.read_csv(save_path, dtype={"TEAM_ID": str})

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            lhs = leaguehustlestatsteam.LeagueHustleStatsTeam(
                season=season,
                season_type_all_star="Regular Season",
                per_mode_time="PerGame",
                timeout=REQUEST_TIMEOUT,
            )
            df = lhs.get_data_frames()[0]
            break
        except TypeError:
            # Unexpected kwarg — code bug, don't retry
            return pd.DataFrame()
        except Exception as e:
            if attempt == MAX_RETRIES:
                raise
            wait = 10 * attempt
            print(f"  Retry {attempt}/{MAX_RETRIES}: {e}. Waiting {wait}s...")
            time.sleep(wait)

    if df.empty:
        return pd.DataFrame()
    df["TEAM_ID"] = df["TEAM_ID"].astype(str)
    df["SEASON"] = season
    keep = ["SEASON"] + [c for c in HUSTLE_COLS if c in df.columns]
    df = df[keep]
    os.makedirs(HUSTLE_DIR, exist_ok=True)
    df.to_csv(save_path, index=False)
    print(f"  Saved hustle stats: {season} ({len(df)} rows)")
    return df


def build_hustle_dataset() -> pd.DataFrame:
    """Fetch and cache season-level hustle stats for all seasons (Regular Season only)."""
    frames = []
    for i, season in enumerate(SEASONS):
        print(f"  [{i+1}/{len(SEASONS)}] {season}")
        try:
            df = fetch_season_hustle_stats(season)
            if not df.empty:
                frames.append(df)
        except Exception as e:
            print(f"  Warning: {season} hustle stats failed: {e}")
        time.sleep(SLEEP_BETWEEN_REQUESTS)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ---------------------------------------------------------------------------
# Estimated Team Metrics (season-level: regression-adjusted E_NET_RATING etc.)
# ---------------------------------------------------------------------------
EST_METRICS_DIR = os.path.join(RAW_DIR, "estimated_metrics")
EST_METRICS_COLS = [
    "TEAM_ID",
    "E_OFF_RATING", "E_DEF_RATING", "E_NET_RATING",
    "E_PACE", "E_AST_RATIO", "E_OREB_PCT", "E_DREB_PCT",
]


def fetch_season_estimated_metrics(season: str) -> pd.DataFrame:
    """Season-level NBA estimated team metrics (regression-to-mean adjusted ratings).

    These are cumulative end-of-season estimates — more stable than per-game
    rolling averages and less prone to small-sample noise early in a season.
    During preprocessing they are joined to the *next* season's games to avoid
    lookahead bias (same approach as clutch stats).
    """
    from nba_api.stats.endpoints import teamestimatedmetrics
    save_path = os.path.join(EST_METRICS_DIR, f"estimated_metrics_{season}.csv")
    if os.path.exists(save_path):
        return pd.read_csv(save_path, dtype={"TEAM_ID": str})

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            tem = teamestimatedmetrics.TeamEstimatedMetrics(
                season=season,
                season_type="Regular Season",
                timeout=REQUEST_TIMEOUT,
            )
            df = tem.get_data_frames()[0]
            break
        except Exception as e:
            if attempt == MAX_RETRIES:
                raise
            wait = 10 * attempt
            print(f"  Retry {attempt}/{MAX_RETRIES}: {e}. Waiting {wait}s...")
            time.sleep(wait)

    if df.empty:
        return df
    df["TEAM_ID"] = df["TEAM_ID"].astype(str)
    df["SEASON"] = season
    keep = ["SEASON"] + [c for c in EST_METRICS_COLS if c in df.columns]
    df = df[keep]
    os.makedirs(EST_METRICS_DIR, exist_ok=True)
    df.to_csv(save_path, index=False)
    print(f"  Saved estimated metrics: {season} ({len(df)} rows)")
    return df


def build_estimated_metrics_dataset() -> pd.DataFrame:
    """Fetch and cache season-level estimated metrics for all seasons."""
    frames = []
    for i, season in enumerate(SEASONS):
        print(f"  [{i+1}/{len(SEASONS)}] {season}")
        try:
            df = fetch_season_estimated_metrics(season)
            if not df.empty:
                frames.append(df)
        except Exception as e:
            print(f"  Warning: {season} estimated metrics failed: {e}")
        time.sleep(SLEEP_BETWEEN_REQUESTS)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
