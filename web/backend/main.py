import sys
import os
import json
import time
import warnings
from pathlib import Path
from datetime import date, datetime, timedelta, timezone
from typing import Any, Optional

import numpy as np
import numbers
import pandas as pd
import joblib
from fastapi import FastAPI, HTTPException, Depends, Query, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import OAuth2PasswordBearer
from pydantic import BaseModel
from jose import JWTError, jwt
from dotenv import load_dotenv

# ── Project root ───────────────────────────────────────────────────────────────
# web/backend/main.py → web/backend/ → web/ → NBAPredictor/
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Import model classes so joblib can deserialize trained model files
try:
    from src.model import (
        FEATURE_COLS,
        PLAYOFF_FEATURE_COLS,
        PLAYOFF_MODEL_PATH,
        align_features_for_model,
        CalibratedEnsemble,
        EnsembleClassifier,
        StackingEnsemble,
    )
    _SRC_OK = True
    _SRC_ERR = ""
except Exception as _e:
    _SRC_OK = False
    _SRC_ERR = str(_e)
    FEATURE_COLS = []  # type: ignore[assignment]
    PLAYOFF_FEATURE_COLS = []  # type: ignore[assignment]
    PLAYOFF_MODEL_PATH = ""  # type: ignore[assignment]

    def align_features_for_model(model, X):  # type: ignore[misc]
        return X

# ── Configuration ──────────────────────────────────────────────────────────────
load_dotenv(Path(__file__).parent / ".env")

AUTH_USERNAME = os.getenv("AUTH_USERNAME", "admin")
AUTH_PASSWORD = os.getenv("AUTH_PASSWORD", "nba2026")
SECRET_KEY = os.getenv("SECRET_KEY", "nba-predictor-secret-key-change-in-production")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60 * 24  # 24 hours

# The Odds API (optional — for live Vegas spreads)
ODDS_API_KEY = os.getenv("ODDS_API_KEY")

MODELS_DIR = PROJECT_ROOT / "models"
FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "features.csv"


def _env_float(name: str, default: float, *, lo: float, hi: float) -> float:
    raw = os.getenv(name)
    if raw is None or str(raw).strip() == "":
        return default
    try:
        return max(lo, min(float(raw), hi))
    except (TypeError, ValueError):
        return default


# ESPN/injury payload for /today and /schedule — default 45s (env LIVE_SCHEDULE_CACHE_SECONDS).
_TODAY_CACHE_TTL = _env_float("LIVE_SCHEDULE_CACHE_SECONDS", 45.0, lo=10.0, hi=600.0)
_SCHEDULE_CACHE_TTL = _TODAY_CACHE_TTL

# Latest GAME_DATE in features.csv (invalidated when file mtime changes).
_features_meta_cache: dict[str, Any] = {"mtime": None, "max_game_date": None, "rows": None}

# ── NBA Teams ──────────────────────────────────────────────────────────────────
NBA_TEAMS: dict[str, str] = {
    "ATL": "Atlanta Hawks",
    "BOS": "Boston Celtics",
    "BKN": "Brooklyn Nets",
    "CHA": "Charlotte Hornets",
    "CHI": "Chicago Bulls",
    "CLE": "Cleveland Cavaliers",
    "DAL": "Dallas Mavericks",
    "DEN": "Denver Nuggets",
    "DET": "Detroit Pistons",
    "GSW": "Golden State Warriors",
    "HOU": "Houston Rockets",
    "IND": "Indiana Pacers",
    "LAC": "LA Clippers",
    "LAL": "Los Angeles Lakers",
    "MEM": "Memphis Grizzlies",
    "MIA": "Miami Heat",
    "MIL": "Milwaukee Bucks",
    "MIN": "Minnesota Timberwolves",
    "NOP": "New Orleans Pelicans",
    "NYK": "New York Knicks",
    "OKC": "Oklahoma City Thunder",
    "ORL": "Orlando Magic",
    "PHI": "Philadelphia 76ers",
    "PHX": "Phoenix Suns",
    "POR": "Portland Trail Blazers",
    "SAC": "Sacramento Kings",
    "SAS": "San Antonio Spurs",
    "TOR": "Toronto Raptors",
    "UTA": "Utah Jazz",
    "WAS": "Washington Wizards",
}

# ── App ────────────────────────────────────────────────────────────────────────
app = FastAPI(title="NBA Predictor API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="auth/login")

# ── Cached state ───────────────────────────────────────────────────────────────
_model = None
_playoff_model = None

# Simple in-memory cache for /today — see LIVE_SCHEDULE_CACHE_SECONDS.
_today_cache: dict = {"data": None, "ts": 0.0}

# Per-date cache for /schedule (same TTL as /today).
_schedule_cache: dict[str, dict[str, Any]] = {}

# Player search uses static package data; game logs hit stats.nba.com.
_player_gamelog_cache: dict[str, dict[str, Any]] = {}
_PLAYER_GAMELOG_TTL = 600.0
_players_static: list[dict] | None = None


def _get_model():
    global _model
    if _model is not None:
        return _model
    if not _SRC_OK:
        raise HTTPException(
            status_code=503,
            detail=f"src.model import failed: {_SRC_ERR}",
        )
    for model_path in [
        MODELS_DIR / "calibrated_ensemble.pkl",
        MODELS_DIR / "ensemble.pkl",
        MODELS_DIR / "best_model.pkl",
    ]:
        if model_path.exists():
            _model = joblib.load(model_path)
            print(f"[NBA Predictor] Loaded model: {model_path.name}")
            return _model
    raise HTTPException(
        status_code=503,
        detail=(
            "No trained model found in models/. "
            "Run: python main.py --mode train"
        ),
    )


def _get_playoff_model():
    """Load dedicated playoff model if available; returns None as graceful fallback."""
    global _playoff_model
    if _playoff_model is not None:
        return _playoff_model
    if not _SRC_OK:
        return None
    po_path = PROJECT_ROOT / PLAYOFF_MODEL_PATH if PLAYOFF_MODEL_PATH else None
    # PLAYOFF_MODEL_PATH is a relative path string; resolve against project root
    if po_path is None:
        return None
    # Handle both absolute and relative PLAYOFF_MODEL_PATH
    if not Path(PLAYOFF_MODEL_PATH).is_absolute():
        po_path = PROJECT_ROOT / PLAYOFF_MODEL_PATH
    else:
        po_path = Path(PLAYOFF_MODEL_PATH)
    if po_path.exists():
        try:
            _playoff_model = joblib.load(po_path)
            print(f"[NBA Predictor] Loaded playoff model: {po_path.name}")
        except Exception as e:
            print(f"[NBA Predictor] Playoff model load failed: {e}")
            return None
    return _playoff_model


def _get_features_df() -> pd.DataFrame:
    if not FEATURES_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail=(
                f"features.csv not found. "
                "Run the data pipeline first: python main.py --mode preprocess"
            ),
        )
    df = pd.read_csv(FEATURES_PATH, dtype={"GAME_ID": str})
    return df.sort_values("GAME_DATE").reset_index(drop=True)


def _get_features_csv_meta() -> dict[str, Any]:
    """Summary of features.csv for ops (mtime + max GAME_DATE); re-reads when file changes."""
    global _features_meta_cache
    if not FEATURES_PATH.exists():
        return {
            "features_csv_exists": False,
            "features_csv_path": str(FEATURES_PATH),
        }
    try:
        mtime = FEATURES_PATH.stat().st_mtime
    except OSError:
        return {
            "features_csv_exists": False,
            "features_csv_path": str(FEATURES_PATH),
        }
    if _features_meta_cache.get("mtime") == mtime:
        return {
            "features_csv_exists": True,
            "features_csv_path": str(FEATURES_PATH),
            "features_csv_mtime_iso": datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat(),
            "features_csv_max_game_date": _features_meta_cache.get("max_game_date"),
            "features_csv_row_count": _features_meta_cache.get("rows"),
        }
    try:
        s = pd.read_csv(FEATURES_PATH, usecols=["GAME_DATE"])
        mx = str(s["GAME_DATE"].max()) if len(s) else None
        rows = int(len(s))
    except Exception as exc:
        print(f"[features_meta] read failed: {exc}")
        mx, rows = None, None
    _features_meta_cache["mtime"] = mtime
    _features_meta_cache["max_game_date"] = mx
    _features_meta_cache["rows"] = rows
    return {
        "features_csv_exists": True,
        "features_csv_path": str(FEATURES_PATH),
        "features_csv_mtime_iso": datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat(),
        "features_csv_max_game_date": mx,
        "features_csv_row_count": rows,
    }

def _diff_stat_key(diff_col: str) -> str:
    key = diff_col[5:]  # strip "DIFF_"
    parts = key.rsplit("_", 1)
    if len(parts) == 2 and parts[1].isdigit():
        return f"{parts[0]}_ROLL_{parts[1]}"
    return key


def _get_team_latest_stats(features_df: pd.DataFrame, team_abbr: str) -> pd.Series:
    home_rows = features_df[features_df["HOME_TEAM_ABBREVIATION"] == team_abbr]
    away_rows = features_df[features_df["AWAY_TEAM_ABBREVIATION"] == team_abbr]

    if home_rows.empty and away_rows.empty:
        available = sorted(set(
            features_df["HOME_TEAM_ABBREVIATION"].tolist() +
            features_df["AWAY_TEAM_ABBREVIATION"].tolist()
        ))
        raise ValueError(f"Team '{team_abbr}' not found. Available: {available}")

    best_perspective: Optional[str] = None
    best_row = None
    for perspective, rows in [("HOME", home_rows), ("AWAY", away_rows)]:
        if not rows.empty:
            row = rows.iloc[-1]
            if best_row is None or row["GAME_DATE"] > best_row["GAME_DATE"]:
                best_perspective, best_row = perspective, row

    prefix = (best_perspective or "HOME") + "_"
    stats = {
        col[len(prefix):]: best_row[col]
        for col in best_row.index
        if col.startswith(prefix)
    }
    stats["_last_game"] = best_row["GAME_DATE"]
    return pd.Series(stats)


def _get_series_context(features_df: pd.DataFrame, home_abbr: str, away_abbr: str) -> dict:
    defaults = {
        "SERIES_GAME_NUM": 0, "HOME_SERIES_WINS": 0,
        "AWAY_SERIES_WINS": 0, "SERIES_LEAD": 0,
    }
    needed = {
        "SERIES_GAME_NUM", "HOME_SERIES_WINS", "AWAY_SERIES_WINS", "SERIES_LEAD",
        "HOME_TEAM_ABBREVIATION", "AWAY_TEAM_ABBREVIATION", "IS_PLAYOFF",
    }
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
    game_num = int(last["SERIES_GAME_NUM"]) + 1
    if last["HOME_TEAM_ABBREVIATION"] == home_abbr:
        home_w = int(last["HOME_SERIES_WINS"]) + (1 if last.get("HOME_WIN", 0) == 1 else 0)
        away_w = int(last["AWAY_SERIES_WINS"]) + (1 if last.get("HOME_WIN", 0) == 0 else 0)
    else:
        home_w = int(last["AWAY_SERIES_WINS"]) + (1 if last.get("HOME_WIN", 0) == 0 else 0)
        away_w = int(last["HOME_SERIES_WINS"]) + (1 if last.get("HOME_WIN", 0) == 1 else 0)

    return {
        "SERIES_GAME_NUM": game_num,
        "HOME_SERIES_WINS": home_w,
        "AWAY_SERIES_WINS": away_w,
        "SERIES_LEAD": home_w - away_w,
    }


def _build_feature_vector(
    home_stats: pd.Series,
    away_stats: pd.Series,
    feature_cols: list,
    series_ctx: Optional[dict] = None,
    spread: Optional[float] = None,
    is_playoff: bool = False,
) -> pd.DataFrame:
    if series_ctx is None:
        series_ctx = {}
    series_col_names = {"SERIES_GAME_NUM", "HOME_SERIES_WINS", "AWAY_SERIES_WINS", "SERIES_LEAD"}
    row: dict = {}
    for col in feature_cols:
        if col == "IS_BUBBLE_GAME":
            row[col] = 0
        elif col == "IS_PLAYOFF":
            row[col] = int(is_playoff)
        elif col == "HOME_SPREAD":
            row[col] = spread if spread is not None else np.nan
        elif col in series_col_names:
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


def _load_threshold() -> float:
    path = MODELS_DIR / "threshold.json"
    if path.exists():
        with open(path) as f:
            return float(json.load(f).get("threshold", 0.5))
    return 0.5


def _format_game_time(iso_timestamp: str) -> str:
    """Convert ISO timestamp to readable format like '8:00 PM ET'."""
    try:
        from zoneinfo import ZoneInfo
        dt = datetime.fromisoformat(iso_timestamp.replace("Z", "+00:00"))
        et = dt.astimezone(ZoneInfo("America/New_York"))
        hour = et.hour
        minute = et.minute
        am_pm = "AM" if hour < 12 else "PM"
        if hour == 0:
            hour = 12
        elif hour > 12:
            hour -= 12
        return f"{hour}:{minute:02d} {am_pm} ET"
    except Exception:
        try:
            dt = datetime.fromisoformat(iso_timestamp.replace("Z", "+00:00"))
            et = dt - timedelta(hours=4)
            hour = et.hour
            minute = et.minute
            am_pm = "AM" if hour < 12 else "PM"
            if hour == 0:
                hour = 12
            elif hour > 12:
                hour -= 12
            return f"{hour}:{minute:02d} {am_pm} ET"
        except Exception:
            return iso_timestamp


def _current_nba_season_str() -> str:
    """NBA season string e.g. 2025-26 for use with stats.nba.com."""
    from src.live import et_today_calendar_date  # type: ignore[import]

    d = et_today_calendar_date()
    if d.month >= 7:
        y1, y2 = d.year, d.year + 1
    else:
        y1, y2 = d.year - 1, d.year
    return f"{y1}-{str(y2)[2:]}"


def _team_snapshot_suffixes() -> set[str]:
    keys: set[str] = set()
    for c in FEATURE_COLS:
        if c.startswith("HOME_"):
            keys.add(c[5:])
        elif c.startswith("AWAY_"):
            keys.add(c[5:])
    return keys


def _get_static_players() -> list[dict]:
    global _players_static
    if _players_static is None:
        from nba_api.stats.static import players as nba_players  # type: ignore[import-untyped]

        _players_static = nba_players.get_players()
    return _players_static


# ── Auth ───────────────────────────────────────────────────────────────────────

def _create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    to_encode = data.copy()
    expire = datetime.utcnow() + (expires_delta or timedelta(minutes=15))
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)


async def _get_current_user(token: str = Depends(oauth2_scheme)) -> str:
    exc = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username: Optional[str] = payload.get("sub")
        if not username:
            raise exc
    except JWTError:
        raise exc
    return username


# ── Pydantic models ────────────────────────────────────────────────────────────

class LoginRequest(BaseModel):
    username: str
    password: str


class PredictRequest(BaseModel):
    home_team: str
    away_team: str
    is_playoff: bool = False
    spread: Optional[float] = None
    # Optional injury report passed from the /today endpoint.
    # Format: {team_abbr: [{name: str, status: str}, ...]}
    injuries: Optional[dict[str, list[dict[str, str]]]] = None


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    model_found = MODELS_DIR.exists() and any(
        (MODELS_DIR / f).exists()
        for f in ["calibrated_ensemble.pkl", "ensemble.pkl", "best_model.pkl"]
    )
    meta = _get_features_csv_meta()
    return {
        "status": "ok",
        "src_import_ok": _SRC_OK,
        "model_available": model_found,
        "features_available": FEATURES_PATH.exists(),
        "live_schedule_cache_ttl_seconds": _TODAY_CACHE_TTL,
        **meta,
    }


@app.post("/auth/login")
async def login(request: LoginRequest):
    if request.username != AUTH_USERNAME or request.password != AUTH_PASSWORD:
        raise HTTPException(status_code=401, detail="Incorrect username or password")
    token = _create_access_token(
        {"sub": request.username},
        timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES),
    )
    return {"access_token": token, "token_type": "bearer"}


@app.get("/auth/me")
async def get_me(current_user: str = Depends(_get_current_user)):
    return {"username": current_user}


@app.get("/teams")
async def get_teams():
    return [{"abbr": abbr, "name": name} for abbr, name in sorted(NBA_TEAMS.items())]


@app.get("/today")
async def get_today(
    response: Response,
    refresh: bool = Query(False, description="Bypass server cache; refetch ESPN, injuries, and odds"),
    current_user: str = Depends(_get_current_user),
):
    """Return today's scheduled games and current injury report.

    Response is cached (default ~45s, env LIVE_SCHEDULE_CACHE_SECONDS) so the frontend
    can poll without hammering ESPN. Use refresh=true to bypass.
    """
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    response.headers["Pragma"] = "no-cache"

    now = time.time()
    if (
        not refresh
        and _today_cache["data"] is not None
        and (now - _today_cache["ts"]) < _TODAY_CACHE_TTL
    ):
        return _today_cache["data"]

    try:
        from src.live import fetch_injury_report, fetch_todays_games, fetch_tomorrows_games  # type: ignore[import]

        games = fetch_todays_games()
        tomorrow_games = fetch_tomorrows_games()
        print(f"[live] tomorrow games: {len(tomorrow_games)}")
        injuries = fetch_injury_report()
    except Exception as exc:
        print(f"[today] live data fetch failed: {exc}")
        games = []
        tomorrow_games = []
        injuries = {}

    # Enrich games with live Vegas spreads if API key is configured
    if ODDS_API_KEY:
        try:
            from src.live import (  # type: ignore[import]
                et_today_calendar_date,
                is_nba_playoff_heuristic_calendar_date,
            )
            from src.odds_live import get_live_odds

            live_odds = get_live_odds(ODDS_API_KEY, force_refresh=refresh)
            
            # Enrich ESPN games with spreads
            for game in games:
                key = f"{game['home_team']}_{game['away_team']}"
                if key in live_odds:
                    game["home_spread"] = live_odds[key]["home_spread"]
            for game in tomorrow_games:
                key = f"{game['home_team']}_{game['away_team']}"
                if key in live_odds:
                    game["home_spread"] = live_odds[key]["home_spread"]
            
            # Build a set of ESPN game keys (both directions)
            espn_game_keys = {f"{g['home_team']}_{g['away_team']}" for g in games}
            espn_game_keys.update({f"{g['away_team']}_{g['home_team']}" for g in games})
            
            # Add any odds-only games that ESPN missed
            for key, odds_info in live_odds.items():
                if key not in espn_game_keys:
                    game_time = odds_info.get("commence_time", "TBD")
                    if game_time and game_time != "TBD":
                        game_time = _format_game_time(game_time)
                    games.append({
                        "game_id": f"odds_{key}",
                        "home_team": odds_info["home_team"],
                        "away_team": odds_info["away_team"],
                        "game_time": game_time,
                        "status": "Scheduled",
                        "home_score": None,
                        "away_score": None,
                        "home_spread": odds_info.get("home_spread"),
                        "is_playoff": is_nba_playoff_heuristic_calendar_date(
                            et_today_calendar_date()
                        ),
                    })
                    print(f"[today] Added missing game from odds API: {key}")
        except Exception as exc:
            print(f"[today] odds fetch failed: {exc}")

    result = {"games": games, "tomorrow_games": tomorrow_games, "injuries": injuries}
    _today_cache["data"] = result
    _today_cache["ts"] = now
    return result


@app.get("/schedule")
async def get_schedule(
    response: Response,
    schedule_date: str = Query(..., alias="date", description="Calendar date YYYY-MM-DD"),
    team: Optional[str] = Query(None, description="Optional team abbreviation filter"),
    refresh: bool = Query(False, description="Bypass server cache for this date"),
    current_user: str = Depends(_get_current_user),
):
    """NBA games on a single calendar date (ESPN scoreboard), with optional team filter."""
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    response.headers["Pragma"] = "no-cache"
    try:
        cal = date.fromisoformat(schedule_date.strip())
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid date; use YYYY-MM-DD")

    team_f = (team or "").strip().upper() or None
    if team_f is not None and team_f not in NBA_TEAMS:
        raise HTTPException(status_code=400, detail=f"Unknown team: {team_f}")

    cache_key = f"{schedule_date}|{team_f or ''}"
    now = time.time()
    ent = _schedule_cache.get(cache_key)
    if not refresh and ent and (now - ent["ts"]) < _SCHEDULE_CACHE_TTL:
        return ent["data"]

    from src.live import fetch_games_for_calendar_date, et_today_calendar_date  # type: ignore[import]

    try:
        games = fetch_games_for_calendar_date(cal)
    except Exception as exc:
        print(f"[schedule] fetch failed: {exc}")
        games = []

    if ODDS_API_KEY and cal == et_today_calendar_date():
        try:
            from src.live import is_nba_playoff_heuristic_calendar_date  # type: ignore[import]
            from src.odds_live import get_live_odds

            live_odds = get_live_odds(ODDS_API_KEY, force_refresh=refresh)

            for game in games:
                key = f"{game['home_team']}_{game['away_team']}"
                if key in live_odds:
                    game["home_spread"] = live_odds[key]["home_spread"]

            espn_game_keys = {f"{g['home_team']}_{g['away_team']}" for g in games}
            espn_game_keys.update({f"{g['away_team']}_{g['home_team']}" for g in games})

            for key, odds_info in live_odds.items():
                if key not in espn_game_keys:
                    game_time = odds_info.get("commence_time", "TBD")
                    if game_time and game_time != "TBD":
                        game_time = _format_game_time(game_time)
                    games.append(
                        {
                            "game_id": f"odds_{key}",
                            "home_team": odds_info["home_team"],
                            "away_team": odds_info["away_team"],
                            "game_time": game_time,
                            "status": "Scheduled",
                            "home_score": None,
                            "away_score": None,
                            "home_spread": odds_info.get("home_spread"),
                            "is_playoff": is_nba_playoff_heuristic_calendar_date(
                                et_today_calendar_date()
                            ),
                        }
                    )
        except Exception as exc:
            print(f"[schedule] odds fetch failed: {exc}")

    if team_f is not None:
        games = [g for g in games if g["home_team"] == team_f or g["away_team"] == team_f]

    result = {"date": schedule_date, "games": games}
    _schedule_cache[cache_key] = {"ts": now, "data": result}
    return result


@app.get("/teams/{team_abbr}/profile")
async def get_team_profile(team_abbr: str, current_user: str = Depends(_get_current_user)):
    """Latest per-team modeling inputs from processed features.csv."""
    if not _SRC_OK:
        raise HTTPException(status_code=503, detail=f"src.model import failed: {_SRC_ERR}")
    abbr = team_abbr.upper().strip()
    if abbr not in NBA_TEAMS:
        raise HTTPException(status_code=400, detail=f"Unknown team: {abbr}")

    df = _get_features_df()
    home_rows = df[df["HOME_TEAM_ABBREVIATION"] == abbr]
    away_rows = df[df["AWAY_TEAM_ABBREVIATION"] == abbr]

    if home_rows.empty and away_rows.empty:
        raise HTTPException(
            status_code=404,
            detail="No feature rows for this team. Run preprocess with current data.",
        )

    best_perspective: Optional[str] = None
    best_row = None
    for perspective, rows in [("HOME", home_rows), ("AWAY", away_rows)]:
        if not rows.empty:
            row = rows.iloc[-1]
            if best_row is None or row["GAME_DATE"] > best_row["GAME_DATE"]:
                best_perspective, best_row = perspective, row

    prefix = (best_perspective or "HOME") + "_"
    opp_col = (
        "AWAY_TEAM_ABBREVIATION" if best_perspective == "HOME" else "HOME_TEAM_ABBREVIATION"
    )
    opponent = str(best_row[opp_col]) if opp_col in best_row.index else ""

    allowed = _team_snapshot_suffixes()
    snapshot: dict[str, Any] = {}
    for col in best_row.index:
        if not isinstance(col, str) or not col.startswith(prefix):
            continue
        suffix = col[len(prefix) :]
        if suffix not in allowed:
            continue
        val = best_row[col]
        if pd.isna(val):
            continue
        if isinstance(val, bool):
            snapshot[suffix] = val
        elif isinstance(val, np.bool_):
            snapshot[suffix] = bool(val)
        elif isinstance(val, numbers.Integral):
            snapshot[suffix] = int(val)
        elif isinstance(val, numbers.Real):
            snapshot[suffix] = float(val)
        else:
            snapshot[suffix] = str(val)

    return {
        "team": abbr,
        "team_name": NBA_TEAMS[abbr],
        "as_of": str(best_row["GAME_DATE"]),
        "last_role": (best_perspective or "HOME").lower(),
        "opponent": opponent,
        "snapshot": snapshot,
    }


@app.get("/players/search")
async def players_search(
    q: str = Query(..., min_length=2, max_length=80),
    limit: int = Query(25, ge=1, le=50),
    current_user: str = Depends(_get_current_user),
):
    ql = q.strip().lower()
    out: list[dict[str, Any]] = []
    for p in _get_static_players():
        if ql in str(p.get("full_name", "")).lower():
            out.append(
                {
                    "id": int(p["id"]),
                    "full_name": p.get("full_name", ""),
                    "is_active": bool(p.get("is_active", False)),
                }
            )
            if len(out) >= limit:
                break
    return {"results": out}


@app.get("/players/{player_id}/gamelog")
async def player_gamelog(
    player_id: int,
    season: Optional[str] = Query(None, description="NBA season e.g. 2025-26"),
    last_n: int = Query(10, ge=1, le=82),
    current_user: str = Depends(_get_current_user),
):
    season_str = (season or "").strip() or _current_nba_season_str()
    if len(season_str) != 7 or season_str[4] != "-":
        raise HTTPException(status_code=400, detail="season must look like 2025-26")

    cache_key = f"{player_id}|{season_str}|{last_n}"
    now = time.time()
    ent = _player_gamelog_cache.get(cache_key)
    if ent and (now - ent["ts"]) < _PLAYER_GAMELOG_TTL:
        return ent["data"]

    try:
        from nba_api.stats.endpoints.playergamelog import PlayerGameLog  # type: ignore[import-untyped]
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"nba_api unavailable: {exc}") from exc

    try:
        gamelog = PlayerGameLog(
            player_id=str(player_id),
            season=season_str,
            season_type_all_star="Regular Season",
            timeout=25,
        )
        frames = gamelog.get_data_frames()
        df = frames[0] if frames else pd.DataFrame()
    except Exception as exc:
        print(f"[gamelog] nba_api error: {exc}")
        raise HTTPException(
            status_code=502, detail="Could not load game log from stats.nba.com"
        ) from exc

    if df.empty:
        result: dict[str, Any] = {
            "player_id": player_id,
            "season": season_str,
            "games": [],
            "message": "No regular-season games for this player and season.",
        }
        _player_gamelog_cache[cache_key] = {"ts": now, "data": result}
        return result

    sort_col = "GAME_DATE" if "GAME_DATE" in df.columns else df.columns[0]
    df2 = df.sort_values(sort_col, ascending=False).head(last_n)

    keep = [
        c
        for c in [
            "GAME_DATE",
            "MATCHUP",
            "WL",
            "MIN",
            "PTS",
            "REB",
            "AST",
            "FGM",
            "FGA",
            "FG3M",
            "FG3A",
            "FTM",
            "FTA",
            "OREB",
            "DREB",
            "STL",
            "BLK",
            "TOV",
            "PF",
            "PLUS_MINUS",
        ]
        if c in df2.columns
    ]
    rows: list[dict[str, Any]] = []
    for _, row in df2[keep].iterrows():
        rdict: dict[str, Any] = {}
        for c in keep:
            val = row[c]
            if pd.isna(val):
                rdict[c] = None
            elif isinstance(val, (np.integer,)):
                rdict[c] = int(val)
            elif isinstance(val, (np.floating, float)):
                rdict[c] = float(val)
            else:
                rdict[c] = str(val)
        rows.append(rdict)

    result = {
        "player_id": player_id,
        "season": season_str,
        "games": rows,
    }
    _player_gamelog_cache[cache_key] = {"ts": now, "data": result}
    return result


@app.post("/predict")
async def predict(
    request: PredictRequest,
    current_user: str = Depends(_get_current_user),
):
    home_abbr = request.home_team.upper()
    away_abbr = request.away_team.upper()

    if home_abbr not in NBA_TEAMS:
        raise HTTPException(status_code=400, detail=f"Unknown team: {home_abbr}")
    if away_abbr not in NBA_TEAMS:
        raise HTTPException(status_code=400, detail=f"Unknown team: {away_abbr}")
    if home_abbr == away_abbr:
        raise HTTPException(status_code=400, detail="Home and away teams must be different")

    # Auto-fetch live spread if not provided and API key is configured
    spread = request.spread
    if spread is None and ODDS_API_KEY:
        try:
            from src.odds_live import get_spread_for_game

            live_spread = get_spread_for_game(home_abbr, away_abbr, ODDS_API_KEY)
            if live_spread is not None:
                spread = live_spread
                print(f"[predict] Using live spread: {spread}")
        except Exception as exc:
            print(f"[predict] Live spread fetch failed: {exc}")

    features_df = _get_features_df()

    # Choose model: use dedicated playoff model for playoff games when available
    active_model = None
    active_feature_cols = FEATURE_COLS
    if request.is_playoff:
        po_model = _get_playoff_model()
        if po_model is not None:
            active_model = po_model
            active_feature_cols = PLAYOFF_FEATURE_COLS if PLAYOFF_FEATURE_COLS else FEATURE_COLS
    if active_model is None:
        active_model = _get_model()

    try:
        home_stats = _get_team_latest_stats(features_df, home_abbr)
        away_stats = _get_team_latest_stats(features_df, away_abbr)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    series_ctx: dict = {
        "SERIES_GAME_NUM": 0, "HOME_SERIES_WINS": 0,
        "AWAY_SERIES_WINS": 0, "SERIES_LEAD": 0,
    }
    if request.is_playoff:
        series_ctx = _get_series_context(features_df, home_abbr, away_abbr)

    X = _build_feature_vector(
        home_stats, away_stats, active_feature_cols,
        series_ctx, spread=spread, is_playoff=request.is_playoff,
    )

    # Apply live injury adjustments when the caller supplies an injury report.
    if request.injuries:
        try:
            from src.live import get_lineup_adjusted_prediction  # type: ignore[import]

            adjusted = get_lineup_adjusted_prediction(
                home_abbr, away_abbr, request.injuries, X.iloc[0].to_dict()
            )
            X = pd.DataFrame([adjusted])[X.columns]
        except Exception as exc:
            print(f"[predict] Injury adjustment skipped: {exc}")


    X = align_features_for_model(active_model, X)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prob_home = float(active_model.predict_proba(X)[0][1])

    prob_away = 1.0 - prob_home
    threshold = _load_threshold()
    # Match training (src/model.py): home predicted iff calibrated P(home) >= T
    predicted_winner = home_abbr if prob_home >= threshold else away_abbr
    winner_prob = prob_home if predicted_winner == home_abbr else prob_away

    if winner_prob >= 0.65:
        confidence = "High"
    elif winner_prob >= 0.57:
        confidence = "Medium"
    else:
        confidence = "Low"

    model_used = ("playoff_model" if (request.is_playoff and active_model is not _get_model())
                  else "regular_model")

    return {
        "home_win_prob": round(prob_home, 4),
        "away_win_prob": round(prob_away, 4),
        "predicted_winner": predicted_winner,
        "confidence": confidence,
        "threshold": round(threshold, 3),
        "home_team": home_abbr,
        "away_team": away_abbr,
        "model_used": model_used,
    }
