"""Real-time NBA data: today's scheduled games and current injury report."""

from __future__ import annotations

import requests
from datetime import date as date_type
from datetime import datetime, timedelta

# ---------------------------------------------------------------------------
# Timezone helpers — all NBA scheduling uses US Eastern Time.
# Use stdlib zoneinfo (Python 3.9+) and fall back to pytz if needed.
# ---------------------------------------------------------------------------
try:
    from zoneinfo import ZoneInfo as _ZoneInfo  # type: ignore[import]
    _ET = _ZoneInfo("America/New_York")
    def _now_et() -> datetime:
        return datetime.now(_ET)
except Exception:
    try:
        import pytz as _pytz  # type: ignore[import]
        _ET_PYTZ = _pytz.timezone("America/New_York")
        def _now_et() -> datetime:  # type: ignore[misc]
            return datetime.now(_ET_PYTZ)
    except Exception:
        # Last resort: offset UTC by -5 h (EST; ignores DST but better than local)
        def _now_et() -> datetime:  # type: ignore[misc]
            return datetime.utcnow() - timedelta(hours=5)

_ESPN_SCOREBOARD_URL = (
    "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
)
_ESPN_INJURIES_URL = (
    "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
)

_TEAM_NAME_TO_ABBR: dict[str, str] = {
    "Atlanta Hawks": "ATL",
    "Boston Celtics": "BOS",
    "Brooklyn Nets": "BKN",
    "Charlotte Hornets": "CHA",
    "Chicago Bulls": "CHI",
    "Cleveland Cavaliers": "CLE",
    "Dallas Mavericks": "DAL",
    "Denver Nuggets": "DEN",
    "Detroit Pistons": "DET",
    "Golden State Warriors": "GSW",
    "Houston Rockets": "HOU",
    "Indiana Pacers": "IND",
    "LA Clippers": "LAC",
    "Los Angeles Lakers": "LAL",
    "Memphis Grizzlies": "MEM",
    "Miami Heat": "MIA",
    "Milwaukee Bucks": "MIL",
    "Minnesota Timberwolves": "MIN",
    "New Orleans Pelicans": "NOP",
    "New York Knicks": "NYK",
    "Oklahoma City Thunder": "OKC",
    "Orlando Magic": "ORL",
    "Philadelphia 76ers": "PHI",
    "Phoenix Suns": "PHX",
    "Portland Trail Blazers": "POR",
    "Sacramento Kings": "SAC",
    "San Antonio Spurs": "SAS",
    "Toronto Raptors": "TOR",
    "Utah Jazz": "UTA",
    "Washington Wizards": "WAS",
}

_ESPN_STATUS_MAP: dict[str, str] = {
    "STATUS_SCHEDULED": "Scheduled",
    "STATUS_IN_PROGRESS": "In Progress",
    "STATUS_FINAL": "Final",
}

# ESPN season.type: 2 = regular season, 3 = playoffs (see scoreboard JSON).
_ESPN_REGULAR_SEASON_TYPES = {1, 2}  # 1 preseason, 2 regular (IDs observed in the wild)
_ESPN_PLAYOFF_SEASON_TYPES = {3}


def is_nba_playoff_heuristic_calendar_date(cal: date_type) -> bool:
    """If ESPN does not label the slate, treat Apr 15–Jun 30 as playoff window (NBA)."""
    m, d = cal.month, cal.day
    if m > 6 or m < 4:
        return False
    if m == 4:
        return d >= 15
    return True  # May, June


def et_today_calendar_date() -> date_type:
    """Current calendar date in US Eastern (matches NBA slate day logic)."""
    return _now_et().date()


def _espn_event_is_playoff(event: dict) -> bool | None:
    """True/False from ESPN when present; None if unknown."""
    season = event.get("season")
    if not isinstance(season, dict):
        return None
    stype = season.get("type")
    if isinstance(stype, dict):
        stype = stype.get("id") or stype.get("type")
    if isinstance(stype, int):
        if stype in _ESPN_PLAYOFF_SEASON_TYPES:
            return True
        if stype in _ESPN_REGULAR_SEASON_TYPES:
            return False
    slug = str(season.get("slug") or "").lower()
    if "playoff" in slug or "post-season" in slug or "postseason" in slug:
        return True
    if "regular" in slug or "preseason" in slug or "pre-season" in slug:
        return False
    return None

# ESPN uses non-standard abbreviations for some teams — map them to NBA standard.
_ESPN_ABBR_TO_NBA: dict[str, str] = {
    "GS": "GSW",
    "NY": "NYK",
    "SA": "SAS",
    "NO": "NOP",
    "PHO": "PHX",
    "WSH": "WAS",
    "UTH": "UTA",
    "BKN": "BKN",
    "NJ": "BKN",
    "CHA": "CHA",
    "CHAR": "CHA",
}


def _fetch_espn_scoreboard(date_str: str | None = None) -> list[dict]:
    """Fetch games from ESPN scoreboard API.

    date_str: "YYYYMMDD" for a specific date, or None for today.
    Returns list of game dicts with keys: game_id, home_team, away_team,
    game_time, status, home_score, away_score, is_playoff.
    """
    url = _ESPN_SCOREBOARD_URL
    if date_str:
        url = f"{url}?dates={date_str}"

    try:
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        print(f"[live] ESPN scoreboard error (date={date_str}): {exc}")
        return []

    now_et = _now_et()
    ref_cal: date_type = now_et.date()
    if date_str and len(date_str) == 8:
        try:
            ref_cal = datetime.strptime(date_str, "%Y%m%d").date()
        except ValueError:
            pass

    games: list[dict] = []
    for event in data.get("events", []):
        event_id: str = str(event.get("id", ""))

        status_type = event.get("status", {}).get("type", {})
        espn_status_name: str = status_type.get("name", "STATUS_SCHEDULED")
        status = _ESPN_STATUS_MAP.get(espn_status_name, "Scheduled")
        game_time: str = status_type.get("shortDetail", "")

        competition = (event.get("competitions") or [{}])[0]
        home_team = "???"
        away_team = "???"
        home_score: int | None = None
        away_score: int | None = None

        for competitor in competition.get("competitors", []):
            raw_abbr: str = competitor.get("team", {}).get("abbreviation", "???").upper()
            abbr = _ESPN_ABBR_TO_NBA.get(raw_abbr, raw_abbr)
            score_raw = competitor.get("score", "0")
            score = int(score_raw) if status != "Scheduled" else None

            if competitor.get("homeAway") == "home":
                home_team = abbr
                home_score = score
            else:
                away_team = abbr
                away_score = score

        slate_date = ref_cal
        ev_date = event.get("date")
        if isinstance(ev_date, str) and len(ev_date) >= 10:
            try:
                dt_utc = datetime.fromisoformat(ev_date.replace("Z", "+00:00"))
                et_tz = _now_et().tzinfo
                if et_tz is not None:
                    slate_date = dt_utc.astimezone(et_tz).date()
            except Exception:
                pass

        espn_po = _espn_event_is_playoff(event)
        is_playoff = (
            espn_po if espn_po is not None else is_nba_playoff_heuristic_calendar_date(slate_date)
        )

        games.append(
            {
                "game_id": event_id,
                "home_team": home_team,
                "away_team": away_team,
                "game_time": game_time,
                "status": status,
                "home_score": home_score,
                "away_score": away_score,
                "is_playoff": bool(is_playoff),
            }
        )

    return games


def fetch_todays_games() -> list[dict]:
    """Return today's NBA games from the ESPN scoreboard API.

    All date arithmetic uses US Eastern Time so the server's local timezone
    does not cause the wrong NBA schedule date to be queried.
    """
    now_et = _now_et()
    print(f"[live] fetch_todays_games: ET now={now_et.strftime('%Y-%m-%d %H:%M %Z')}")
    games = _fetch_espn_scoreboard()
    print(f"[live] fetch_todays_games: found {len(games)} game(s)")
    return games


def fetch_games_for_calendar_date(cal: date_type) -> list[dict]:
    """Return NBA games on a calendar date using the ESPN scoreboard API.

    The ``dates`` query uses ``YYYYMMDD`` in ESPN's expected format.
    """
    ymd = cal.strftime("%Y%m%d")
    return _fetch_espn_scoreboard(ymd)


def fetch_tomorrows_games() -> list[dict]:
    """Return tomorrow's NBA games from the ESPN scoreboard API.

    All date arithmetic uses US Eastern Time.
    """
    now_et = _now_et()
    tomorrow_str = (now_et + timedelta(days=1)).strftime("%Y%m%d")
    print(
        f"[live] fetch_tomorrows_games: ET now={now_et.strftime('%Y-%m-%d %H:%M %Z')}, "
        f"querying date={tomorrow_str}"
    )
    games = _fetch_espn_scoreboard(tomorrow_str)
    print(f"[live] fetch_tomorrows_games: found {len(games)} game(s)")
    return games


def fetch_injury_report() -> dict[str, list[dict]]:
    """Fetch current NBA injury report from ESPN's public API.

    Returns a dict keyed by team abbreviation with lists of injured/questionable
    players and their status. Returns empty dict on any failure.
    """
    try:
        resp = requests.get(_ESPN_INJURIES_URL, timeout=10)
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        print(f"[live] fetch_injury_report error: {exc}")
        return {}

    report: dict[str, list[dict]] = {}

    for entry in data.get("injuries", []):
        team_name: str = entry.get("displayName", "")
        abbr = _TEAM_NAME_TO_ABBR.get(team_name)

        if not abbr:
            for full, a in _TEAM_NAME_TO_ABBR.items():
                if full.split()[-1] in team_name or team_name in full:
                    abbr = a
                    break

        if not abbr:
            continue

        players: list[dict] = []
        for injury in entry.get("injuries", []):
            athlete = injury.get("athlete", {})
            name: str = athlete.get("displayName", "Unknown")
            raw_status: str = injury.get("status", "Out")

            upper = raw_status.upper()
            if "OUT" in upper or "DOUBTFUL" in upper:
                normalized = "Out"
            elif "QUESTION" in upper:
                normalized = "Questionable"
            elif "PROBABLE" in upper:
                normalized = "Probable"
            else:
                normalized = raw_status.title()

            players.append({"name": name, "status": normalized})

        if players:
            report[abbr] = players

    return report


def get_lineup_adjusted_prediction(
    home_team: str,
    away_team: str,
    injuries: dict[str, list[dict]],
    base_features: dict,
) -> dict:
    """Adjust star-impact features based on confirmed injuries before prediction.

    Players listed as 'Out' have their full contribution removed from the
    team's star/lineup impact scores.  Players listed as 'Questionable' have
    50% of their contribution removed.  Differential features are recomputed
    after adjustment.
    """
    features = dict(base_features)

    for team_abbr, prefix in [(home_team, "HOME"), (away_team, "AWAY")]:
        team_injuries = injuries.get(team_abbr, [])
        if not team_injuries:
            continue

        out_count = sum(1 for p in team_injuries if p["status"] == "Out")
        q_count = sum(1 for p in team_injuries if p["status"] == "Questionable")

        # Heuristic: assume 8-man rotation; each missing player proportionally
        # reduces team star/lineup scores. Cap total reduction at 80%.
        rotation_size = 8.0
        reduction = min(
            (out_count + q_count * 0.5) / rotation_size,
            0.8,
        )
        if reduction <= 0:
            continue

        for stat_key in (
            f"{prefix}_STAR_IMPACT_SCORE",
            f"{prefix}_LINEUP_STAR_SCORE",
            f"{prefix}_ROSTER_DEPTH_PIE",
        ):
            val = features.get(stat_key)
            if val is not None:
                try:
                    features[stat_key] = float(val) * (1.0 - reduction)
                except (TypeError, ValueError):
                    pass

        # If there are any "Out" players, the star is assumed absent for
        # the binary/fractional star-active features.
        if out_count > 0:
            features[f"{prefix}_STAR_ACTIVE"] = 0.0
            features[f"{prefix}_STAR_MIN_PCT"] = 0.0

    # Recompute DIFF_ counterparts for all adjusted stats.
    for stat in (
        "STAR_IMPACT_SCORE",
        "LINEUP_STAR_SCORE",
        "STAR_ACTIVE",
        "STAR_MIN_PCT",
        "ROSTER_DEPTH_PIE",
    ):
        h_key = f"HOME_{stat}"
        a_key = f"AWAY_{stat}"
        d_key = f"DIFF_{stat}"
        h_val = features.get(h_key)
        a_val = features.get(a_key)
        if h_val is not None and a_val is not None:
            try:
                features[d_key] = float(h_val) - float(a_val)
            except (TypeError, ValueError):
                pass

    return features
