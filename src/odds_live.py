"""Fetch live Vegas odds from The Odds API.

Free tier: 500 requests/month (no credit card required).
Signup: https://the-odds-api.com
"""

import os
import time
from typing import Optional

import requests

_ODDS_API_URL = "https://api.the-odds-api.com/v4/sports/basketball_nba/odds"

# Cache to conserve API quota (default 2 minutes; override with ODDS_CACHE_SECONDS)
_odds_cache: dict = {"data": {}, "ts": 0.0}


def _odds_cache_ttl() -> float:
    raw = os.getenv("ODDS_CACHE_SECONDS", "120")
    try:
        v = float(raw)
        return max(15.0, min(v, 600.0))
    except (TypeError, ValueError):
        return 120.0

# Full mapping of NBA team names to abbreviations
_NAME_TO_ABBR: dict[str, str] = {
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
    "Los Angeles Clippers": "LAC",
    "LA Clippers": "LAC",
    "Los Angeles Lakers": "LAL",
    "LA Lakers": "LAL",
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


def _team_abbr(full_name: str) -> str:
    """Convert full team name to abbreviation."""
    return _NAME_TO_ABBR.get(full_name, full_name[:3].upper())


def get_live_odds(api_key: Optional[str] = None, force_refresh: bool = False) -> dict[str, dict]:
    """
    Fetch current NBA spreads from The Odds API.

    Returns dict mapping game key (home_away) to odds info:
    {
        "LAL_GSW": {
            "home_team": "LAL",
            "away_team": "GSW",
            "home_spread": -5.5,
            "away_spread": 5.5,
            "commence_time": "2026-05-13T02:00:00Z"
        },
        ...
    }

    Results are cached (default 120s; env ODDS_CACHE_SECONDS) to conserve API quota.
    """
    global _odds_cache

    now = time.time()
    ttl = _odds_cache_ttl()
    if not force_refresh and _odds_cache["data"] and (now - _odds_cache["ts"]) < ttl:
        return _odds_cache["data"]

    if not api_key:
        api_key = os.getenv("ODDS_API_KEY")

    if not api_key:
        print("[odds_live] No API key configured")
        return {}

    try:
        resp = requests.get(
            _ODDS_API_URL,
            params={
                "apiKey": api_key,
                "regions": "us",
                "markets": "spreads",
                "oddsFormat": "american",
            },
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()

        remaining = resp.headers.get("x-requests-remaining", "?")
        print(f"[odds_live] API requests remaining this month: {remaining}")
    except requests.exceptions.Timeout:
        print("[odds_live] API request timed out")
        return _odds_cache.get("data", {})
    except requests.exceptions.RequestException as exc:
        print(f"[odds_live] API error: {exc}")
        return _odds_cache.get("data", {})
    except ValueError as exc:
        print(f"[odds_live] JSON parse error: {exc}")
        return _odds_cache.get("data", {})

    odds_map: dict[str, dict] = {}
    for game in data:
        home = game.get("home_team", "")
        away = game.get("away_team", "")

        home_abbr = _team_abbr(home)
        away_abbr = _team_abbr(away)

        home_spread = _extract_spread(game, home)

        if home_spread is not None:
            key = f"{home_abbr}_{away_abbr}"
            odds_map[key] = {
                "home_team": home_abbr,
                "away_team": away_abbr,
                "home_spread": home_spread,
                "away_spread": -home_spread,
                "commence_time": game.get("commence_time"),
            }

    _odds_cache["data"] = odds_map
    _odds_cache["ts"] = now

    print(f"[odds_live] Fetched odds for {len(odds_map)} games")
    return odds_map


def _extract_spread(game: dict, home_team: str) -> Optional[float]:
    """Extract home spread from first available bookmaker."""
    for bookmaker in game.get("bookmakers", []):
        for market in bookmaker.get("markets", []):
            if market.get("key") == "spreads":
                for outcome in market.get("outcomes", []):
                    if outcome.get("name") == home_team:
                        point = outcome.get("point")
                        if point is not None:
                            return float(point)
    return None


def get_spread_for_game(
    home_team: str, away_team: str, api_key: Optional[str] = None
) -> Optional[float]:
    """
    Get the home spread for a specific game.

    Args:
        home_team: Home team abbreviation (e.g., "LAL")
        away_team: Away team abbreviation (e.g., "GSW")
        api_key: Optional API key (defaults to ODDS_API_KEY env var)

    Returns:
        Home spread as float (e.g., -5.5) or None if not found.
    """
    odds = get_live_odds(api_key)
    key = f"{home_team}_{away_team}"

    if key in odds:
        return odds[key]["home_spread"]

    key_rev = f"{away_team}_{home_team}"
    if key_rev in odds:
        return -odds[key_rev]["home_spread"]

    return None


def clear_cache() -> None:
    """Clear the odds cache (useful for testing)."""
    global _odds_cache
    _odds_cache = {"data": {}, "ts": 0.0}
