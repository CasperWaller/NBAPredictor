import io
import os
import re
import glob
import time
import numpy as np
import pandas as pd

ODDS_DIR = os.path.join("data", "raw", "odds")

SBR_SEASONS = [
    "2010-11", "2011-12", "2012-13", "2013-14", "2014-15",
    "2015-16", "2016-17", "2017-18", "2018-19", "2019-20",
    "2020-21", "2021-22", "2022-23", "2023-24", "2024-25",
]

SBR_TEAM_MAP = {
    "Atlanta": "ATL", "Boston": "BOS", "Brooklyn": "BKN",
    "NewJersey": "BKN", "NJNets": "BKN",
    "Charlotte": "CHA", "Bobcats": "CHA",
    "Chicago": "CHI", "Cleveland": "CLE", "Dallas": "DAL",
    "Denver": "DEN", "Detroit": "DET", "GoldenState": "GSW",
    "Houston": "HOU", "Indiana": "IND",
    "LAClippers": "LAC", "LACLippers": "LAC", "LALakers": "LAL",
    "Memphis": "MEM", "Miami": "MIA", "Milwaukee": "MIL",
    "Minnesota": "MIN", "NewOrleans": "NOP",
    "NOHornets": "NOP", "NOOklahoma": "NOP",
    "NewYork": "NYK", "OklahomaCity": "OKC", "Oklahoma": "OKC",
    "Orlando": "ORL", "Philadelphia": "PHI", "Phoenix": "PHX",
    "Portland": "POR", "Sacramento": "SAC", "SanAntonio": "SAS",
    "Toronto": "TOR", "Utah": "UTA", "Washington": "WAS",
}


# ─── Fetching ────────────────────────────────────────────────────────────────

def fetch_sbr_odds(seasons: list = None) -> None:
    """Scrape NBA historical odds from SBR and cache each season as a CSV."""
    import requests

    if seasons is None:
        seasons = SBR_SEASONS

    os.makedirs(ODDS_DIR, exist_ok=True)
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                      "AppleWebKit/537.36 (KHTML, like Gecko) "
                      "Chrome/120.0.0.0 Safari/537.36"
    }

    for season in seasons:
        out_path = os.path.join(ODDS_DIR, f"nba_odds_{season}.csv")
        if os.path.exists(out_path):
            print(f"  {season}: already cached")
            continue

        url = f"https://www.sportsbookreviewsonline.com/scoresoddsarchives/nba-odds-{season}/"
        print(f"  Fetching {season} ...", end=" ", flush=True)

        try:
            resp = requests.get(url, headers=headers, timeout=30)
            resp.raise_for_status()
            tables = pd.read_html(io.StringIO(resp.text), flavor="lxml")
        except Exception as e:
            short = str(e)[:120]
            print(f"failed ({short})")
            continue

        if not tables:
            print("no table found")
            continue

        df = tables[0]
        df.to_csv(out_path, index=False)
        print(f"saved {len(df)} rows  |  columns: {list(df.columns)}")
        time.sleep(2.5)

    print("Done.")


# ─── Parsing helpers ──────────────────────────────────────────────────────────

def _parse_spread(val) -> float:
    """Convert SBR close cell to float. 'pk'/'PK' → 0.0, 'NL'/blank → NaN."""
    if pd.isna(val):
        return np.nan
    s = str(val).strip().lower()
    if s in ("pk", "pick", "ev", "0", "0.0"):
        return 0.0
    if s in ("nl", "", "nan", "n/a", "-"):
        return np.nan
    s_clean = re.sub(r"[^0-9.\-+]", "", s)
    try:
        return float(s_clean)
    except ValueError:
        return np.nan


def _parse_date(date_val, season_str: str) -> pd.Timestamp:
    """Parse SBR MMDD integer date, inferring year from season string.
    E.g. 113 → January 13, 1022 → October 22."""
    try:
        mmdd = str(int(float(str(date_val).strip()))).zfill(4)
    except (ValueError, TypeError):
        return pd.NaT
    month = int(mmdd[:2])
    day = int(mmdd[2:])
    start_year = int(season_str.split("-")[0])
    year = start_year if month >= 9 else start_year + 1
    try:
        return pd.Timestamp(year=year, month=month, day=day)
    except Exception:
        return pd.NaT


def _detect_col(columns: list, candidates: tuple):
    for col in columns:
        if str(col).strip().lower() in candidates:
            return col
    return None


def _home_spread_from_pair(v_close_raw, h_close_raw,
                            v_open_raw=None, h_open_raw=None):
    """Returns (HOME_SPREAD, OVER_UNDER, HOME_OPEN_SPREAD).

    SBR convention: favored team row has the spread (≤40); the other row has the
    over/under total (>40 for NBA). HOME_SPREAD < 0 when home is favored.
    HOME_OPEN_SPREAD uses the same sign convention applied to the Open column.
    """
    v = _parse_spread(v_close_raw)
    h = _parse_spread(h_close_raw)

    def is_spread(x):
        return (not pd.isna(x)) and abs(x) <= 40

    v_looks = is_spread(v)
    h_looks = is_spread(h)

    if v_looks and not h_looks:
        home_spread = float(v)       # away favored → positive
        over_under  = h if not pd.isna(h) else np.nan
    elif h_looks and not v_looks:
        home_spread = float(-h)      # home favored → negative
        over_under  = v if not pd.isna(v) else np.nan
    elif v_looks and h_looks:
        home_spread = 0.0
        over_under  = np.nan
    else:
        home_spread = np.nan
        over_under  = np.nan

    # Opening line — same logic applied to the Open column
    home_open_spread = np.nan
    if v_open_raw is not None and h_open_raw is not None:
        vo = _parse_spread(v_open_raw)
        ho = _parse_spread(h_open_raw)
        vo_looks = is_spread(vo)
        ho_looks = is_spread(ho)
        if vo_looks and not ho_looks:
            home_open_spread = float(vo)
        elif ho_looks and not vo_looks:
            home_open_spread = float(-ho)
        elif vo_looks and ho_looks:
            home_open_spread = 0.0

    return home_spread, over_under, home_open_spread


# ─── File loading ─────────────────────────────────────────────────────────────

def _is_preprocessed_format(df: pd.DataFrame) -> bool:
    """Check if CSV is already in preprocessed format (not raw SBR)."""
    expected_cols = {"GAME_DATE", "HOME_TEAM_ABBREVIATION", "AWAY_TEAM_ABBREVIATION", "HOME_SPREAD"}
    return expected_cols.issubset(set(df.columns))


def _load_preprocessed_file(path: str) -> pd.DataFrame:
    """Load a CSV that's already in the preprocessed odds format."""
    df = pd.read_csv(path)
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
    
    # Ensure required columns exist
    for col in ["OVER_UNDER", "HOME_OPEN_SPREAD"]:
        if col not in df.columns:
            df[col] = np.nan
    
    return df[["GAME_DATE", "HOME_TEAM_ABBREVIATION", "AWAY_TEAM_ABBREVIATION",
               "HOME_SPREAD", "OVER_UNDER", "HOME_OPEN_SPREAD"]]


def _load_one_file(path: str, season_str: str) -> pd.DataFrame:
    try:
        if path.lower().endswith((".xlsx", ".xls")):
            raw = pd.read_excel(path, header=0, dtype=str)
        else:
            raw = pd.read_csv(path, header=0, dtype=str)
    except Exception as e:
        print(f"  Warning: could not read {path}: {e}")
        return pd.DataFrame()

    raw.columns = [str(c).strip() for c in raw.columns]
    
    # Check if file is already in preprocessed format (not raw SBR)
    if _is_preprocessed_format(raw):
        return _load_preprocessed_file(path)

    # SBR scraped CSVs have numeric column names (0-12); named Excel files have text headers.
    # Numeric layout: 0=Date, 1=Rot, 2=VH, 3=Team, 9=Open, 10=Close, 11=ML, 12=2H
    cols = list(raw.columns)
    if cols == [str(i) for i in range(len(cols))]:
        # Numeric layout: 0=Date, 1=Rot, 2=VH, 3=Team, 9=Open, 10=Close, 11=ML, 12=2H
        date_col, vh_col, team_col, open_col, close_col = "0", "2", "3", "9", "10"
    else:
        vh_col    = _detect_col(cols, ("vh", "v/h", "h/v"))
        team_col  = _detect_col(cols, ("team",))
        open_col  = _detect_col(cols, ("open", "opening", "opn"))
        close_col = _detect_col(cols, ("close", "closing", "cls", "cl"))
        date_col  = _detect_col(cols, ("date",))
        # Fallback: detect date column by MMDD value range
        if date_col is None:
            for col in cols:
                if col in (vh_col, team_col, open_col, close_col):
                    continue
                sample = pd.to_numeric(raw[col].dropna().head(10), errors="coerce").dropna()
                if len(sample) > 0 and sample.between(101, 1231).all():
                    date_col = col
                    break

    if not all([vh_col, team_col, close_col]):
        print(f"  Warning: missing required columns in {os.path.basename(path)}. "
              f"Found: {cols}")
        print(f"  Sample:\n{raw.head(4).to_string()}")
        return pd.DataFrame()

    # Drop completely empty rows
    raw = raw[raw[team_col].notna()].reset_index(drop=True)

    # Forward-fill date
    if date_col and date_col in raw.columns:
        raw[date_col] = raw[date_col].replace(["nan", "NaN", "VH", ""], np.nan).ffill()

    # Keep only game rows (VH must be V or H)
    raw = raw[raw[vh_col].str.strip().str.upper().isin(["V", "H"])].reset_index(drop=True)

    rows = []
    i = 0
    while i < len(raw) - 1:
        row_v = raw.iloc[i]
        row_h = raw.iloc[i + 1]
        if (str(row_v[vh_col]).strip().upper() == "V" and
                str(row_h[vh_col]).strip().upper() == "H"):

            away_name = str(row_v[team_col]).strip()
            home_name = str(row_h[team_col]).strip()
            v_open = row_v[open_col] if open_col and open_col in raw.columns else None
            h_open = row_h[open_col] if open_col and open_col in raw.columns else None
            home_spread, over_under, home_open_spread = _home_spread_from_pair(
                row_v[close_col], row_h[close_col], v_open, h_open
            )
            date_raw = row_h[date_col] if date_col else np.nan
            game_date = _parse_date(date_raw, season_str) if date_col else pd.NaT

            away_abbr = SBR_TEAM_MAP.get(away_name)
            home_abbr = SBR_TEAM_MAP.get(home_name)

            if away_abbr and home_abbr and game_date is not pd.NaT:
                rows.append({
                    "GAME_DATE": game_date,
                    "HOME_TEAM_ABBREVIATION": home_abbr,
                    "AWAY_TEAM_ABBREVIATION": away_abbr,
                    "HOME_SPREAD": home_spread,
                    "OVER_UNDER": over_under,
                    "HOME_OPEN_SPREAD": home_open_spread,
                })
            i += 2
        else:
            i += 1

    return pd.DataFrame(rows)


# ─── Public loader ────────────────────────────────────────────────────────────

def load_odds() -> pd.DataFrame:
    """Load all cached SBR CSVs from ODDS_DIR into a normalised DataFrame.

    Columns: GAME_DATE, HOME_TEAM_ABBREVIATION, AWAY_TEAM_ABBREVIATION, HOME_SPREAD
    HOME_SPREAD < 0 → home team favoured; > 0 → away team favoured.
    """
    files = sorted(
        glob.glob(os.path.join(ODDS_DIR, "*.xlsx")) +
        glob.glob(os.path.join(ODDS_DIR, "*.xls")) +
        glob.glob(os.path.join(ODDS_DIR, "*.csv"))
    )
    empty = pd.DataFrame(columns=["GAME_DATE", "HOME_TEAM_ABBREVIATION",
                                   "AWAY_TEAM_ABBREVIATION", "HOME_SPREAD",
                                   "OVER_UNDER", "HOME_OPEN_SPREAD"])
    if not files:
        print(f"  Warning: no odds files in {ODDS_DIR}. HOME_SPREAD will be NaN for all games.")
        return empty

    dfs = []
    for path in files:
        fname = os.path.basename(path)
        m = re.search(r"(\d{4})-(\d{2,4})", fname)
        if m:
            start_yr = m.group(1)
            end_part = m.group(2)
            end_yr = end_part if len(end_part) == 4 else str(int(start_yr[:2] + end_part))
            season_str = f"{start_yr}-{end_yr}"
        else:
            m2 = re.search(r"(\d{4})", fname)
            if not m2:
                print(f"  Warning: cannot determine season from {fname}, skipping.")
                continue
            yr = int(m2.group(1))
            season_str = f"{yr}-{yr + 1}"

        df_part = _load_one_file(path, season_str)
        if not df_part.empty:
            dfs.append(df_part)

    if not dfs:
        return empty

    result = pd.concat(dfs, ignore_index=True)
    result = result.drop_duplicates(
        subset=["GAME_DATE", "HOME_TEAM_ABBREVIATION", "AWAY_TEAM_ABBREVIATION"])
    result["GAME_DATE"] = pd.to_datetime(result["GAME_DATE"])
    return result
