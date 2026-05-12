import glob
import os
import numpy as np
import pandas as pd

RAPTOR_DIR = os.path.join("data", "raw", "raptor")

RAPTOR_URLS = [
    ("historical", "https://raw.githubusercontent.com/fivethirtyeight/data/master/nba-raptor/historical_RAPTOR_by_player.csv"),
    ("modern",     "https://raw.githubusercontent.com/fivethirtyeight/data/master/nba-raptor/modern_RAPTOR_by_player.csv"),
]


def fetch_raptor() -> None:
    """Download FiveThirtyEight RAPTOR CSVs to data/raw/raptor/. Run once before preprocessing."""
    import requests
    os.makedirs(RAPTOR_DIR, exist_ok=True)
    for name, url in RAPTOR_URLS:
        out_path = os.path.join(RAPTOR_DIR, f"raptor_{name}.csv")
        if os.path.exists(out_path):
            print(f"  {name}: already cached")
            continue
        print(f"  Fetching RAPTOR ({name})...", end=" ", flush=True)
        try:
            resp = requests.get(url, timeout=60)
            resp.raise_for_status()
            with open(out_path, "wb") as f:
                f.write(resp.content)
            df = pd.read_csv(out_path)
            print(f"saved ({len(df)} rows)")
        except Exception as e:
            print(f"FAILED: {e}")
            print(f"  Manually download from: https://github.com/fivethirtyeight/data/tree/master/nba-raptor")
    print("Done.")


def load_raptor() -> pd.DataFrame:
    """Load cached RAPTOR CSVs.

    Returns DataFrame with columns:
        player_name (str)   — lowercased, stripped; use for name-based join
        season      (int)   — ending year, e.g. 2022 for the 2021-22 season
        raptor_total (float)

    Note: FiveThirtyEight uses Basketball-Reference IDs (not nba_api integer IDs),
    so we join on normalised player name. Traded players who appear multiple times
    in one season are averaged across stints.
    """
    files = glob.glob(os.path.join(RAPTOR_DIR, "raptor_*.csv"))
    empty = pd.DataFrame(columns=["player_name", "season", "raptor_total"])
    if not files:
        return empty

    dfs = []
    for path in files:
        try:
            df = pd.read_csv(path)
            dfs.append(df)
        except Exception as e:
            print(f"  Warning: could not read {path}: {e}")

    if not dfs:
        return empty

    combined = pd.concat(dfs, ignore_index=True)

    if "season_type" in combined.columns:
        combined = combined[combined["season_type"] == "RS"]

    required = {"player_name", "season", "raptor_total"}
    if not required.issubset(combined.columns):
        print(f"  Warning: unexpected RAPTOR columns: {list(combined.columns[:12])}")
        return empty

    combined = combined[["player_name", "season", "raptor_total"]].dropna(subset=["raptor_total"]).copy()
    combined["player_name"] = combined["player_name"].str.lower().str.strip()
    combined["season"] = combined["season"].astype(int)
    combined["raptor_total"] = combined["raptor_total"].astype(float)

    # Average across stints for traded players (multiple rows per player-season)
    result = (combined.groupby(["player_name", "season"], as_index=False)["raptor_total"]
              .mean())
    return result.reset_index(drop=True)
