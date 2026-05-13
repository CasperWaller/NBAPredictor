"""Process downloaded historical odds JSON and convert to CSV format."""
import json
import pandas as pd
import os
from datetime import datetime

def convert_odds_to_csv():
    """Convert the downloaded JSON odds data to per-season CSV files."""
    json_path = 'data/raw/historical_odds/nba_archive_10Y.json'
    output_dir = 'data/raw/odds'
    
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    print(f'Loaded {len(data)} games')
    
    # Team name to abbreviation mapping
    team_map = {
        'Knicks': 'NYK', 'Celtics': 'BOS', 'Lakers': 'LAL', 'Heat': 'MIA',
        'Bulls': 'CHI', 'Thunder': 'OKC', 'Mavericks': 'DAL', 'Spurs': 'SAS',
        'Clippers': 'LAC', 'Magic': 'ORL', 'Warriors': 'GSW', 'Rockets': 'HOU',
        'Grizzlies': 'MEM', 'Bobcats': 'CHA', 'Hornets': 'CHA', 'Hawks': 'ATL',
        'Pacers': 'IND', 'Nets': 'BKN', '76ers': 'PHI', 'Suns': 'PHX',
        'Trail Blazers': 'POR', 'Blazers': 'POR', 'Kings': 'SAC', 'Jazz': 'UTA',
        'Timberwolves': 'MIN', 'Nuggets': 'DEN', 'Pistons': 'DET', 'Cavaliers': 'CLE',
        'Bucks': 'MIL', 'Raptors': 'TOR', 'Wizards': 'WAS', 'Pelicans': 'NOP',
    }
    
    rows = []
    for game in data:
        try:
            # Parse date (format: YYYYMMDD as float)
            date_str = str(int(game['date']))
            game_date = datetime.strptime(date_str, '%Y%m%d')
            
            home_team = team_map.get(game['home_team'], game['home_team'])
            away_team = team_map.get(game['away_team'], game['away_team'])
            
            # Get spreads - home_close_spread is from home team perspective
            home_spread = game.get('home_close_spread')
            home_open_spread = game.get('home_open_spread')
            over_under = game.get('close_over_under') or game.get('open_over_under')
            
            if home_team and away_team and pd.notna(home_spread):
                rows.append({
                    'GAME_DATE': game_date,
                    'HOME_TEAM_ABBREVIATION': home_team,
                    'AWAY_TEAM_ABBREVIATION': away_team,
                    'HOME_SPREAD': float(home_spread) if home_spread else None,
                    'OVER_UNDER': float(over_under) if over_under else None,
                    'HOME_OPEN_SPREAD': float(home_open_spread) if home_open_spread else None,
                })
        except Exception as e:
            continue
    
    df = pd.DataFrame(rows)
    print(f'Processed {len(df)} games with valid spreads')
    print(f'Date range: {df["GAME_DATE"].min()} to {df["GAME_DATE"].max()}')
    print(f'Sample:\n{df.head()}')
    
    # Determine season for each game (NBA season runs Oct-June)
    def get_season(d):
        if d.month >= 9:  # Oct-Dec = first year of season
            return f"{d.year}-{str(d.year+1)[2:]}"
        else:  # Jan-Aug = second year of season
            return f"{d.year-1}-{str(d.year)[2:]}"
    
    df['SEASON'] = df['GAME_DATE'].apply(get_season)
    
    # Save per-season files
    os.makedirs(output_dir, exist_ok=True)
    
    for season, season_df in df.groupby('SEASON'):
        out_path = os.path.join(output_dir, f'nba_odds_{season}.csv')
        season_df.drop(columns=['SEASON']).to_csv(out_path, index=False)
        print(f'  Saved {len(season_df)} games to {out_path}')
    
    print(f'\nTotal spread coverage: {len(df)} games across {df["SEASON"].nunique()} seasons')
    return df


if __name__ == '__main__':
    convert_odds_to_csv()
