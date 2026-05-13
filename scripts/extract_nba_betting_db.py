"""Extract odds from NBA-Betting SQLite database and convert to CSV."""
import sqlite3
import pandas as pd
import os

def explore_and_extract():
    db_path = 'data/raw/historical_odds/nba_betting_db/nba_betting.db'
    output_dir = 'data/raw/odds'
    
    conn = sqlite3.connect(db_path)
    
    # List tables
    tables = pd.read_sql("SELECT name FROM sqlite_master WHERE type='table'", conn)
    print('Tables:', tables['name'].tolist())
    
    # Check games table structure
    games = pd.read_sql('SELECT * FROM games LIMIT 5', conn)
    print('\nGames columns:', list(games.columns))
    
    # Check lines table structure  
    lines = pd.read_sql('SELECT * FROM lines LIMIT 5', conn)
    print('\nLines columns:', list(lines.columns))
    
    # Check date range
    date_range = pd.read_sql('SELECT MIN(game_datetime) as min_date, MAX(game_datetime) as max_date, COUNT(*) as total FROM games', conn)
    print('\nDate range:', date_range.to_dict('records')[0])
    
    # Extract spreads from games table (open_line is the spread)
    # Also join lines for current_line as closing spread
    query = '''
    SELECT 
        g.game_datetime as game_date,
        g.home_team,
        g.away_team,
        COALESCE(l.current_line, g.open_line) as home_spread_close,
        g.open_line as home_spread_open
    FROM games g
    LEFT JOIN lines l ON g.game_id = l.game_id
    WHERE g.open_line IS NOT NULL
    ORDER BY g.game_datetime
    '''
    
    df = pd.read_sql(query, conn)
    conn.close()
    
    print(f'\nExtracted {len(df)} games with spreads')
    print(f'Date range: {df["game_date"].min()} to {df["game_date"].max()}')
    
    # Debug: show unique team names
    print('\nUnique home teams:', df['home_team'].unique()[:10].tolist())
    
    # Map team names to abbreviations
    team_map = {
        'Atlanta Hawks': 'ATL', 'Boston Celtics': 'BOS', 'Brooklyn Nets': 'BKN',
        'Charlotte Hornets': 'CHA', 'Charlotte Bobcats': 'CHA',
        'Chicago Bulls': 'CHI', 'Cleveland Cavaliers': 'CLE',
        'Dallas Mavericks': 'DAL', 'Denver Nuggets': 'DEN', 'Detroit Pistons': 'DET',
        'Golden State Warriors': 'GSW', 'Houston Rockets': 'HOU',
        'Indiana Pacers': 'IND', 'LA Clippers': 'LAC', 'Los Angeles Clippers': 'LAC',
        'LA Lakers': 'LAL', 'Los Angeles Lakers': 'LAL',
        'Memphis Grizzlies': 'MEM', 'Miami Heat': 'MIA', 'Milwaukee Bucks': 'MIL',
        'Minnesota Timberwolves': 'MIN', 'New Orleans Pelicans': 'NOP',
        'New Orleans Hornets': 'NOP', 'New York Knicks': 'NYK',
        'Oklahoma City Thunder': 'OKC', 'Orlando Magic': 'ORL',
        'Philadelphia 76ers': 'PHI', 'Phoenix Suns': 'PHX',
        'Portland Trail Blazers': 'POR', 'Sacramento Kings': 'SAC',
        'San Antonio Spurs': 'SAS', 'Toronto Raptors': 'TOR',
        'Utah Jazz': 'UTA', 'Washington Wizards': 'WAS',
        'New Jersey Nets': 'BKN', 'Seattle SuperSonics': 'OKC',
        'Vancouver Grizzlies': 'MEM',
    }
    
    # Database already uses abbreviations - just copy directly
    df['HOME_TEAM_ABBREVIATION'] = df['home_team']
    df['AWAY_TEAM_ABBREVIATION'] = df['away_team']
    df['GAME_DATE'] = pd.to_datetime(df['game_date'], format='mixed')
    df['HOME_SPREAD'] = df['home_spread_close']
    df['OVER_UNDER'] = pd.NA  # Not available in this database
    df['HOME_OPEN_SPREAD'] = df['home_spread_open']
    
    # Debug: check mapping
    print(f'Mapped home teams: {df["HOME_TEAM_ABBREVIATION"].notna().sum()} / {len(df)}')
    unmapped = df[df['HOME_TEAM_ABBREVIATION'].isna()]['home_team'].unique()[:10]
    print(f'Unmapped teams: {unmapped.tolist()}')
    
    # Filter to valid rows with team mappings
    df = df.dropna(subset=['HOME_TEAM_ABBREVIATION', 'AWAY_TEAM_ABBREVIATION'])
    print(f'After filtering: {len(df)} games')
    
    # Calculate season
    def get_season(d):
        if d.month >= 9:
            return f"{d.year}-{str(d.year+1)[2:]}"
        else:
            return f"{d.year-1}-{str(d.year)[2:]}"
    
    df['SEASON'] = df['GAME_DATE'].apply(get_season)
    
    # Save per-season CSVs for seasons we're missing (2023-24, 2024-25)
    target_seasons = ['2023-24', '2024-25', '2025-26']
    
    for season in target_seasons:
        season_df = df[df['SEASON'] == season].copy()
        if len(season_df) > 0:
            out_cols = ['GAME_DATE', 'HOME_TEAM_ABBREVIATION', 'AWAY_TEAM_ABBREVIATION',
                       'HOME_SPREAD', 'OVER_UNDER', 'HOME_OPEN_SPREAD']
            out_path = os.path.join(output_dir, f'nba_odds_{season}.csv')
            season_df[out_cols].to_csv(out_path, index=False)
            print(f'Saved {len(season_df)} games to {out_path}')
        else:
            print(f'No data for {season}')
    
    # Summary by season
    print('\nGames per season:')
    print(df.groupby('SEASON').size().tail(10))


if __name__ == '__main__':
    explore_and_extract()
