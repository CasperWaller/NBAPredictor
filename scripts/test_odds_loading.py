"""Test that odds loading works correctly."""
from src.odds import load_odds

def main():
    odds_df = load_odds()
    print(f'Loaded {len(odds_df)} odds records')
    print(f'Date range: {odds_df["GAME_DATE"].min()} to {odds_df["GAME_DATE"].max()}')
    print(f'Columns: {list(odds_df.columns)}')
    print('NaN counts:')
    for col in ['HOME_SPREAD', 'OVER_UNDER', 'HOME_OPEN_SPREAD']:
        if col in odds_df.columns:
            nan_pct = 100 * odds_df[col].isna().mean()
            print(f'  {col}: {odds_df[col].isna().sum()} / {len(odds_df)} ({nan_pct:.1f}%)')
    print(f'\nSample:\n{odds_df.head()}')

if __name__ == '__main__':
    main()
