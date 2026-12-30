"""Consolidated evaluation of daily changes in raw FOMO_Score versus future closing prices."""
from pathlib import Path
import pandas as pd

DATA_DIR = Path('data')
# Set to 1, 3, 6 etc. for recent calendar months, or None for all available history.
MONTHS = 6


def evaluate():
    files = sorted(DATA_DIR.glob('*_fomo_data.csv'))
    if not files:
        print(f'No *_fomo_data.csv files found in {DATA_DIR.resolve()}')
        return

    frames = []
    for path in files:
        try:
            df = pd.read_csv(path, usecols=['Date', 'Close', 'FOMO_Score'])
            df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
            df['Close'] = pd.to_numeric(df['Close'], errors='coerce')
            df['FOMO_Score'] = pd.to_numeric(df['FOMO_Score'], errors='coerce')
            df = df.dropna(subset=['Date']).sort_values('Date').drop_duplicates('Date', keep='last')
            # Compute changes BEFORE filtering to preserve prior-day and forward-day relationships.
            df['FOMO_Change'] = df['FOMO_Score'].diff()
            for horizon in (1, 5):
                df[f'Return_{horizon}D_Pct'] = (df['Close'].shift(-horizon) / df['Close'] - 1) * 100
            df['Ticker'] = path.name.removesuffix('_fomo_data.csv')
            frames.append(df)
        except (ValueError, KeyError) as exc:
            print(f'Skipping {path.name}: {exc}')

    if not frames:
        print('No usable files.')
        return

    latest = max(frame['Date'].max() for frame in frames)
    if MONTHS is not None:
        start = latest - pd.DateOffset(months=MONTHS)
        frames = [frame.loc[frame['Date'].between(start, latest)] for frame in frames]
    data = pd.concat(frames, ignore_index=True)
    data = data.loc[data['FOMO_Change'].notna() & data['FOMO_Change'].ne(0)].copy()
    data['FOMO_Direction'] = data['FOMO_Change'].map(lambda x: 'FOMO UP' if x > 0 else 'FOMO DOWN')

    rows = []
    for direction in ('FOMO UP', 'FOMO DOWN'):
        subset = data[data['FOMO_Direction'] == direction]
        for horizon in (1, 5):
            r = subset[f'Return_{horizon}D_Pct'].dropna()
            up, down = r[r > 0], r[r < 0]
            rows.append({
                'FOMO Direction': direction,
                'Horizon': f'{horizon} trading day(s)',
                'FOMO Occurrences': len(subset),
                'Evaluable': len(r),
                'Price Move UP': len(up),
                'Price Move DOWN': len(down),
                'Price Unchanged': int((r == 0).sum()),
                'Avg Price Move UP %': round(up.mean(), 2) if len(up) else None,
                'Avg Price Move DOWN %': round(down.mean(), 2) if len(down) else None,
            })
    result = pd.DataFrame(rows)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    output = DATA_DIR / 'fomo_change_forward_returns_summary.csv'
    result.to_csv(output, index=False)
    print(f'Analysed {len(frames)} stock files; latest data: {latest.date()}')
    print(result.to_string(index=False))
    print(f'\nSaved: {output}')


if __name__ == '__main__':
    evaluate()
