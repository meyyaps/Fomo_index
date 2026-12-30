"""Consolidated next-day and five-trading-day returns by daily raw FOMO change magnitude."""
from pathlib import Path
import pandas as pd

DATA_DIR = Path('data')
MONTHS = None  # None = all history; 1, 3, 6, etc. = last calendar months
CATEGORIES = [
    'Strong Increase (+20 or more)',
    'Moderate Increase (+5 to <20)',
    'Small Increase (>0 to <5)',
    'Small Decrease (>-5 to <0)',
    'Moderate Decrease (>-20 to -5)',
    'Strong Decrease (-20 or less)',
]


def category(change):
    if pd.isna(change) or change == 0:
        return None
    if change >= 20:
        return CATEGORIES[0]
    if change >= 5:
        return CATEGORIES[1]
    if change > 0:
        return CATEGORIES[2]
    if change > -5:
        return CATEGORIES[3]
    if change > -20:
        return CATEGORIES[4]
    return CATEGORIES[5]


def evaluate():
    files = sorted(DATA_DIR.glob('*_fomo_data.csv'))
    if not files:
        print(f'No stock CSVs found in {DATA_DIR.resolve()}')
        return

    frames = []
    for path in files:
        try:
            df = pd.read_csv(path, usecols=['Date', 'Close', 'FOMO_Score'])
            df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
            df['Close'] = pd.to_numeric(df['Close'], errors='coerce')
            df['FOMO_Score'] = pd.to_numeric(df['FOMO_Score'], errors='coerce')
            df = (df.dropna(subset=['Date']).sort_values('Date')
                  .drop_duplicates(subset='Date', keep='last'))
            df['FOMO_Change'] = df['FOMO_Score'].diff()
            for n in (1, 5):
                df[f'Return_{n}D_Pct'] = (df['Close'].shift(-n) / df['Close'] - 1) * 100
            df['Ticker'] = path.name.removesuffix('_fomo_data.csv')
            frames.append(df)
        except (ValueError, KeyError) as exc:
            print(f'Skipping {path.name}: {exc}')
    if not frames:
        print('No usable data files found.')
        return

    latest = max(df['Date'].max() for df in frames)
    if MONTHS is not None:
        cutoff = latest - pd.DateOffset(months=MONTHS)
        frames = [df.loc[df['Date'].between(cutoff, latest)] for df in frames]

    data = pd.concat(frames, ignore_index=True)
    data['FOMO_Change_Category'] = data['FOMO_Change'].map(category)
    data = data.dropna(subset=['FOMO_Change_Category'])
    rows = []
    for label in CATEGORIES:
        subset = data.loc[data['FOMO_Change_Category'] == label]
        for n in (1, 5):
            r = subset[f'Return_{n}D_Pct'].dropna()
            up, down = r[r > 0], r[r < 0]
            rows.append({
                'FOMO Change Category': label,
                'Horizon': f'{n} trading day(s)',
                'FOMO Occurrences': len(subset),
                'Evaluable': len(r),
                'Price Move UP': len(up),
                'Price Move DOWN': len(down),
                'Price Unchanged': int((r == 0).sum()),
                'UP Rate %': round(len(up) / (len(up) + len(down)) * 100, 2) if len(up) + len(down) else None,
                'Avg Price Move UP %': round(up.mean(), 2) if len(up) else None,
                'Avg Price Move DOWN %': round(down.mean(), 2) if len(down) else None,
            })
    result = pd.DataFrame(rows)
    output = DATA_DIR / 'fomo_change_magnitude_summary.csv'
    result.to_csv(output, index=False)
    print(f'Analysed {len(frames)} stock files; latest data date: {latest.date()}')
    print(result.to_string(index=False))
    print(f'\nSaved: {output}')


if __name__ == '__main__':
    evaluate()
