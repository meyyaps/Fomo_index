from pathlib import Path
import pandas as pd


def parse_dates(series):
    def parse(value):
        value = str(value).strip()
        for fmt in ('%Y-%m-%d', '%d-%m-%Y', '%Y-%m-%d %H:%M:%S'):
            try: return pd.Timestamp.strptime(value, fmt)
            except (ValueError, TypeError, NotImplementedError):
                try: return pd.to_datetime(value, format=fmt, errors='raise')
                except (ValueError, TypeError): pass
        raise ValueError(f'Unrecognised date format: {value!r}')
    return pd.DatetimeIndex([parse(x) for x in series]).normalize()


def load_existing_data(ticker, output_dir='data'):
    path = Path(output_dir) / f'{ticker}_fomo_data.csv'
    if not path.exists(): return pd.DataFrame(), None
    df = pd.read_csv(path)
    if 'Date' not in df: raise ValueError(f'{path}: missing Date column')
    df['Date'] = parse_dates(df['Date'])
    df = df.set_index('Date').sort_index()
    if df.index.has_duplicates: raise ValueError(f'{path}: duplicate parsed dates; inspect original CSV')
    return df, (df.index.max() if not df.empty else None)


def get_new_records(df, last_date):
    if last_date is None: return df.copy()
    return df.loc[df.index > pd.Timestamp(last_date)].copy()


def merge_existing_data(existing_df, new_df):
    if existing_df.empty: return new_df.sort_index().copy()
    if new_df.empty: return existing_df.sort_index().copy()
    if existing_df.index.intersection(new_df.index).size:
        raise ValueError('Overlapping dates: refusing to overwrite historical rows')
    return pd.concat([existing_df, new_df]).sort_index()


def assert_no_missing_sessions(existing_df, downloaded_df):
    if existing_df.empty: return
    # Compare only the downloaded historical window; never silently backfill or delete.
    missing = downloaded_df.index[downloaded_df.index <= existing_df.index.max()].difference(existing_df.index)
    if len(missing):
        raise ValueError(f'{len(missing)} missing historical trading dates, first {missing[:8].tolist()}. '
                         'Restore a complete historical CSV before incremental scoring.')
