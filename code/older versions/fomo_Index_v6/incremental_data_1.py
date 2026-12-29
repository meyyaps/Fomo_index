from pathlib import Path
import pandas as pd


def load_existing_data(ticker, output_dir="data"):

    file_path = Path(output_dir) / f"{ticker}_fomo_data.csv"

    if not file_path.exists():
        return pd.DataFrame(), None

    df = pd.read_csv(file_path)

    # Handle mixed date formats
    def parse_date(value):

        value = str(value).strip()

        for fmt in ["%Y-%m-%d", "%d-%m-%Y"]:

            try:
                return pd.to_datetime(value, format=fmt)
            except ValueError:
                continue

        raise ValueError(f"Unrecognised date format: {value}")

    df["Date"] = df["Date"].apply(parse_date)

    # Set datetime index
    df = df.set_index("Date")

    # Sort chronologically
    df = df.sort_index()

    # Check for duplicate dates
    if df.index.has_duplicates:
        raise ValueError(
            f"{ticker}: Duplicate dates detected after parsing. "
            "Check the original CSV before continuing."
        )

    if df.empty:
        return df, None

    last_date = df.index.max()

    print(f"{ticker}: Existing data found")
    print(f"Total historical records: {len(df)}")
    print(f"Last processed date: {last_date.date()}")

    return df, last_date


def get_new_records(df, last_date):

    if last_date is None:
        return df.copy()

    return df.loc[df.index > last_date].copy()


def merge_existing_data(existing_df, new_df):

    if existing_df.empty:
        return new_df.copy()

    if new_df.empty:
        return existing_df.copy()

    combined = pd.concat(
        [existing_df, new_df],
        axis=0
    )

    combined = combined[
        ~combined.index.duplicated(keep="first")
    ]

    return combined.sort_index()