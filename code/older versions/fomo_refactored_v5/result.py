from pathlib import Path
import pandas as pd

DATA_FOLDER = Path("data")
MONTHS = 6

def analyse_fomo_categories():

    all_results = []

    files = sorted(DATA_FOLDER.glob("*_fomo_data.csv"))

    if not files:
        print("No stock files found.")
        return

    # Find latest date across all stock files
    latest_dates = []

    for file in files:
        df = pd.read_csv(file, usecols=["Date"])
        dates = pd.to_datetime(df["Date"], errors="coerce")

        if dates.notna().any():
            latest_dates.append(dates.max())

    if not latest_dates:
        print("No valid dates found.")
        return

    end_date = max(latest_dates)
    start_date = end_date - pd.DateOffset(months=MONTHS)

    # Process all stocks
    for file in files:

        try:
            df = pd.read_csv(file)

            required = [
                "Date",
                "Close",
                "Relative_FOMO_Score",
                "Directional_Indicator"
            ]

            if not all(col in df.columns for col in required):
                continue

            df["Date"] = pd.to_datetime(
                df["Date"], errors="coerce"
            )

            df["Close"] = pd.to_numeric(
                df["Close"], errors="coerce"
            )

            df["Relative_FOMO_Score"] = pd.to_numeric(
                df["Relative_FOMO_Score"], errors="coerce"
            )

            df = df.dropna(subset=["Date"])
            df = df.sort_values("Date").drop_duplicates(
                subset=["Date"], keep="last"
            )

            # Calculate next trading day movement
            # Next trading day
            df["Next_Day_Close"] = df["Close"].shift(-1)

            df["Next_Day_Return"] = (
                (df["Next_Day_Close"] - df["Close"])
                / df["Close"]
            ) * 100

            # Fifth trading day
            df["Next_5_Day_Close"] = df["Close"].shift(-5)

            df["Next_5_Day_Return"] = (
                (df["Next_5_Day_Close"] - df["Close"])
                / df["Close"]
            ) * 100

            # Last 3 months
            df = df[
                (df["Date"] >= start_date) &
                (df["Date"] <= end_date)
            ].copy()

            # Categorise Relative FOMO
            def get_category(score):

                if pd.isna(score):
                    return None

                if 80 <= score <= 100:
                    return "+80 to +100"

                elif 50 <= score < 80:
                    return "+50 to +79"

                elif 1 <= score < 50:
                    return "+1 to +49"

                elif -100 <= score <= -80:
                    return "-80 to -100"

                elif -80 < score <= -50:
                    return "-50 to -79"

                elif -50 < score <= -1:
                    return "-1 to -49"

                return None

            df["Category"] = df[
                "Relative_FOMO_Score"
            ].apply(get_category)

            df = df[df["Category"].notna()].copy()


            if df.empty:
                continue

            df["Next_Day_UP"] = (
                df["Next_Day_Return"] > 0
            ).astype(int)

            df["Next_Day_DOWN"] = (
                df["Next_Day_Return"] < 0
            ).astype(int)

            df["Next_5_Day_UP"] = (
                df["Next_5_Day_Return"] > 0
            ).astype(int)

            df["Next_5_Day_DOWN"] = (
                df["Next_5_Day_Return"] < 0
            ).astype(int)

            all_results.append(df[[
                "Category",
                "Next_Day_Return",
                "Next_5_Day_Return"
            ]])

        except Exception as e:
            print(f"Error processing {file.name}: {e}")

    if not all_results:
        print("No matching FOMO records found.")
        return

    results = pd.concat(all_results, ignore_index=True)

    # Consolidated summary
    summary = results.groupby("Category").agg(

        Next_Day_UP=(
            "Next_Day_Return",
            lambda x: (x > 0).sum()
        ),

        Next_Day_UP_Avg_Pct=(
            "Next_Day_Return",
            lambda x: x[x > 0].mean()
        ),

        Next_Day_DOWN=(
            "Next_Day_Return",
            lambda x: (x < 0).sum()
        ),

        Next_Day_DOWN_Avg_Pct=(
            "Next_Day_Return",
            lambda x: x[x < 0].mean()
        ),

        Next_5_Day_UP=(
            "Next_5_Day_Return",
            lambda x: (x > 0).sum()
        ),

        Next_5_Day_UP_Avg_Pct=(
            "Next_5_Day_Return",
            lambda x: x[x > 0].mean()
        ),

        Next_5_Day_DOWN=(
            "Next_5_Day_Return",
            lambda x: (x < 0).sum()
        ),

        Next_5_Day_DOWN_Avg_Pct=(
            "Next_5_Day_Return",
            lambda x: x[x < 0].mean()
        )

    ).reset_index()

    # Desired category order
    category_order = [
        "+80 to +100",
        "+50 to +79",
        "+1 to +49",
        "-80 to -100",
        "-50 to -79",
        "-1 to -49"
    ]

    summary = (
        summary.set_index("Category")
        .reindex(category_order)
        .reset_index()
    )

    # Set missing counts to zero
    count_columns = [
        "Next_Day_UP",
        "Next_Day_DOWN",
        "Next_5_Day_UP",
        "Next_5_Day_DOWN"
    ]

    summary[count_columns] = (
        summary[count_columns].fillna(0).astype(int)
    )

    # Round average percentages
    avg_columns = [
        "Next_Day_UP_Avg_Pct",
        "Next_Day_DOWN_Avg_Pct",
        "Next_5_Day_UP_Avg_Pct",
        "Next_5_Day_DOWN_Avg_Pct"
    ]

    summary[avg_columns] = summary[avg_columns].round(2)

    # Save consolidated results
    output_file = DATA_FOLDER / "fomo_category_summary.csv"

    summary.to_csv(output_file, index=False)

    print("\nCONSOLIDATED FOMO ANALYSIS")
    print(f"Period: {start_date.date()} to {end_date.date()}")
    print(summary.to_string(index=False))
    print(f"\nSaved to: {output_file}")

    return summary


if __name__ == "__main__":
    analyse_fomo_categories()