import pandas as pd


def calculate_relative_fomo(all_data):

    # Combine FOMO scores from all stocks
    fomo_df = pd.DataFrame({
        ticker: df["FOMO_Score"]
        for ticker, df in all_data.items()
    })

    # Calculate relative FOMO percentile
    relative_scores = (
        fomo_df.rank(
            axis=1,
            method="average",
            pct=True
        ) * 100
    )

    # Rank stocks: highest FOMO = Rank 1
    fomo_ranks = fomo_df.rank(
        axis=1,
        ascending=False,
        method="min"
    )

    # Store results in each stock DataFrame
    for ticker, df in all_data.items():

        df["Relative_FOMO_Score"] = relative_scores[ticker]

        df["FOMO_Rank"] = fomo_ranks[ticker].astype("Int64")

    return all_data