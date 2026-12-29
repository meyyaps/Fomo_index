import pandas as pd
import numpy as np


def calculate_relative_fomo(all_data):

    # Combine FOMO scores from all stocks
    fomo_df = pd.DataFrame({
        ticker: df["FOMO_Score"]
        for ticker, df in all_data.items()
    })

    # Find maximum absolute FOMO score for each date
    max_abs = fomo_df.abs().max(axis=1)

    # Avoid division by zero
    max_abs = max_abs.replace(0, np.nan)

    # Normalise between -100 and +100
    relative_scores = (
        fomo_df.div(max_abs, axis=0) * 100
    ).fillna(0)

    # Calculate stock rankings
    fomo_ranks = fomo_df.rank(
        axis=1,
        ascending=False,
        method="min"
    )

    # Count stocks available for comparison
    stock_count = fomo_df.notna().sum(axis=1)

    # Store results in individual DataFrames
    for ticker, df in all_data.items():

        df["Relative_FOMO_Score"] = (
            relative_scores[ticker]
        )

        df["FOMO_Rank"] = (
            fomo_ranks[ticker].astype("Int64")
        )

        df["FOMO_Stock_Count"] = stock_count

    return all_data