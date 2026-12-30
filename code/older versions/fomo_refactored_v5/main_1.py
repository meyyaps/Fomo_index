import os
from pathlib import Path
from dotenv import load_dotenv

from config import STOCKS

from data_collection import (
    market_data,
    news_articles,
    bluesky_posts,
    news_daily,
    social_daily
)

from market_indicators import add_market_indicators
from ai_indicators import calculate_ai_indicators
from consolidate_data import consolidate
from scoring_engine import normalize_factors, calculate_scores
from weight_adjustment import adjust_market_weights
from relative_fomo import calculate_relative_fomo

from incremental_data import (
    load_existing_data,
    get_new_records,
    merge_existing_data
)

from directional_indicator import (
    calculate_directional_indicator,
    calculate_directional_fomo
)


load_dotenv()


def run():

    from newsapi import NewsApiClient
    from atproto import Client
    from groq import Groq

    # Initialise API clients
    news_api = (
        NewsApiClient(api_key=os.environ["NEWS_API_KEY"])
        if os.getenv("NEWS_API_KEY")
        else None
    )

    social_client = None

    if (
        os.getenv("BLUESKY_HANDLE")
        and os.getenv("BLUESKY_APP_PASSWORD")
    ):
        social_client = Client()

        social_client.login(
            os.environ["BLUESKY_HANDLE"],
            os.environ["BLUESKY_APP_PASSWORD"]
        )

    ai_client = (
        Groq(api_key=os.environ["GROQ_API_KEY"])
        if os.getenv("GROQ_API_KEY")
        else None
    )

    # Collect market data
    collected = market_data()

    output = Path("data")
    output.mkdir(exist_ok=True)

    all_data = {}

    # Process each stock
    for ticker, name in STOCKS.items():

        if ticker not in collected:
            continue

        print(f"\nProcessing {ticker} - {name}")

        # ---------------------------------
        # 1. Load existing historical data
        # ---------------------------------

        existing_df, last_date = load_existing_data(ticker)

        # ---------------------------------
        # 2. Identify new trading dates
        # ---------------------------------

        new_market_df = get_new_records(
            collected[ticker],
            last_date
        )

        if new_market_df.empty:

            print(f"{ticker}: No new trading dates")

            all_data[ticker] = existing_df
            continue

        print(
            f"{ticker}: {len(new_market_df)} "
            "new trading dates found"
        )

        # ---------------------------------
        # 3. Calculate market indicators
        # ---------------------------------

        # Use full market history for rolling calculations
        market_df = add_market_indicators(
            collected[ticker]
        )

        # Retain only new dates
        new_df = get_new_records(
            market_df,
            last_date
        )

        # ---------------------------------
        # 4. Collect news and social data
        # ---------------------------------

        articles = []
        posts = []

        if news_api:

            try:
                articles = news_articles(
                    name,
                    news_api
                )

            except Exception as exc:
                print(f"News unavailable {ticker}: {exc}")

        if social_client:

            try:
                posts = bluesky_posts(
                    name,
                    social_client
                )

            except Exception as exc:
                print(f"Bluesky unavailable {ticker}: {exc}")

        # ---------------------------------
        # 5. Consolidate new data
        # ---------------------------------

        new_df = consolidate(
            new_df,
            news_daily(articles),
            social_daily(posts)
        )

        # ---------------------------------
        # 6. Calculate AI for new dates only
        # ---------------------------------

        new_df = calculate_ai_indicators(
            new_df,
            ai_client
        )

        # ---------------------------------
        # 7. Merge historical and new data
        # ---------------------------------

        combined_df = merge_existing_data(
            existing_df,
            new_df
        )

        # ---------------------------------
        # 8. Calculate normalised indicators
        # ---------------------------------

        combined_df = normalize_factors(
            combined_df
        )

        # ---------------------------------
        # 9. Adjust market weights
        # ---------------------------------

        # Temporary: recalculates weight history internally.
        # Must be replaced with stateful incremental adjustment.
        combined_df = adjust_market_weights(
            combined_df
        )

        # ---------------------------------
        # 10. Calculate FOMO scores
        # ---------------------------------

        combined_df = calculate_scores(
            combined_df
        )

        # Calculate directional indicator
        combined_df = calculate_directional_indicator(
            combined_df
        )

        # Calculate directional FOMO
        combined_df = calculate_directional_fomo(
            combined_df
        )

        # ---------------------------------
        # 11. Preserve historical results
        # ---------------------------------

        new_calculated_df = get_new_records(
            combined_df,
            last_date
        )

        df = merge_existing_data(
            existing_df,
            new_calculated_df
        )

        all_data[ticker] = df

        print(
            f"{ticker}: {len(df)} total records"
        )

    # ---------------------------------
    # 12. Calculate relative FOMO
    # ---------------------------------

    if all_data:

        all_data = calculate_relative_fomo(
            all_data
        )

    # ---------------------------------
    # 13. Save all stock DataFrames
    # ---------------------------------

    for ticker, df in all_data.items():

        file_path = output / f"{ticker}_fomo_data.csv"

        df.to_csv(file_path)

        print(f"Saved {ticker}")

    return all_data


if __name__ == "__main__":
    run()