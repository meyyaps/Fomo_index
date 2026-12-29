import os
import time
from pathlib import Path
from shutil import copy2
from dotenv import load_dotenv
from config import STOCKS, WEIGHT_ADJUSTMENT_CONFIG
from data_collection import market_data, news_articles, bluesky_posts, news_daily, social_daily
from market_indicators import add_market_indicators
from ai_indicators import calculate_ai_indicators
from consolidate_data import consolidate
from scoring_engine import normalize_factors, calculate_scores
from weight_adjustment import adjust_all_weights
from relative_fomo import calculate_relative_fomo
from incremental_data import load_existing_data, get_new_records, merge_existing_data, assert_no_missing_sessions
from directional_indicator import calculate_directional_indicator, calculate_directional_fomo

load_dotenv()


def run():
    from newsapi import NewsApiClient
    from atproto import Client
    from groq import Groq

    news_api = NewsApiClient(api_key=os.environ['NEWS_API_KEY']) if os.getenv('NEWS_API_KEY') else None
    social_client = None
    if os.getenv('BLUESKY_HANDLE') and os.getenv('BLUESKY_APP_PASSWORD'):
        for attempt in range(3):
            try:
                candidate = Client()
                candidate.login(os.environ['BLUESKY_HANDLE'], os.environ['BLUESKY_APP_PASSWORD'])
                social_client = candidate
                break
            except Exception as exc:
                print(f'Bluesky login attempt {attempt+1}/3 failed: {exc}')
                if attempt < 2: time.sleep(5)
    ai_client = Groq(api_key=os.environ['GROQ_API_KEY']) if os.getenv('GROQ_API_KEY') else None
    output = Path(__file__).resolve().parent / 'data'
    output.mkdir(exist_ok=True)
    collected = market_data()
    all_data = {}
    for ticker, name in STOCKS.items():
        if ticker not in collected:
            print(f'Skipping {ticker}: no market data')
            # Do not silently drop an existing stock from the ranking universe.
            saved, _ = load_existing_data(ticker, output)
            if not saved.empty: all_data[ticker] = saved
            continue
        existing, last_date = load_existing_data(ticker, output)
        market = collected[ticker]
        assert_no_missing_sessions(existing, market)
        fresh = get_new_records(market, last_date)
        if fresh.empty:
            print(f'{ticker}: no new sessions')
            if not existing.empty: all_data[ticker] = existing
            continue
        print(f'{ticker}: {len(fresh)} new sessions')
        market_indicators = add_market_indicators(market)
        new_df = get_new_records(market_indicators, last_date)
        articles, posts = [], []
        if news_api:
            try: articles = news_articles(name, news_api)
            except Exception as exc: print(f'{ticker} news unavailable: {exc}')
        if social_client:
            try: posts = bluesky_posts(name, social_client)
            except Exception as exc: print(f'{ticker} social unavailable: {exc}')
        new_df = consolidate(new_df, news_daily(articles), social_daily(posts))
        new_df = calculate_ai_indicators(new_df, ai_client)
        combined = merge_existing_data(existing, new_df)
        combined = normalize_factors(combined)
        # Build category scores once for historical evidence; saved rows are restored below.
        combined = calculate_scores(combined)
        if not existing.empty:
            for col in existing.columns:
                combined.loc[existing.index, col] = existing[col].to_numpy()
        combined = adjust_all_weights(combined, last_date=last_date)
        combined = calculate_scores(combined)
        combined = calculate_directional_indicator(combined)
        combined = calculate_directional_fomo(combined)
        calculated_new = get_new_records(combined, last_date)
        final = merge_existing_data(existing, calculated_new)
        # Update ONLY evaluation fields on historical rows.
        h = WEIGHT_ADJUSTMENT_CONFIG['horizon']
        close = final['Close']
        future = close.shift(-h).div(close).sub(1)
        final['Future_5D_Return'] = future
        final['Evaluation_Status'] = future.notna().map({True:'Completed', False:'Pending'})
        all_data[ticker] = final
    if all_data:
        calculate_relative_fomo(all_data)
    for ticker, df in all_data.items():
        path = output / f'{ticker}_fomo_data.csv'
        if path.exists(): copy2(path, path.with_suffix('.csv.bak'))
        df.to_csv(path, date_format='%Y-%m-%d')
        print(f'Saved {ticker}: {len(df)} sessions')
    return all_data


if __name__ == '__main__':
    run()
