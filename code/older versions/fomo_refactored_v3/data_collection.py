import pandas as pd
import yfinance as yf
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from config import STOCKS

analyzer = SentimentIntensityAnalyzer()

def market_data(stocks=STOCKS, period='3y'):
    result = {}
    for ticker in stocks:
        try:
            df = yf.download(ticker, period=period, interval='1d', auto_adjust=False, progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df.index = pd.to_datetime(df.index, utc=True).tz_localize(None).normalize()
            df.index.name = 'Date'
            df = df.sort_index().loc[lambda x: ~x.index.duplicated(keep='last')]
            if df.empty or not {'Close','Volume'}.issubset(df.columns):
                raise ValueError('No usable price data')
            result[ticker] = df
        except Exception as exc:
            print(f'Market collection failed {ticker}: {exc}')
    return result

def news_articles(company, api):
    response = api.get_everything(q=f'"{company}"', language='en', sort_by='publishedAt', page_size=100)
    return response.get('articles', [])

def bluesky_posts(company, client):
    response = client.app.bsky.feed.search_posts({'q': company, 'sort': 'latest', 'limit': 100})
    return [{'Date':p.record.created_at, 'Text':p.record.text or '',
             'Likes':p.like_count or 0, 'Reposts':p.repost_count or 0} for p in response.posts]

def dates(values):
    return pd.to_datetime(values, format='ISO8601', utc=True, errors='coerce').dt.tz_localize(None).dt.normalize()

def news_daily(articles):

    df = pd.DataFrame(articles)

    if df.empty:
        return pd.DataFrame()

    df["Date"] = dates(df["publishedAt"])

    df = df.dropna(subset=["Date", "title"]).copy()

    if df.empty:
        return pd.DataFrame()

    df["sentiment"] = df["title"].apply(
        lambda x: analyzer.polarity_scores(str(x))["compound"]
    )

    return df.groupby("Date").agg(
        News_Headlines=("title", list),
        News_Sentiment=("sentiment", "mean"),
        News_Volume=("title", "size")
    )

def social_daily(posts):

    df = pd.DataFrame(posts)

    if df.empty:
        return pd.DataFrame()

    df["Date"] = dates(df["Date"])

    df = df.dropna(subset=["Date"]).copy()

    if df.empty:
        return pd.DataFrame()

    df["sentiment"] = df["Text"].fillna("").apply(
        lambda x: analyzer.polarity_scores(str(x))["compound"]
    )

    df["engagement"] = (
        pd.to_numeric(df["Likes"], errors="coerce").fillna(0)
        +
        pd.to_numeric(df["Reposts"], errors="coerce").fillna(0)
    )

    return df.groupby("Date").agg(
        Social_Posts=("Text", list),
        Social_Sentiment=("sentiment", "mean"),
        Social_Volume=("Text", "size"),
        Social_Engagement=("engagement", "sum")
    )