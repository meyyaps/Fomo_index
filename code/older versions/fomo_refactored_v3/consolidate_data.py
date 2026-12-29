import pandas as pd
from config import MARKET_WEIGHTS, SOCIAL_WEIGHTS, NEWS_WEIGHTS, AI_WEIGHTS, CATEGORY_WEIGHTS

WEIGHT_GROUPS = [MARKET_WEIGHTS,SOCIAL_WEIGHTS,NEWS_WEIGHTS,AI_WEIGHTS,CATEGORY_WEIGHTS]

def align_daily_to_sessions(daily, market_index):
    """Weekend items go to next trading date; items after last close remain unassigned."""
    if daily.empty: return pd.DataFrame(index=market_index)
    idx = pd.DatetimeIndex(market_index).sort_values()
    positions = idx.searchsorted(daily.index)
    good = positions < len(idx)
    if not good.any(): return pd.DataFrame(index=market_index)
    aligned = daily.iloc[good].copy()
    aligned.index = idx[positions[good]]
    # Multiple calendar dates can map to the same trading session.
    agg = {}

    for col in aligned.columns:

        if col in ["News_Headlines", "Social_Posts"]:

            agg[col] = lambda values: [
                item
                for sublist in values
                for item in sublist
            ]

        elif col.endswith(("Volume", "Engagement")):

            agg[col] = "sum"

        else:

            agg[col] = "mean"
    return aligned.groupby(level=0).agg(agg).reindex(market_index)


def apply_default_values(df):

    df = df.copy()

    # Default numeric values
    defaults = {
        "News_Sentiment": 0.0,
        "News_Volume": 0,
        "Social_Sentiment": 0.0,
        "Social_Volume": 0,
        "Social_Engagement": 0
    }

    for col, default in defaults.items():

        if col not in df.columns:
            df[col] = default
        else:
            df[col] = df[col].fillna(default)

    # Default text columns
    for col in ["News_Headlines", "Social_Posts"]:

        if col not in df.columns:
            df[col] = pd.Series(
                [[] for _ in range(len(df))],
                index=df.index,
                dtype=object
            )
        else:
            df[col] = df[col].apply(
                lambda x: x if isinstance(x, list) else []
            )

    return df

def consolidate(df, news=None, social=None, ai=None, collection_date=None):
    out = df.copy()
    for daily in [news,social]:
        if daily is not None and not daily.empty:
            out = out.join(align_daily_to_sessions(daily,out.index),how='left')
    if ai and collection_date is not None:
        # AI score represents an aggregate snapshot, not historical daily inference.
        day = pd.Timestamp(collection_date).normalize()
        ix = out.index.searchsorted(day)
        if ix < len(out):
            for name,value in ai.items(): out.loc[out.index[ix],name] = value
    for weights in WEIGHT_GROUPS:
        for metric,weight in weights.items():
            out[f'{metric}_Weight'] = weight
    out = apply_default_values(out)
        
    return out
