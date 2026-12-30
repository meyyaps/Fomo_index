import numpy as np
import pandas as pd
from config import MARKET_WEIGHTS, SOCIAL_WEIGHTS, NEWS_WEIGHTS, AI_WEIGHTS, CATEGORY_WEIGHTS

GROUPS = [(MARKET_WEIGHTS,'Market_Score'),(SOCIAL_WEIGHTS,'Daily_Social_Score'),
          (NEWS_WEIGHTS,'News_Score'),(AI_WEIGHTS,'AI_FOMO_Score')]

def normalize_factors(df):
    out = df.copy()
    # Rolling past-only empirical percentile, avoiding future distribution leakage.
    for factor in MARKET_WEIGHTS:
        if factor not in out: continue
        s = pd.to_numeric(out[factor],errors='coerce')
        if factor == 'RelVolume': s = s - 1
        elif factor == 'HighProximity': s = s - 0.9
        elif factor == 'Volatility':
            # Volatility is non-directional: keep its contribution as intensity only.
            s = s - s.shift(1).rolling(20,min_periods=10).median()
        baseline = s.shift(1).rolling(60,min_periods=20)
        scale = baseline.std().replace(0,np.nan)
        out[f'{factor}_Normalized'] = (s.div(scale * 2)).clip(-1,1)
    for factor in SOCIAL_WEIGHTS:

        if factor not in out:
            continue

        s = pd.to_numeric(
            out[factor],
            errors="coerce"
        )

        if factor == "Social_Sentiment":

            out[f"{factor}_Normalized"] = s.clip(-1, 1)

        else:

            # Average of previous available observations
            avg = (
                s.shift(1)
                .rolling(20, min_periods=1)
                .mean()
                .replace(0, np.nan)
            )

            out[f"{factor}_Normalized"] = (
                (s / avg) - 1
            ).clip(-1, 1)
    if 'News_Sentiment' in out: out['News_Sentiment_Normalized'] = out['News_Sentiment'].clip(-1,1)
    if 'News_Volume' in out:
        s = out['News_Volume']; avg = s.shift(1).rolling(20,min_periods=5).mean().replace(0,np.nan)
        out['News_Volume_Normalized'] = (s.div(avg).sub(1)).clip(-1,1)
    for factor in AI_WEIGHTS:
        if factor in out:

            out[f"{factor}_Normalized"] = (
                pd.to_numeric(
                    out[factor],
                    errors="coerce"
                )
                .clip(-1, 1)
                .fillna(0.0)
            )

    # Default values for missing normalised indicators
    normalized_defaults = [
        "Social_Sentiment_Normalized",
        "Social_Volume_Normalized",
        "Social_Engagement_Normalized",
        "News_Sentiment_Normalized",
        "News_Volume_Normalized"
    ]

    for col in normalized_defaults:

        if col not in out.columns:
            out[col] = 0.0
            out[f"{col}_Valid"] = False
        else:
            out[f"{col}_Valid"] = out[col].notna()
            out[col] = out[col].fillna(0.0)    
    return out

def calculate_scores(df):
    out = df.copy()
    for weights, target in GROUPS:
        pieces = []
        for factor in weights:
            col = f'{factor}_Normalized'
            if col not in out: out[col] = np.nan
            weight = f'{factor}_Weight'
            if weight not in out: out[weight] = weights[factor]
            out[f'{factor}_Score'] = out[col] * out[weight]
            pieces.append(f'{factor}_Score')
        # No partial category score: avoids comparing scores with different coverage.
        out[target] = out[pieces].sum(axis=1,min_count=len(pieces))
    for category in CATEGORY_WEIGHTS:
        if f'{category}_Weight' not in out: out[f'{category}_Weight'] = CATEGORY_WEIGHTS[category]
        out[f'{category}_Contribution'] = out[category] * out[f'{category}_Weight']
    cols = [f'{x}_Contribution' for x in CATEGORY_WEIGHTS]
    out['FOMO_Score'] = (100*out[cols].sum(axis=1,min_count=len(cols)))
    return out
