import json
import re
import ast
import numpy as np
import pandas as pd

from config import GROQ_MODEL


def parse_text_column(value):
    """
    Convert stored headlines/posts into a Python list.
    Handles both in-memory lists and lists reloaded from CSV.
    """

    if isinstance(value, list):
        return [str(x) for x in value if x]

    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (json.JSONDecodeError, ValueError):
            try:
                parsed = ast.literal_eval(value)
            except (ValueError, SyntaxError):
                parsed = [value]

        if isinstance(parsed, list):
            return [str(x) for x in parsed if x]

        return [str(parsed)] if parsed else []

    return []


def calculate_ai_score(client, texts):
    """
    Send all collected text to Groq in one request.
    Returns a FOMO score between 0 and 1.
    """

    texts = [str(t).strip() for t in texts if str(t).strip()]

    if not texts:
        return 0.0

    combined_text = "\n".join(texts)[:10000]

    prompt = f"""
    Analyse the following stock-related news headlines
    or social media posts.

    Evaluate directional investor FOMO.

    Consider:

    Bullish FOMO:
    - Urgency to buy
    - Fear of missing a price increase
    - Speculative buying
    - Herd-driven buying behaviour

    Bearish FOMO:
    - Urgency to sell
    - Fear of further price declines
    - Panic selling
    - Herd-driven selling behaviour

    Return ONLY valid JSON:

    {{"score": 0.0}}

    Scoring:
    -1.0 = Extremely strong bearish pressure
    -0.5 = Moderate bearish pressure
    0.0 = Neutral or no clear directional pressure
    +0.5 = Moderate bullish FOMO
    +1.0 = Extremely strong bullish FOMO

    Content:
    {combined_text}
    """

    try:
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "user", "content": prompt}
            ],
            temperature=0,
            max_completion_tokens=300
        )

        raw = response.choices[0].message.content or ""

        match = re.search(
            r'\{[^{}]*"score"\s*:\s*[-+]?\d*\.?\d+[^{}]*\}',
            raw,
            re.S
        )

        if not match:
            print("Invalid Groq response. Defaulting AI score to 0.")
            return 0.0

        score = float(json.loads(match.group(0))["score"])

        return float(np.clip(score, -1, 1)) if np.isfinite(score) else 0.0

    except Exception as e:
        print(f"Groq AI scoring failed: {e}")
        print("Defaulting AI score to 0.")
        return 0.0


def calculate_ai_indicators(df, client):

    df = df.copy()

    sources = {
        "News_Headlines": "News_AI_Score",
        "Social_Posts": "Bluesky_AI_Score"
    }

    for text_column, score_column in sources.items():

        # Default score and status for every date
        df[score_column] = 0.0
        df[f"{score_column}_Status"] = "No_Data"

        if text_column not in df.columns:
            continue

        for date in df.index:

            texts = parse_text_column(
                df.at[date, text_column]
            )

            if not texts:
                continue

            if client is None:
                df.at[date, f"{score_column}_Status"] = "API_Unavailable"
                continue

            try:
                score = calculate_ai_score(client, texts)

                if not np.isfinite(score):
                    raise ValueError("Invalid AI score")

                df.at[date, score_column] = score
                df.at[date, f"{score_column}_Status"] = "Success"

            except Exception as e:

                print(f"AI scoring failed for {date}: {e}")

                df.at[date, score_column] = 0.0
                df.at[date, f"{score_column}_Status"] = "API_Failed"

    return df