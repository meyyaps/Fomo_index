# FOMO Index modular prototype

## Setup
1. Rotate any previously exposed API keys. Copy `.env.example` to `.env` and fill in credentials. Bluesky should use an app password.
2. `pip install -r requirements.txt`
3. `python main.py`
4. `streamlit run dashboard.py`

All output files are saved under `data/`. Missing credentials skip their corresponding source; a complete FOMO score requires all categories. The dashboard still shows available market and component indicators.

## Important methodological limitations
- NewsAPI and Bluesky searches return limited recent results; this is **not** a historical two-year news/social dataset.
- The Groq AI score is one snapshot per source per stock, stamped at collection time. It is not a daily historical score.
- Weekend news/social records are assigned to the next available trading date, but precise intraday market-close alignment is not implemented. Do not interpret same-day results as tradable backtests.
- Volume and engagement are sampled from at most 100 recent posts, not exhaustive platform counts.
- Factor normalization uses past observations. Weights are updated only after the five-session forward outcome is observable. Weight adaptation is a rule-based experimental heuristic, not proven predictive optimization.
- Market volatility and attention intensity are not inherently bullish; the score is an experimental composite, not an investment recommendation.
- Missing values remain NaN, and complete category and FOMO scores require every input. A sparse news/social history will generally prevent a complete FOMO score.
- Initial market weights sum to one; adaptive weights are renormalized at each step.
