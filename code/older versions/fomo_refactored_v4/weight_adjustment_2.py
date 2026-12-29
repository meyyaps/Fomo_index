import numpy as np
import pandas as pd
from config import MARKET_WEIGHTS

def adjust_market_weights(df, learning_rate=.05, horizon=5, min_weight=.05):
    """Causal updates: outcome for session t is available at session t+horizon."""
    out = df.copy()
    out['Future_5D_Return'] = out['Close'].shift(-horizon)/out['Close']-1
    factors = list(MARKET_WEIGHTS)
    weights = np.array([MARKET_WEIGHTS[k] for k in factors],dtype=float)
    history = []
    for i in range(len(out)):
        observed = i-horizon
        if observed >= 0:
            outcome = out['Future_5D_Return'].iloc[observed]
            if pd.notna(outcome) and outcome != 0:
                for j,f in enumerate(factors):
                    signal = out[f'{f}_Normalized'].iloc[observed] if f'{f}_Normalized' in out else np.nan
                    if pd.notna(signal) and signal != 0:
                        weights[j] *= (1 + learning_rate * np.sign(signal) * np.sign(outcome))
                weights = np.maximum(weights,min_weight)
                weights /= weights.sum()
        history.append(weights.copy())
    history = np.asarray(history)
    for j,f in enumerate(factors): out[f'{f}_Weight'] = history[:,j]
    return out
