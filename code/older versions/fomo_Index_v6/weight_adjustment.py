"""Causal incremental adaptive weighting for all five FOMO weight groups.

Weight at session t is determined only by outcomes observed through t.
A stored score at t is never revised by a later outcome.
"""
import numpy as np
import pandas as pd
from config import (MARKET_WEIGHTS, NEWS_WEIGHTS, SOCIAL_WEIGHTS, AI_WEIGHTS,
                    CATEGORY_WEIGHTS, WEIGHT_ADJUSTMENT_CONFIG, WEIGHT_SIGNAL_TYPES)

GROUPS = (MARKET_WEIGHTS, NEWS_WEIGHTS, SOCIAL_WEIGHTS, AI_WEIGHTS, CATEGORY_WEIGHTS)


def bounded_weights(values, lower, upper):
    """Project weights onto the unit simplex with hard per-factor bounds."""
    v = np.asarray(values, dtype=float)
    n = len(v)
    if n * lower > 1 + 1e-10 or n * upper < 1 - 1e-10:
        raise ValueError(f'Infeasible weight bounds for group of {n}')
    low, high = -2., 2.
    for _ in range(100):
        mid = (low + high) / 2
        w = np.clip(v - mid, lower, upper)
        if w.sum() > 1: low = mid
        else: high = mid
    return np.clip(v - (low + high) / 2, lower, upper)


def valid_signal(df, factor, row):
    col = f'{factor}_Normalized' if factor not in CATEGORY_WEIGHTS else factor
    if col not in df: return np.nan
    value = pd.to_numeric(pd.Series([df[col].iloc[row]]), errors='coerce').iloc[0]
    if not np.isfinite(value): return np.nan
    if factor in AI_WEIGHTS:
        status_col = f'{factor}_Status'
        if status_col not in df or str(df[status_col].iloc[row]) != 'Success':
            return np.nan
    if factor.startswith('News_') and factor not in CATEGORY_WEIGHTS:
        if 'News_Data_Available' in df and not bool(df['News_Data_Available'].iloc[row]): return np.nan
        if 'News_Volume' in df and pd.to_numeric(df['News_Volume'].iloc[row], errors='coerce') <= 0: return np.nan
    if factor.startswith('Social_') and factor not in CATEGORY_WEIGHTS:
        if 'Social_Data_Available' in df and not bool(df['Social_Data_Available'].iloc[row]): return np.nan
        if 'Social_Volume' in df and pd.to_numeric(df['Social_Volume'].iloc[row], errors='coerce') <= 0: return np.nan
    if factor == 'Bluesky_AI_Score' and 'Social_Volume' in df and df['Social_Volume'].iloc[row] <= 0: return np.nan
    if factor == 'News_AI_Score' and 'News_Volume' in df and df['News_Volume'].iloc[row] <= 0: return np.nan
    flag = f'{col}_Valid'
    if flag in df:
        check = df[flag].iloc[row]
        if pd.isna(check) or str(check).lower() not in ('true', '1'): return np.nan
    # Category scores with incomplete underlying sources should not train.
    if factor == 'AI_FOMO_Score':
        if any(f'{f}_Status' not in df or str(df[f'{f}_Status'].iloc[row]) != 'Success' for f in AI_WEIGHTS):
            return np.nan
    if factor == 'News_Score' and 'News_Volume' in df and df['News_Volume'].iloc[row] <= 0: return np.nan
    if factor == 'Daily_Social_Score' and 'Social_Volume' in df and df['Social_Volume'].iloc[row] <= 0: return np.nan
    return float(value)


def _accuracy(df, factor, end, cfg, close):
    """Evaluate matured signals only; end is the current session index."""
    h = cfg['horizon']
    start = max(0, end - h - cfg['rolling_window'] + 1)
    outcomes = []
    kind = WEIGHT_SIGNAL_TYPES[factor]
    for j in range(start, end - h + 1):
        signal = valid_signal(df, factor, j)
        if not np.isfinite(signal): continue
        if not np.isfinite(close[j]) or not np.isfinite(close[j+h]) or close[j] <= 0: continue
        future = close[j+h] / close[j] - 1
        if kind == 'direction':
            if abs(signal) < cfg['min_directional_signal'] or abs(future) < cfg['min_future_return']: continue
            outcomes.append(np.sign(signal) == np.sign(future))
        else:
            # Compare activity with past-only absolute-return median available at j.
            past_abs = []
            for k in range(max(0, j - h - cfg['rolling_window'] + 1), j - h + 1):
                if close[k] > 0 and np.isfinite(close[k+h]):
                    past_abs.append(abs(close[k+h]/close[k]-1))
            if len(past_abs) < cfg['min_observations']: continue
            baseline = np.median(past_abs)
            # A positive normalized activity signal predicts above-baseline movement.
            if abs(signal) < cfg['min_directional_signal']: continue
            outcomes.append((signal > 0) == (abs(future) > baseline))
    if len(outcomes) < cfg['min_observations']: return np.nan, len(outcomes)
    return float(np.mean(outcomes)), len(outcomes)


def adjust_all_weights(df, last_date=None, config=None):
    """Assign weights only to new dates; historical rows are never reweighted.

    The adjustment is made every N newly elapsed trading sessions, with
    performance evaluated over matured historical observations.
    """
    cfg = dict(WEIGHT_ADJUSTMENT_CONFIG)
    if config: cfg.update(config)
    out = df.copy().sort_index()
    if not out.index.is_unique: raise ValueError('Duplicate trading dates')
    close = pd.to_numeric(out['Close'], errors='coerce').to_numpy(dtype=float)
    n = len(out)
    start = 0 if last_date is None else int(out.index.searchsorted(pd.Timestamp(last_date), side='right'))
    if last_date is not None and (start == 0 or out.index[start-1] != pd.Timestamp(last_date)):
        raise ValueError('Saved last_date is not present in combined history')
    states = {}
    for group in GROUPS:
        keys = list(group)
        columns = [f'{k}_Weight' for k in keys]
        if start:
            if not all(c in out for c in columns):
                raise ValueError(f'Missing historical weights for {keys}; rebuild required')
            values = pd.to_numeric(out.iloc[start-1][columns], errors='coerce').to_numpy(dtype=float)
            if not np.isfinite(values).all(): raise ValueError(f'Invalid saved weights: {keys}')
        else:
            values = np.array([group[k] for k in keys], dtype=float)
        states[tuple(keys)] = bounded_weights(values / values.sum(), cfg['min_weight'], cfg['max_weight'])
        for col in columns:
            if col not in out: out[col] = np.nan

    if 'Weight_Adjusted' not in out: out['Weight_Adjusted'] = False
    if 'Evaluation_Status' not in out: out['Evaluation_Status'] = 'Pending'
    for i in range(start, n):
        changed = False
        if i >= cfg['horizon'] and (i % cfg['adjustment_frequency'] == 0):
            for group in GROUPS:
                keys = list(group)
                state = states[tuple(keys)].copy()
                provisional = state.copy()
                for j, factor in enumerate(keys):
                    accuracy, count = _accuracy(out, factor, i, cfg, close)
                    if not np.isfinite(accuracy): continue
                    kind = WEIGHT_SIGNAL_TYPES[factor]
                    rate = (cfg['category_learning_rate'] if group is CATEGORY_WEIGHTS else
                            cfg['directional_learning_rate'] if kind == 'direction' else
                            cfg['activity_learning_rate'])
                    if kind == 'direction':
                        step = 2 if accuracy >= .60 else 1 if accuracy >= .55 else -2 if accuracy < .40 else -1 if accuracy < .45 else 0
                        provisional[j] *= (1 + step * rate / 2)
                    else:
                        step = 1 if accuracy >= .60 else -1 if accuracy < .45 else 0
                        provisional[j] *= (1 + step * rate)
                updated = bounded_weights(provisional, cfg['min_weight'], cfg['max_weight'])
                changed |= not np.allclose(updated, state, atol=1e-12)
                states[tuple(keys)] = updated
        for group in GROUPS:
            keys = list(group)
            for j, factor in enumerate(keys):
                out.at[out.index[i], f'{factor}_Weight'] = states[tuple(keys)][j]
        # Calculate and freeze category signals with today's indicator weights.
        # Saved historical category scores remain untouched.
        for group, category in ((MARKET_WEIGHTS, 'Market_Score'),
                                (SOCIAL_WEIGHTS, 'Daily_Social_Score'),
                                (NEWS_WEIGHTS, 'News_Score'),
                                (AI_WEIGHTS, 'AI_FOMO_Score')):
            values = []
            for factor in group:
                col = f'{factor}_Normalized'
                val = pd.to_numeric(pd.Series([out[col].iloc[i]]), errors='coerce').iloc[0] if col in out else np.nan
                values.append(val * out.at[out.index[i], f'{factor}_Weight'])
            out.at[out.index[i], category] = sum(values) if np.isfinite(values).all() else np.nan
        out.at[out.index[i], 'Weight_Adjusted'] = bool(changed)
    h = cfg['horizon']
    future = pd.Series(close, index=out.index).shift(-h).div(pd.Series(close, index=out.index)).sub(1)
    out['Future_5D_Return'] = future
    out['Evaluation_Status'] = np.where(future.notna(), 'Completed', 'Pending')
    return out
