import numpy as np

def add_market_indicators(df):
    df = df.copy().sort_index()
    close = df['Close']
    df['Momentum'] = close.div(close.shift(20)).sub(1)
    df['Acceleration'] = df['Momentum'].sub(df['Momentum'].shift(5))
    df['AvgVol20'] = df['Volume'].rolling(20).mean()
    df['RelVolume'] = df['Volume'].div(df['AvgVol20'].replace(0,np.nan))
    df['Volatility'] = close.pct_change().rolling(20).std()
    df['52W_High'] = df['High'].rolling(252).max()
    df['HighProximity'] = close.div(df['52W_High'].replace(0,np.nan))
    return df
