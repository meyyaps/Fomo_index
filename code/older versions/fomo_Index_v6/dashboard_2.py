from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.express as px
from config import STOCKS

st.set_page_config(page_title='FTSE 100 FOMO Index', layout='wide')
st.title('FTSE 100 FOMO Index')
st.caption('Research prototype')

files = sorted(Path('data').glob('*_fomo_data.csv'))
if not files:
    st.warning('No output CSVs found. Run python main.py first.')
    st.stop()

all_data = {}
for path in files:
    df = pd.read_csv(path, parse_dates=['Date'])
    df = df.dropna(subset=['Date']).sort_values('Date').set_index('Date')
    if not df.empty:
        all_data[path.name.removesuffix('_fomo_data.csv')] = df

if not all_data:
    st.warning('No valid stock data found.')
    st.stop()

rows = []
for ticker, df in all_data.items():
    last = df.iloc[-1]
    rows.append({
        'Ticker': ticker,
        'Company': STOCKS.get(ticker, ticker),
        'Date': df.index[-1],
        'Close': last.get('Close'),
        'FOMO_Score': last.get('FOMO_Score'),
        'Market_Score': last.get('Market_Score'),
        'News_Score': last.get('News_Score'),
        'Social_Score': last.get('Daily_Social_Score'),
        'AI_Score': last.get('AI_FOMO_Score'),
        'Relative_FOMO_Score': last.get('Relative_FOMO_Score'),
        'FOMO_Rank': last.get('FOMO_Rank'),
    })

rank = pd.DataFrame(rows)
st.subheader('Latest session rankings')
valid = rank.dropna(subset=['FOMO_Score']).sort_values('FOMO_Score', ascending=False)
if valid.empty:
    st.info('No complete FOMO scores yet. Check source coverage and historical lookback.')
else:
    left, right = st.columns(2)
    with left:
        st.markdown('**Highest FOMO**')
        st.dataframe(valid.head(5), hide_index=True, use_container_width=True)
    with right:
        st.markdown('**Lowest FOMO**')
        st.dataframe(valid.tail(5).sort_values('FOMO_Score'), hide_index=True, use_container_width=True)

ticker = st.selectbox(
    'Select stock',
    list(all_data),
    format_func=lambda t: f'{t} | {STOCKS.get(t, t)}',
)
df = all_data[ticker]

# Use the last calendar month relative to the selected stock's latest data date.
end_date = df.index.max()
start_date = end_date - pd.DateOffset(months=1)
recent = df.loc[df.index >= start_date].copy()

st.subheader('Price and score trends')
st.caption(f'Last month of available data: {start_date:%d %b %Y} to {end_date:%d %b %Y}')
for col in ['Close', 'FOMO_Score', 'Market_Score', 'News_Score',
            'Daily_Social_Score', 'AI_FOMO_Score']:
    if col in recent.columns and recent[col].notna().any():
        chart_data = recent.reset_index()
        st.plotly_chart(
            px.line(chart_data, x='Date', y=col, title=col),
            use_container_width=True,
        )

st.download_button(
    'Download selected stock CSV',
    df.to_csv().encode('utf-8'),
    file_name=f'{ticker}_fomo_data.csv',
    mime='text/csv',
)
