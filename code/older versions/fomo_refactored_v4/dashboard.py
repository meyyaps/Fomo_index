from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.express as px
from config import STOCKS, MARKET_WEIGHTS

st.set_page_config(page_title='FTSE FOMO Index',layout='wide')
st.title('FTSE Stock FOMO Index')
st.caption('Research prototype: missing source coverage is not treated as neutral sentiment.')
files = sorted(Path('data').glob('*_fomo_data.csv'))
if not files:
    st.warning('No output CSVs found. Run python main.py first.'); st.stop()
all_data = {p.name.removesuffix('_fomo_data.csv'): pd.read_csv(p,parse_dates=['Date']).set_index('Date') for p in files}
rows = []
for ticker, df in all_data.items():
    if df.empty: continue
    last = df.iloc[-1]
    rows.append({'Ticker':ticker,'Company':STOCKS.get(ticker,ticker),'Date':df.index[-1],
                 'Close':last.get('Close'),'FOMO_Score':last.get('FOMO_Score'),
                 'Market_Score':last.get('Market_Score'),'News_Score':last.get('News_Score'),
                 'Social_Score':last.get('Daily_Social_Score'),'AI_Score':last.get('AI_FOMO_Score'),'Relative_FOMO_Score': last.get('Relative_FOMO_Score'),
                 'FOMO_Rank': last.get('FOMO_Rank')})
rank = pd.DataFrame(rows)
st.subheader('Latest session rankings')
valid = rank.dropna(subset=['FOMO_Score']).sort_values('FOMO_Score',ascending=False)
if valid.empty: st.info('No complete FOMO scores yet. Check source coverage and historical lookback.')
else:
    a,b = st.columns(2)
    with a: st.markdown('**Highest FOMO**'); st.dataframe(valid.head(5),hide_index=True)
    with b: st.markdown('**Lowest FOMO**'); st.dataframe(valid.tail(5).sort_values('FOMO_Score'),hide_index=True)
ticker = st.selectbox('Select stock',list(all_data),format_func=lambda t: f'{t} | {STOCKS.get(t,t)}')
df = all_data[ticker]
st.subheader('Price and score trends')
for col in ['Close','FOMO_Score','Market_Score','News_Score','Daily_Social_Score','AI_FOMO_Score']:
    if col in df and df[col].notna().any():
        st.plotly_chart(px.line(df.reset_index(),x='Date',y=col,title=col),use_container_width=True)
st.subheader('Latest market factors and weights')
cols = [c for f in MARKET_WEIGHTS for c in (f,f'{f}_Normalized',f'{f}_Weight',f'{f}_Score') if c in df]
st.dataframe(df[cols].tail(10),use_container_width=True)
st.subheader('Five-day forward return (historical evaluation only)')
if 'Future_5D_Return' in df: st.line_chart(df['Future_5D_Return'].dropna())
st.download_button('Download selected stock CSV',df.to_csv().encode(),file_name=f'{ticker}_fomo_data.csv')
