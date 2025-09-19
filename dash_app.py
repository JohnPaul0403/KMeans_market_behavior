# --- Imports
from dash import Dash, dcc, html, Input, Output
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import wrangle as w

# If you want the app inline inside Jupyter, uncomment the next two lines:
# from jupyter_dash import JupyterDash
# Dash = JupyterDash  # comment this out if you prefer running as a normal Dash server

# --- 0) Load / assume your data (per your spec)
qqq = w.wrangle('data/qqq_indicators.csv', ['volume', 'volume_ma_20', 'rsi_14', 'macd', 'macd_signal', 'rolling_std_20'])
spy = w.wrangle('data/spy_indicators.csv', ['volume', 'volume_ma_20', 'rsi_14', 'macd', 'macd_signal', 'rolling_std_20'])
df  = pd.read_csv('data/clustered_market_behavior.csv', parse_dates=['Date'], index_col='Date')

# Sanity: make sure indices are datetime
qqq.index = pd.to_datetime(qqq.index)
spy.index = pd.to_datetime(spy.index)
df.index  = pd.to_datetime(df.index)

# Expect a column named 'cluster' (int/str) in df.
# If it's named differently, rename it here:
# df = df.rename(columns={'your_cluster_col': 'cluster'})

# --- 1) Light feature utils
def add_derived_volume_features(x: pd.DataFrame) -> pd.DataFrame:
    out = x.copy()
    if 'volume' in out and 'volume_ma_20' in out:
        with np.errstate(divide='ignore', invalid='ignore'):
            out['relative_volume_20'] = out['volume'] / out['volume_ma_20']
            out['relative_volume_20'] /= 1e2
            # A Z-score alternative (nice for anomaly coloring)
            vol_std = out['volume'].rolling(20).std()
            out['volume_z20'] = (out['volume'] - out['volume_ma_20']) / vol_std
    return out

def join_clusters(features: pd.DataFrame, clusters: pd.DataFrame) -> pd.DataFrame:
    # Index-aligned join on date index
    return features.join(clusters[['Cluster']], how='left')

def get_date_bounds(dfs) -> tuple[pd.Timestamp, pd.Timestamp]:
    idx = pd.Index([]) 
    for d in dfs:
        idx = idx.union(d.index)
    return (idx.min(), idx.max())

# --- 2) Prepare per-asset data with cluster labels
assets = {
    'SPY': add_derived_volume_features(join_clusters(spy, df)),
    'QQQ': add_derived_volume_features(join_clusters(qqq, df)),
}
glob_min, glob_max = get_date_bounds(list(assets.values()))

# --- 3) Figure builders
def fig_scatter_vol_vs_std(dfa: pd.DataFrame) -> go.Figure:
    cols_needed = ['relative_volume_20', 'rolling_std_20', 'Cluster']
    have = [c for c in cols_needed if c in dfa.columns]
    if len(have) < 2:  # need at least x & y to draw
        return go.Figure().update_layout(title="Volume vs Rolling Std (need volume_ma_20 & rolling_std_20)")
    # Choose color by cluster if available, else None
    color = 'Cluster' if 'Cluster' in dfa.columns else None
    return px.scatter(
        dfa,
        x='relative_volume_20' if 'relative_volume_20' in dfa else 'volume',
        y='rolling_std_20',
        color=color,
        hover_data={'relative_volume_20': ':.2f', 'rolling_std_20': ':.4f'},
        title="Regime Map: Relative Volume vs Rolling Std (colored by cluster)"
    )

def fig_lines_vol_and_std(dfa: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if 'relative_volume_20' in dfa:
        fig.add_trace(go.Scatter(
            x=dfa.index, y=dfa['relative_volume_20'],
            mode='lines', name='Relative Volume (20)'
        ))
    if 'rolling_std_20' in dfa:
        fig.add_trace(go.Scatter(
            x=dfa.index, y=dfa['rolling_std_20'],
            mode='lines', name='Rolling Std (20)'
        ))
    fig.update_layout(title='Relative Volume & Rolling Std Over Time', xaxis_title='Date')
    return fig

def fig_rsi(dfa: pd.DataFrame) -> go.Figure:
    if 'rsi_14' not in dfa:
        return go.Figure().update_layout(title='RSI (missing rsi_14)')
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dfa.index, y=dfa['rsi_14'], mode='lines', name='RSI 14'))
    fig.add_hrect(y0=30, y1=30, line_width=0, fillcolor='rgba(0,0,0,0)')
    fig.add_hrect(y0=70, y1=70, line_width=0, fillcolor='rgba(0,0,0,0)')
    fig.update_layout(title='RSI (14)', xaxis_title='Date', yaxis_title='RSI')
    return fig

def fig_macd(dfa: pd.DataFrame) -> go.Figure:
    need = {'macd', 'macd_signal'}
    if not need.issubset(dfa.columns):
        return go.Figure().update_layout(title='MACD (missing macd/macd_signal)')
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dfa.index, y=dfa['macd'], mode='lines', name='MACD'))
    fig.add_trace(go.Scatter(x=dfa.index, y=dfa['macd_signal'], mode='lines', name='Signal'))
    fig.update_layout(title='MACD', xaxis_title='Date')
    return fig

def fig_corr_heatmap(dfa: pd.DataFrame, cols: list[str]) -> go.Figure:
    cols = [c for c in cols if c in dfa.columns]
    if len(cols) < 2:
        return go.Figure().update_layout(title='Correlation Heatmap (select ≥2 features)')
    corr = dfa[cols].corr()
    fig = px.imshow(corr, text_auto=True, aspect='auto', title='Feature Correlation Heatmap')
    return fig

def fig_cluster_timeline(dfa: pd.DataFrame) -> go.Figure:
    if 'Cluster' not in dfa.columns:
        return go.Figure().update_layout(title='Cluster Timeline (no cluster column)')
    # Encode cluster as categorical for color bands
    dtmp = dfa[['Cluster']].copy()
    dtmp['t'] = dtmp.index
    # Plot as scatter with mode='lines' at y=0 to paint color by cluster
    return px.scatter(
        dtmp, x='t', y='Cluster', color='Cluster',
        title='Cluster Timeline'
    ).update_yaxes(visible=False)

# --- 4) Dash App (use Dash as requested)
app = Dash(__name__)

app.layout = html.Div([
    html.H2("Market Regime Explorer"),
    html.Div([
        html.Div([
            html.Label("Asset"),
            dcc.Dropdown(
                id="asset",
                options=[{"label": k, "value": k} for k in assets.keys()],
                value="SPY", clearable=False
            )
        ]),
        html.Div([
            html.Label("Date Range"),
            dcc.DatePickerRange(
                id="dates",
                min_date_allowed=glob_min, max_date_allowed=glob_max,
                start_date=glob_min, end_date=glob_max
            )
        ]),
        html.Div([
            html.Label("Features (for correlation)"),
            dcc.Dropdown(
                id="feat_cols",
                multi=True,
                options=[
                    {"label": c, "value": c}
                    for c in ['volume', 'volume_ma_20', 'relative_volume_20',
                              'rsi_14', 'macd', 'macd_signal', 'rolling_std_20', 'volume_z20']
                ],
                value=['relative_volume_20', 'rsi_14', 'macd', 'rolling_std_20']
            )
        ]),
    ], style={"display": "grid", "gridTemplateColumns": "1fr 1fr 1fr", "gap": "12px"}),

    html.Div([
        dcc.Graph(id="scatter_regime"),
        dcc.Graph(id="lines_vol_std"),
    ], style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "12px"}),

    html.Div([
        dcc.Graph(id="rsi_chart"),
        dcc.Graph(id="macd_chart"),
    ], style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "12px"}),

    dcc.Graph(id="corr_heatmap"),
    dcc.Graph(id="cluster_timeline")
], style={"padding": "10px"})

# --- 5) Callbacks
@app.callback(
    Output("scatter_regime", "figure"),
    Output("lines_vol_std", "figure"),
    Output("rsi_chart", "figure"),
    Output("macd_chart", "figure"),
    Output("corr_heatmap", "figure"),
    Output("cluster_timeline", "figure"),
    Input("asset", "value"),
    Input("dates", "start_date"),
    Input("dates", "end_date"),
    Input("feat_cols", "value"),
)
def update_all(asset, start_date, end_date, feat_cols):
    dfa = assets[asset]
    if start_date is not None and end_date is not None:
        dfa = dfa.loc[pd.to_datetime(start_date): pd.to_datetime(end_date)]
    # Build figures
    f1 = fig_scatter_vol_vs_std(dfa)
    f2 = fig_lines_vol_and_std(dfa)
    f3 = fig_rsi(dfa)
    f4 = fig_macd(dfa)
    f5 = fig_corr_heatmap(dfa, feat_cols or [])
    f6 = fig_cluster_timeline(dfa)
    return f1, f2, f3, f4, f5, f6

# --- 6) Run
# In notebook, if you swapped Dash = JupyterDash above:
# app.run_server(mode="inline", debug=True)
# In a terminal or if you prefer a separate browser tab:
app.run(debug=True)