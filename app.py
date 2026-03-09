import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Smart Stock Analyzer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp { background-color: #0d1117; color: #e6edf3; }
    
    /* Sidebar */
    [data-testid="stSidebar"] { background-color: #161b22; border-right: 1px solid #30363d; }
    [data-testid="stSidebar"] label { color: #8b949e !important; font-size: 13px; }
    
    /* Cards */
    .metric-card {
        background: linear-gradient(135deg, #161b22, #1c2128);
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        margin: 5px 0;
        transition: border-color 0.2s;
    }
    .metric-card:hover { border-color: #58a6ff; }
    .metric-card .value { font-size: 28px; font-weight: 700; margin: 8px 0; }
    .metric-card .label { font-size: 12px; color: #8b949e; text-transform: uppercase; letter-spacing: 1px; }
    .metric-card .change { font-size: 13px; margin-top: 4px; }

    /* Section headers */
    .section-header {
        font-size: 18px;
        font-weight: 600;
        color: #58a6ff;
        border-bottom: 1px solid #30363d;
        padding-bottom: 8px;
        margin: 24px 0 16px 0;
    }

    /* Signal badge */
    .signal-buy {
        background: linear-gradient(135deg, #0d4a2d, #196e41);
        border: 1px solid #2ea043;
        border-radius: 8px;
        padding: 16px 24px;
        text-align: center;
        font-size: 22px;
        font-weight: 700;
        color: #3fb950;
    }
    .signal-sell {
        background: linear-gradient(135deg, #4a0d0d, #6e1919);
        border: 1px solid #f85149;
        border-radius: 8px;
        padding: 16px 24px;
        text-align: center;
        font-size: 22px;
        font-weight: 700;
        color: #f85149;
    }
    .signal-hold {
        background: linear-gradient(135deg, #2d2a0d, #4a420d);
        border: 1px solid #d29922;
        border-radius: 8px;
        padding: 16px 24px;
        text-align: center;
        font-size: 22px;
        font-weight: 700;
        color: #e3b341;
    }

    /* Info box */
    .info-box {
        background: #1c2128;
        border-left: 3px solid #58a6ff;
        border-radius: 0 8px 8px 0;
        padding: 12px 16px;
        margin: 8px 0;
        font-size: 13px;
        color: #c9d1d9;
    }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] { background-color: #161b22; border-radius: 8px; }
    .stTabs [data-baseweb="tab"] { color: #8b949e; }
    .stTabs [aria-selected="true"] { color: #58a6ff !important; }

    /* Button */
    .stButton > button {
        background: linear-gradient(135deg, #1f6feb, #388bfd);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 24px;
        font-weight: 600;
        font-size: 14px;
        width: 100%;
        transition: opacity 0.2s;
    }
    .stButton > button:hover { opacity: 0.85; }

    /* Progress */
    .stProgress > div > div { background-color: #1f6feb; }

    /* Dataframe */
    .stDataFrame { border: 1px solid #30363d; border-radius: 8px; }

    /* Hide Streamlit branding */
    #MainMenu, footer { visibility: hidden; }

    /* Title */
    .main-title {
        font-size: 32px;
        font-weight: 800;
        background: linear-gradient(90deg, #58a6ff, #3fb950, #d29922);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 4px;
    }
    .sub-title { color: #8b949e; font-size: 14px; margin-bottom: 24px; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# IMPORTS (model related)
# ─────────────────────────────────────────────
from utils.data_loader import load_stock_data, get_available_stocks
from utils.indicators import add_technical_indicators
from utils.models import train_ann, train_lstm, predict_future
from utils.evaluation import evaluate_model, compute_model_metrics
from utils.signals import generate_signal

# ─────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────
if "df" not in st.session_state:
    st.session_state.df = None
if "df_indicators" not in st.session_state:
    st.session_state.df_indicators = None
if "ann_results" not in st.session_state:
    st.session_state.ann_results = None
if "lstm_results" not in st.session_state:
    st.session_state.lstm_results = None
if "trained" not in st.session_state:
    st.session_state.trained = False

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.markdown("---")

    data_source = st.radio(
        "📂 Data Source",
        ["📦 Sample Dataset", "🌐 Live Ticker (yfinance)", "📁 Upload CSV"],
        index=0
    )

    uploaded_file = None
    stock_symbol  = "AAPL"

    if data_source == "📦 Sample Dataset":
        available    = get_available_stocks()
        stock_symbol = st.selectbox("Select Stock", available)

    elif data_source == "🌐 Live Ticker (yfinance)":
        st.markdown("""
        <div style='background:#1c2128; border:1px solid #388bfd;
             border-radius:8px; padding:10px 12px; font-size:12px; color:#8b949e;
             margin-bottom:8px;'>
            🌐 Fetches <b>5 years</b> of real-time daily data.<br>
            Needs internet + <code>pip install yfinance</code>
        </div>""", unsafe_allow_html=True)

        stock_symbol = st.text_input(
            "Enter Stock Ticker",
            value="AAPL",
            placeholder="e.g. AAPL, TSLA, RELIANCE.NS, TCS.NS"
        ).strip().upper()

        # Quick-pick buttons — rendered as inline HTML chips, not st.button
        # (st.button in 4 cols stacks vertically in narrow sidebar)
        st.markdown("<div style='font-size:11px; color:#8b949e; margin:6px 0 4px 0'>🇺🇸 US Stocks</div>", unsafe_allow_html=True)
        us_picks = [("AAPL","AAPL"), ("TSLA","TSLA"), ("NVDA","NVDA"), ("MSFT","MSFT")]

        row1 = st.columns(2)
        for col, (label, ticker) in zip(row1, us_picks[:2]):
            with col:
                if st.button(label, key=f"qp_{ticker}"):
                    stock_symbol = ticker


        row2 = st.columns(2)
        for col, (label, ticker) in zip(row2, us_picks[2:]):
            with col:
                if st.button(label, key=f"qp_{ticker}"):
                    stock_symbol = ticker


        st.markdown("<div style='font-size:11px; color:#8b949e; margin:6px 0 4px 0'>🇮🇳 NSE India</div>", unsafe_allow_html=True)
        in_row = st.columns(4)
        in_picks = [("REL","RELIANCE.NS"), ("TCS","TCS.NS"), ("INFY","INFY.NS"), ("HDFC","HDFCBANK.NS")]

        row1 = st.columns(2)
        for col, (label, ticker) in zip(row1, in_picks[:2]):
            with col:
                if st.button(label, key=f"qp_{ticker}"):
                    stock_symbol = ticker

        row2 = st.columns(2)
        for col, (label, ticker) in zip(row2, in_picks[2:]):
            with col:
                if st.button(label, key=f"qp_{ticker}"):
                    stock_symbol = ticker



        st.markdown("""
        <div style='font-size:11px; color:#8b949e; margin-top:6px;'>
            💡 Add <code>.NS</code> for any NSE stock &nbsp;e.g. <b>WIPRO.NS</b>
        </div>""", unsafe_allow_html=True)

    else:  # Upload CSV
        uploaded_file = st.file_uploader("Upload Stock CSV", type=["csv"])
        stock_symbol  = st.text_input("Symbol label (for display)", value="STOCK")
        st.markdown("""
        <div style='font-size:11px; color:#8b949e; margin-top:4px;'>
            CSV must have columns:<br>
            <b>Date, Open, High, Low, Close, Volume</b>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🧠 Model Settings")
    epochs = st.slider("Training Epochs", 10, 100, 30, step=5)
    test_split = st.slider("Test Split (%)", 10, 40, 20, step=5)
    forecast_days = st.slider("Forecast Days", 5, 30, 14, step=1)

    st.markdown("---")
    st.markdown("### 📊 Indicators")
    show_rsi     = st.checkbox("RSI",              value=True)
    show_macd    = st.checkbox("MACD",             value=True)
    show_bb      = st.checkbox("Bollinger Bands",  value=True)
    show_ema     = st.checkbox("EMA (20 / 50)",    value=True)
    show_volume  = st.checkbox("Volume",           value=True)

    st.markdown("---")
    run_btn = st.button("🚀 Run Analysis", use_container_width=True)

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown('<div class="main-title">📈 Smart Stock Analyzer</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">ANN vs LSTM · Technical Indicators · Future Forecasting · BUY / SELL Signals</div>', unsafe_allow_html=True)

# Live badge
if data_source == "🌐 Live Ticker (yfinance)":
    st.markdown(f"""
    <div style='display:inline-flex; align-items:center; gap:8px;
         background:#0d2d0d; border:1px solid #2ea043; border-radius:20px;
         padding:4px 14px; font-size:13px; color:#3fb950; margin-bottom:12px;'>
        <span style='width:8px; height:8px; background:#3fb950; border-radius:50%;
              display:inline-block; animation:pulse 1.5s infinite;'></span>
        <b>LIVE</b> &nbsp;·&nbsp; {stock_symbol} &nbsp;·&nbsp; Yahoo Finance
    </div>
    <style>@keyframes pulse {{ 0%,100% {{opacity:1}} 50% {{opacity:0.3}} }}</style>
    """, unsafe_allow_html=True)
elif data_source == "📁 Upload CSV":
    st.markdown(f"""
    <div style='display:inline-flex; align-items:center; gap:8px;
         background:#1c1c0d; border:1px solid #d29922; border-radius:20px;
         padding:4px 14px; font-size:13px; color:#d29922; margin-bottom:12px;'>
        📁 &nbsp;<b>UPLOADED CSV</b> &nbsp;·&nbsp; {stock_symbol}
    </div>""", unsafe_allow_html=True)
else:
    st.markdown(f"""
    <div style='display:inline-flex; align-items:center; gap:8px;
         background:#0d1a2d; border:1px solid #30363d; border-radius:20px;
         padding:4px 14px; font-size:13px; color:#8b949e; margin-bottom:12px;'>
        📦 &nbsp;<b>SAMPLE DATA</b> &nbsp;·&nbsp; {stock_symbol}
    </div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────
if run_btn or st.session_state.df is None:
    with st.spinner("Loading data..."):

        df = None

        if data_source == "📁 Upload CSV":
            if uploaded_file:
                df = pd.read_csv(uploaded_file)
                df["Date"] = pd.to_datetime(df["Date"])
                df = df.sort_values("Date").reset_index(drop=True)
            else:
                st.warning("⚠️ Please upload a CSV file first.")
                st.stop()

        elif data_source == "🌐 Live Ticker (yfinance)":
            st.session_state.live_mode = True
            st.session_state.live_symbol = stock_symbol
            try:
                import yfinance as yf
                raw = yf.download(stock_symbol, period="5y", auto_adjust=True, progress=False)
                if raw.empty:
                    st.error(f"❌ No data found for ticker **{stock_symbol}**. "
                             "Check the symbol (e.g. use RELIANCE.NS for NSE stocks).")
                    st.stop()
                raw = raw.reset_index()
                raw.columns = [c[0] if isinstance(c, tuple) else c for c in raw.columns]
                raw["Date"] = pd.to_datetime(raw["Date"])
                df = raw[["Date","Open","High","Low","Close","Volume"]].dropna()
                df = df.sort_values("Date").reset_index(drop=True)
                st.success(f"✅ Live data loaded for **{stock_symbol}** "
                           f"({len(df):,} trading days)")
            except ImportError:
                st.error("❌ `yfinance` not installed. Run: `pip install yfinance`")
                st.stop()
            except Exception as e:
                st.error(f"❌ Failed to fetch data: {e}")
                st.stop()

        else:  # Sample Dataset
            st.session_state.live_mode = False
            df = load_stock_data(stock_symbol)

        if df is not None and len(df) > 60:
            df_ind = add_technical_indicators(df.copy())
            st.session_state.df = df
            st.session_state.df_indicators = df_ind
            st.session_state.stock_symbol = stock_symbol
            st.session_state.ann_results = None
            st.session_state.lstm_results = None
            st.session_state.trained = False
        else:
            st.error("❌ Not enough data. Please check your source or select another stock.")
            st.stop()

df = st.session_state.df
df_ind = st.session_state.df_indicators

# ─────────────────────────────────────────────
# TOP KPI CARDS
# ─────────────────────────────────────────────
latest  = df.iloc[-1]
prev    = df.iloc[-2]
price   = latest["Close"]
change  = price - prev["Close"]
pct_chg = (change / prev["Close"]) * 100
high52  = df["High"].tail(252).max()
low52   = df["Low"].tail(252).min()
avg_vol = int(df["Volume"].tail(20).mean()) if "Volume" in df.columns else 0
volatility = df["Close"].pct_change().tail(30).std() * 100

color_chg = "#3fb950" if change >= 0 else "#f85149"
arrow     = "▲" if change >= 0 else "▼"

c1, c2, c3, c4, c5 = st.columns(5)
cards = [
    (c1, "Current Price", f"₹{price:,.2f}", f'{arrow} {abs(pct_chg):.2f}%', color_chg),
    (c2, "52W High",      f"₹{high52:,.2f}", "", "#8b949e"),
    (c3, "52W Low",       f"₹{low52:,.2f}",  "", "#8b949e"),
    (c4, "Avg Volume (20D)", f"{avg_vol:,}", "", "#8b949e"),
    (c5, "30D Volatility", f"{volatility:.2f}%", "", "#d29922"),
]
for col, label, value, change_str, clr in cards:
    with col:
        st.markdown(f"""
        <div class="metric-card">
            <div class="label">{label}</div>
            <div class="value" style="color:{clr}">{value}</div>
            <div class="change" style="color:{clr}">{change_str}</div>
        </div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Price Chart",
    "📉 Indicators",
    "🧠 Model Training",
    "🔮 Forecast",
    "📋 Data Table"
])

# ══════════════════════════════════════════════
# TAB 1 — PRICE CHART
# ══════════════════════════════════════════════
with tab1:
    st.markdown('<div class="section-header">Candlestick Price Chart</div>', unsafe_allow_html=True)

    col_range = st.columns([1,1,1,1,3])
    range_map = {"1M": 30, "3M": 90, "6M": 180, "1Y": 365, "ALL": len(df)}
    selected_range = "6M"
    for i, (label, days) in enumerate(range_map.items()):
        with col_range[min(i, 4)]:
            if i < 4 and st.button(label, key=f"range_{label}"):
                selected_range = label

    n = range_map.get(selected_range, 180)
    df_plot = df.tail(n)

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.75, 0.25]
    )

    fig.add_trace(go.Candlestick(
        x=df_plot["Date"],
        open=df_plot["Open"], high=df_plot["High"],
        low=df_plot["Low"],   close=df_plot["Close"],
        name="OHLC",
        increasing_line_color="#3fb950",
        decreasing_line_color="#f85149",
        increasing_fillcolor="#0d4a2d",
        decreasing_fillcolor="#4a0d0d"
    ), row=1, col=1)

    if show_ema and "EMA_20" in df_ind.columns:
        df_ind_plot = df_ind.tail(n)
        fig.add_trace(go.Scatter(
            x=df_ind_plot["Date"], y=df_ind_plot["EMA_20"],
            name="EMA 20", line=dict(color="#58a6ff", width=1.5, dash="dot")
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=df_ind_plot["Date"], y=df_ind_plot["EMA_50"],
            name="EMA 50", line=dict(color="#d29922", width=1.5, dash="dot")
        ), row=1, col=1)

    if show_bb and "BB_upper" in df_ind.columns:
        df_ind_plot = df_ind.tail(n)
        fig.add_trace(go.Scatter(
            x=df_ind_plot["Date"], y=df_ind_plot["BB_upper"],
            name="BB Upper", line=dict(color="#8b949e", width=1, dash="dash"),
            showlegend=False
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=df_ind_plot["Date"], y=df_ind_plot["BB_lower"],
            name="BB Lower", line=dict(color="#8b949e", width=1, dash="dash"),
            fill="tonexty", fillcolor="rgba(88,166,255,0.05)"
        ), row=1, col=1)

    if show_volume and "Volume" in df_plot.columns:
        colors = ["#3fb950" if c >= o else "#f85149"
                  for c, o in zip(df_plot["Close"], df_plot["Open"])]
        fig.add_trace(go.Bar(
            x=df_plot["Date"], y=df_plot["Volume"],
            name="Volume", marker_color=colors, opacity=0.7
        ), row=2, col=1)

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0d1117",
        plot_bgcolor="#0d1117",
        xaxis_rangeslider_visible=False,
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#8b949e")),
        height=550,
        margin=dict(l=0, r=0, t=10, b=0)
    )
    fig.update_xaxes(gridcolor="#21262d", zerolinecolor="#21262d")
    fig.update_yaxes(gridcolor="#21262d", zerolinecolor="#21262d")
    st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════
# TAB 2 — TECHNICAL INDICATORS
# ══════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-header">Technical Indicators</div>', unsafe_allow_html=True)

    df_ind_plot = df_ind.tail(180).copy()

    rows_needed = sum([show_rsi, show_macd])
    if rows_needed == 0:
        st.info("Enable RSI or MACD from the sidebar.")
    else:
        specs = [[{"secondary_y": False}]] * rows_needed
        subplot_titles = []
        if show_rsi:  subplot_titles.append("RSI (14)")
        if show_macd: subplot_titles.append("MACD")

        fig2 = make_subplots(rows=rows_needed, cols=1,
                             subplot_titles=subplot_titles,
                             vertical_spacing=0.12)
        row = 1
        if show_rsi and "RSI" in df_ind_plot.columns:
            rsi_color = ["#3fb950" if v < 30 else "#f85149" if v > 70 else "#58a6ff"
                         for v in df_ind_plot["RSI"].fillna(50)]
            fig2.add_trace(go.Scatter(
                x=df_ind_plot["Date"], y=df_ind_plot["RSI"],
                name="RSI", line=dict(color="#58a6ff", width=2)
            ), row=row, col=1)
            fig2.add_hline(y=70, line_dash="dash", line_color="#f85149",
                           annotation_text="Overbought (70)", row=row, col=1)
            fig2.add_hline(y=30, line_dash="dash", line_color="#3fb950",
                           annotation_text="Oversold (30)", row=row, col=1)
            row += 1

        if show_macd and "MACD" in df_ind_plot.columns:
            hist_colors = ["#3fb950" if v >= 0 else "#f85149"
                           for v in df_ind_plot["MACD_hist"].fillna(0)]
            fig2.add_trace(go.Bar(
                x=df_ind_plot["Date"], y=df_ind_plot["MACD_hist"],
                name="MACD Histogram", marker_color=hist_colors, opacity=0.7
            ), row=row, col=1)
            fig2.add_trace(go.Scatter(
                x=df_ind_plot["Date"], y=df_ind_plot["MACD"],
                name="MACD", line=dict(color="#58a6ff", width=1.5)
            ), row=row, col=1)
            fig2.add_trace(go.Scatter(
                x=df_ind_plot["Date"], y=df_ind_plot["MACD_signal"],
                name="Signal", line=dict(color="#d29922", width=1.5)
            ), row=row, col=1)

        fig2.update_layout(
            template="plotly_dark", paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
            height=350 * rows_needed, margin=dict(l=0, r=0, t=30, b=0)
        )
        fig2.update_xaxes(gridcolor="#21262d")
        fig2.update_yaxes(gridcolor="#21262d")
        st.plotly_chart(fig2, use_container_width=True)

    # Indicator Summary Table
    st.markdown('<div class="section-header">Indicator Summary</div>', unsafe_allow_html=True)
    last_ind = df_ind.iloc[-1]
    ind_summary = {}
    if "RSI" in df_ind.columns:
        rsi_val = last_ind["RSI"]
        rsi_sig = "🟢 Oversold" if rsi_val < 30 else "🔴 Overbought" if rsi_val > 70 else "🟡 Neutral"
        ind_summary["RSI (14)"] = (f"{rsi_val:.2f}", rsi_sig)
    if "MACD" in df_ind.columns:
        macd_sig = "🟢 Bullish" if last_ind["MACD"] > last_ind["MACD_signal"] else "🔴 Bearish"
        ind_summary["MACD"] = (f"{last_ind['MACD']:.4f}", macd_sig)
    if "EMA_20" in df_ind.columns:
        ema_sig = "🟢 Above EMA20" if price > last_ind["EMA_20"] else "🔴 Below EMA20"
        ind_summary["EMA (20)"] = (f"{last_ind['EMA_20']:.2f}", ema_sig)
    if "BB_upper" in df_ind.columns:
        if price > last_ind["BB_upper"]:
            bb_sig = "🔴 Above Upper Band"
        elif price < last_ind["BB_lower"]:
            bb_sig = "🟢 Below Lower Band"
        else:
            bb_sig = "🟡 Inside Bands"
        ind_summary["Bollinger Bands"] = (f"{last_ind['BB_upper']:.2f} / {last_ind['BB_lower']:.2f}", bb_sig)

    if ind_summary:
        summary_df = pd.DataFrame(
            [(k, v[0], v[1]) for k, v in ind_summary.items()],
            columns=["Indicator", "Value", "Signal"]
        )
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════
# TAB 3 — MODEL TRAINING
# ══════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-header">Train & Evaluate Models</div>', unsafe_allow_html=True)

    col_train1, col_train2 = st.columns(2)
    with col_train1:
        train_ann_btn  = st.button("🧠 Train ANN",  use_container_width=True)
    with col_train2:
        train_lstm_btn = st.button("🔄 Train LSTM", use_container_width=True)
    compare_btn = st.button("📊 Compare Both Models", use_container_width=True)

    st.markdown('''
    <div class="info-box">
        📌 <b>How prediction works:</b> Both models are trained on <b>18 features</b>
        (Open, High, Low, Close, Volume + RSI, MACD, EMA, BB, ATR, OBV, Williams %R, Momentum, ROC)
        to predict the <b>next day Close price</b>.<br><br>
        👉 After training, go to the <b>🔮 Forecast tab</b> to see predicted prices + BUY/SELL signal.
    </div>''', unsafe_allow_html=True)

    # Train ANN
    if train_ann_btn:
        with st.spinner("Training ANN..."):
            progress = st.progress(0)
            results = train_ann(df_ind, test_size=test_split/100, epochs=epochs,
                                progress_cb=lambda p: progress.progress(p))
            st.session_state.ann_results = results
            st.session_state.trained = True
            progress.progress(100)
        # Show quick prediction summary right after training
        ann_last_actual    = results["actual"][-1]
        ann_last_predicted = results["predicted"][-1]
        ann_diff_pct       = (ann_last_predicted - ann_last_actual) / ann_last_actual * 100
        ann_arrow          = "▲" if ann_diff_pct >= 0 else "▼"
        ann_clr            = "#3fb950" if ann_diff_pct >= 0 else "#f85149"
        # Pre-format values to avoid f-string / HTML brace conflicts
        ann_actual_str    = f"{ann_last_actual:,.2f}"
        ann_pred_str      = f"{ann_last_predicted:,.2f}"
        ann_pct_str       = f"{abs(ann_diff_pct):.2f}"
        st.markdown(
            f"""<div style='background:#161b22; border:1px solid #30363d; border-radius:10px;
                 padding:14px 18px; margin-top:10px;'>
                <div style='font-size:12px; color:#8b949e; margin-bottom:6px;'>
                    ANN — Last test sample prediction
                </div>
                <div style='display:flex; gap:24px; align-items:center;'>
                    <div><span style='color:#8b949e; font-size:12px;'>Actual</span><br>
                         <b style='font-size:20px;'>&#8377;{ann_actual_str}</b></div>
                    <div style='font-size:24px; color:{ann_clr};'>&#8594;</div>
                    <div><span style='color:#8b949e; font-size:12px;'>ANN Predicted</span><br>
                         <b style='font-size:20px; color:{ann_clr};'>&#8377;{ann_pred_str}</b></div>
                    <div style='background:{ann_clr}22; border:1px solid {ann_clr};
                         border-radius:6px; padding:4px 12px; color:{ann_clr}; font-weight:700;'>
                        {ann_arrow} {ann_pct_str}%
                    </div>
                </div>
                <div style='font-size:11px; color:#8b949e; margin-top:8px;'>
                    &#128073; Go to &#128302; Forecast tab to see future price predictions
                </div>
            </div>""",
            unsafe_allow_html=True
        )
        st.success("✅ ANN Training complete!")

    # Train LSTM
    if train_lstm_btn:
        with st.spinner("Training LSTM..."):
            progress = st.progress(0)
            results = train_lstm(df_ind, test_size=test_split/100, epochs=epochs,
                                 progress_cb=lambda p: progress.progress(p))
            st.session_state.lstm_results = results
            st.session_state.trained = True
            progress.progress(100)
        # Show quick prediction summary right after training
        lstm_last_actual    = results["actual"][-1]
        lstm_last_predicted = results["predicted"][-1]
        lstm_diff_pct       = (lstm_last_predicted - lstm_last_actual) / lstm_last_actual * 100
        lstm_arrow          = "▲" if lstm_diff_pct >= 0 else "▼"
        lstm_clr            = "#3fb950" if lstm_diff_pct >= 0 else "#f85149"
        # Pre-format values to avoid f-string / HTML brace conflicts
        lstm_actual_str    = f"{lstm_last_actual:,.2f}"
        lstm_pred_str      = f"{lstm_last_predicted:,.2f}"
        lstm_pct_str       = f"{abs(lstm_diff_pct):.2f}"
        st.markdown(
            f"""<div style='background:#161b22; border:1px solid #30363d; border-radius:10px;
                 padding:14px 18px; margin-top:10px;'>
                <div style='font-size:12px; color:#8b949e; margin-bottom:6px;'>
                    LSTM — Last test sample prediction
                </div>
                <div style='display:flex; gap:24px; align-items:center;'>
                    <div><span style='color:#8b949e; font-size:12px;'>Actual</span><br>
                         <b style='font-size:20px;'>&#8377;{lstm_actual_str}</b></div>
                    <div style='font-size:24px; color:{lstm_clr};'>&#8594;</div>
                    <div><span style='color:#8b949e; font-size:12px;'>LSTM Predicted</span><br>
                         <b style='font-size:20px; color:{lstm_clr};'>&#8377;{lstm_pred_str}</b></div>
                    <div style='background:{lstm_clr}22; border:1px solid {lstm_clr};
                         border-radius:6px; padding:4px 12px; color:{lstm_clr}; font-weight:700;'>
                        {lstm_arrow} {lstm_pct_str}%
                    </div>
                </div>
                <div style='font-size:11px; color:#8b949e; margin-top:8px;'>
                    &#128073; Go to &#128302; Forecast tab to see future price predictions
                </div>
            </div>""",
            unsafe_allow_html=True
        )
        st.success("✅ LSTM Training complete!")

    # Show results
    ann_res  = st.session_state.ann_results
    lstm_res = st.session_state.lstm_results

    if ann_res or lstm_res:
        st.markdown('<div class="section-header">Model Performance Metrics</div>', unsafe_allow_html=True)
        metric_cols = st.columns(4)
        metric_labels = ["RMSE", "MAE", "MAPE (%)", "R² Score"]

        results_to_show = {}
        if ann_res:  results_to_show["ANN"]  = compute_model_metrics(ann_res)
        if lstm_res: results_to_show["LSTM"] = compute_model_metrics(lstm_res)

        for i, label in enumerate(metric_labels):
            with metric_cols[i]:
                for model_name, metrics in results_to_show.items():
                    val = metrics.get(label, "N/A")
                    clr = "#58a6ff" if model_name == "ANN" else "#3fb950"
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="label">{model_name} · {label}</div>
                        <div class="value" style="color:{clr}; font-size:20px">{val}</div>
                    </div>""", unsafe_allow_html=True)

        # Prediction charts
        st.markdown('<div class="section-header">Actual vs Predicted</div>', unsafe_allow_html=True)
        fig3 = go.Figure()
        if ann_res:
            fig3.add_trace(go.Scatter(
                y=ann_res["actual"], name="Actual Price",
                line=dict(color="#8b949e", width=2)
            ))
            fig3.add_trace(go.Scatter(
                y=ann_res["predicted"], name="ANN Predicted",
                line=dict(color="#58a6ff", width=2, dash="dot")
            ))
        if lstm_res:
            if not ann_res:
                fig3.add_trace(go.Scatter(
                    y=lstm_res["actual"], name="Actual Price",
                    line=dict(color="#8b949e", width=2)
                ))
            fig3.add_trace(go.Scatter(
                y=lstm_res["predicted"], name="LSTM Predicted",
                line=dict(color="#3fb950", width=2, dash="dot")
            ))
        fig3.update_layout(
            template="plotly_dark", paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
            xaxis_title="Test Samples", yaxis_title="Price",
            height=380, margin=dict(l=0, r=0, t=10, b=0),
            legend=dict(bgcolor="rgba(0,0,0,0)")
        )
        fig3.update_xaxes(gridcolor="#21262d")
        fig3.update_yaxes(gridcolor="#21262d")
        st.plotly_chart(fig3, use_container_width=True)

        # ── ACCURACY VISUALIZATION SECTION ──────────────────────────────────
        st.markdown('<div class="section-header">📊 Accuracy Visualizations</div>', unsafe_allow_html=True)

        st.markdown("""
        <div class="info-box">
            These 3 charts are the standard way to verify a model's accuracy in research papers and presentations.<br>
            <b>Loss Curve</b> → did the model learn properly? &nbsp;|&nbsp;
            <b>Scatter Plot</b> → how close are predictions to reality? &nbsp;|&nbsp;
            <b>Error Distribution</b> → are errors random or biased?
        </div>""", unsafe_allow_html=True)

        viz_tabs = st.tabs(["📉 Loss Curve", "🎯 Scatter Plot", "📊 Error Distribution"])

        # ── 1. LOSS CURVE ────────────────────────────────────────────────────
        with viz_tabs[0]:
            st.markdown("#### Training vs Validation Loss")
            st.markdown("<div style='color:#8b949e; font-size:13px; margin-bottom:12px;'>Shows how the model learned over epochs. Both lines should go down and converge — if val_loss rises while train_loss falls, the model is <b style='color:#f85149;'>overfitting</b>.</div>", unsafe_allow_html=True)

            fig_loss = go.Figure()
            if ann_res and "loss" in ann_res["history"]:
                fig_loss.add_trace(go.Scatter(
                    y=ann_res["history"]["loss"],
                    name="ANN Train Loss",
                    line=dict(color="#58a6ff", width=2)
                ))
                if "val_loss" in ann_res["history"]:
                    fig_loss.add_trace(go.Scatter(
                        y=ann_res["history"]["val_loss"],
                        name="ANN Val Loss",
                        line=dict(color="#58a6ff", width=2, dash="dash")
                    ))
            if lstm_res and "loss" in lstm_res["history"]:
                fig_loss.add_trace(go.Scatter(
                    y=lstm_res["history"]["loss"],
                    name="LSTM Train Loss",
                    line=dict(color="#3fb950", width=2)
                ))
                if "val_loss" in lstm_res["history"]:
                    fig_loss.add_trace(go.Scatter(
                        y=lstm_res["history"]["val_loss"],
                        name="LSTM Val Loss",
                        line=dict(color="#3fb950", width=2, dash="dash")
                    ))

            fig_loss.update_layout(
                template="plotly_dark", paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
                xaxis_title="Epoch", yaxis_title="Loss (MSE)",
                height=380, margin=dict(l=0, r=0, t=10, b=0),
                legend=dict(bgcolor="rgba(0,0,0,0)")
            )
            fig_loss.update_xaxes(gridcolor="#21262d")
            fig_loss.update_yaxes(gridcolor="#21262d")
            st.plotly_chart(fig_loss, use_container_width=True)

            # Interpretation box
            for name, res in [("ANN", ann_res), ("LSTM", lstm_res)]:
                if res and "val_loss" in res["history"]:
                    train_loss = res["history"]["loss"]
                    val_loss   = res["history"]["val_loss"]
                    final_gap  = abs(val_loss[-1] - train_loss[-1])
                    if final_gap < 0.001:
                        verdict = ("✅ Well fitted", "#3fb950", "Train and Val loss converged — the model generalised well.")
                    elif val_loss[-1] > train_loss[-1] * 1.5:
                        verdict = ("⚠️ Slight overfit", "#d29922", "Val loss is higher than train loss — model may be memorising training data.")
                    else:
                        verdict = ("✅ Good fit", "#3fb950", "Reasonable gap between train and val loss.")
                    st.markdown(f"""
                    <div style='background:#161b22; border-left:3px solid {verdict[1]};
                         border-radius:0 8px 8px 0; padding:10px 14px; margin:4px 0; font-size:13px;'>
                        <b style='color:{verdict[1]};'>{name}: {verdict[0]}</b> — {verdict[2]}
                    </div>""", unsafe_allow_html=True)

        # ── 2. SCATTER PLOT ──────────────────────────────────────────────────
        with viz_tabs[1]:
            st.markdown("#### Actual vs Predicted — Scatter Plot")
            st.markdown("<div style='color:#8b949e; font-size:13px; margin-bottom:12px;'>Each dot = one test sample. If dots hug the <b>diagonal line</b> (perfect prediction line), accuracy is high. Spread away from the line = higher error.</div>", unsafe_allow_html=True)

            fig_scatter = go.Figure()

            # Perfect prediction reference line
            all_vals = []
            if ann_res:  all_vals.extend(list(ann_res["actual"]) + list(ann_res["predicted"]))
            if lstm_res: all_vals.extend(list(lstm_res["actual"]) + list(lstm_res["predicted"]))
            if all_vals:
                vmin, vmax = min(all_vals), max(all_vals)
                fig_scatter.add_trace(go.Scatter(
                    x=[vmin, vmax], y=[vmin, vmax],
                    name="Perfect Prediction",
                    line=dict(color="#8b949e", width=1.5, dash="dot"),
                    mode="lines"
                ))

            if ann_res:
                errors    = np.abs(np.array(ann_res["actual"]) - np.array(ann_res["predicted"]))
                max_err   = errors.max() if errors.max() > 0 else 1
                sizes     = 6 + (errors / max_err) * 10   # bigger dot = bigger error
                fig_scatter.add_trace(go.Scatter(
                    x=ann_res["actual"],
                    y=ann_res["predicted"],
                    name="ANN",
                    mode="markers",
                    marker=dict(color="#58a6ff", size=sizes, opacity=0.6,
                                line=dict(width=0.5, color="#1a1a2e"))
                ))
            if lstm_res:
                errors    = np.abs(np.array(lstm_res["actual"]) - np.array(lstm_res["predicted"]))
                max_err   = errors.max() if errors.max() > 0 else 1
                sizes     = 6 + (errors / max_err) * 10
                fig_scatter.add_trace(go.Scatter(
                    x=lstm_res["actual"],
                    y=lstm_res["predicted"],
                    name="LSTM",
                    mode="markers",
                    marker=dict(color="#3fb950", size=sizes, opacity=0.6,
                                line=dict(width=0.5, color="#1a1a2e"))
                ))

            fig_scatter.update_layout(
                template="plotly_dark", paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
                xaxis_title="Actual Price (₹)", yaxis_title="Predicted Price (₹)",
                height=420, margin=dict(l=0, r=0, t=10, b=0),
                legend=dict(bgcolor="rgba(0,0,0,0)")
            )
            fig_scatter.update_xaxes(gridcolor="#21262d")
            fig_scatter.update_yaxes(gridcolor="#21262d")
            st.plotly_chart(fig_scatter, use_container_width=True)

            st.markdown("""
            <div class="info-box">
                💡 <b>How to read this:</b> Dot size = magnitude of prediction error (larger dot = bigger mistake).
                A tight cluster of small dots along the diagonal = highly accurate model.
            </div>""", unsafe_allow_html=True)

        # ── 3. ERROR DISTRIBUTION ────────────────────────────────────────────
        with viz_tabs[2]:
            st.markdown("#### Prediction Error Distribution")
            st.markdown("<div style='color:#8b949e; font-size:13px; margin-bottom:12px;'>Shows how prediction errors are distributed. A <b>narrow bell curve centred at 0</b> means the model makes small, unbiased errors. A wide or shifted curve indicates systematic errors.</div>", unsafe_allow_html=True)

            fig_err = go.Figure()

            if ann_res:
                errors_ann = np.array(ann_res["predicted"]) - np.array(ann_res["actual"])
                fig_err.add_trace(go.Histogram(
                    x=errors_ann, name="ANN Error",
                    marker_color="#58a6ff", opacity=0.65,
                    nbinsx=40,
                    histnorm="probability density"
                ))
            if lstm_res:
                errors_lstm = np.array(lstm_res["predicted"]) - np.array(lstm_res["actual"])
                fig_err.add_trace(go.Histogram(
                    x=errors_lstm, name="LSTM Error",
                    marker_color="#3fb950", opacity=0.65,
                    nbinsx=40,
                    histnorm="probability density"
                ))

            # Zero-error reference line
            fig_err.add_vline(x=0, line_dash="dash", line_color="#d29922",
                              annotation_text="Zero Error", annotation_position="top right")

            fig_err.update_layout(
                barmode="overlay",
                template="plotly_dark", paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
                xaxis_title="Prediction Error (₹)", yaxis_title="Density",
                height=380, margin=dict(l=0, r=0, t=10, b=0),
                legend=dict(bgcolor="rgba(0,0,0,0)")
            )
            fig_err.update_xaxes(gridcolor="#21262d")
            fig_err.update_yaxes(gridcolor="#21262d")
            st.plotly_chart(fig_err, use_container_width=True)

            # Stats table
            err_stats = []
            for name, res in [("ANN", ann_res), ("LSTM", lstm_res)]:
                if res:
                    errs = np.array(res["predicted"]) - np.array(res["actual"])
                    bias = "Overestimates" if errs.mean() > 0.5 else "Underestimates" if errs.mean() < -0.5 else "✅ Unbiased"
                    err_stats.append({
                        "Model":    name,
                        "Mean Error (₹)":   f"{errs.mean():.4f}",
                        "Std Dev (₹)":      f"{errs.std():.4f}",
                        "Max Overpredict":  f"₹{errs.max():.2f}",
                        "Max Underpredict": f"₹{errs.min():.2f}",
                        "Bias":             bias
                    })
            if err_stats:
                st.dataframe(
                    pd.DataFrame(err_stats),
                    use_container_width=True,
                    hide_index=True
                )

            st.markdown("""
            <div class="info-box">
                💡 <b>Mean Error near 0</b> = model has no systematic bias.<br>
                <b>Small Std Dev</b> = errors are consistent and predictable.<br>
                <b>Symmetric distribution</b> = model doesn't consistently over or under-predict.
            </div>""", unsafe_allow_html=True)

    # Compare bar chart
    if compare_btn and ann_res and lstm_res:
        st.markdown('<div class="section-header">Model Comparison</div>', unsafe_allow_html=True)
        ann_m  = compute_model_metrics(ann_res)
        lstm_m = compute_model_metrics(lstm_res)

        metrics_list = ["RMSE", "MAE", "MAPE (%)"]
        ann_vals  = [float(str(ann_m[m]).replace("%","")) for m in metrics_list]
        lstm_vals = [float(str(lstm_m[m]).replace("%","")) for m in metrics_list]

        fig_cmp = go.Figure(data=[
            go.Bar(name="ANN",  x=metrics_list, y=ann_vals,  marker_color="#58a6ff"),
            go.Bar(name="LSTM", x=metrics_list, y=lstm_vals, marker_color="#3fb950")
        ])
        fig_cmp.update_layout(
            barmode="group", template="plotly_dark",
            paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
            height=300, margin=dict(l=0, r=0, t=10, b=0)
        )
        fig_cmp.update_xaxes(gridcolor="#21262d")
        fig_cmp.update_yaxes(gridcolor="#21262d")
        st.plotly_chart(fig_cmp, use_container_width=True)

        best = "LSTM" if lstm_m["RMSE"] < ann_m["RMSE"] else "ANN"
        st.markdown(f"""
        <div class="info-box">
            🏆 <b>{best}</b> performs better on this dataset with lower RMSE.<br>
            LSTM models generally outperform ANN on sequential time-series data because 
            they maintain <b>memory of past patterns</b> through hidden states.
        </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════
# TAB 4 — FORECAST + SIGNAL
# ══════════════════════════════════════════════
with tab4:
    st.markdown('<div class="section-header">Future Price Forecast</div>', unsafe_allow_html=True)

    ann_res  = st.session_state.ann_results
    lstm_res = st.session_state.lstm_results

    if not ann_res and not lstm_res:
        st.warning("⚠️ Please train at least one model in the **Model Training** tab first.")
    else:
        best_model_res = lstm_res if lstm_res else ann_res
        best_model_name = "LSTM" if lstm_res else "ANN"

        future_prices = predict_future(best_model_res, days=forecast_days)
        last_date     = df["Date"].iloc[-1]
        future_dates  = pd.date_range(start=last_date + pd.Timedelta(days=1),
                                      periods=forecast_days, freq="B")

        # Signal
        signal_data = generate_signal(df_ind, ann_res, lstm_res)

        col_sig, col_forecast = st.columns([1, 2])
        with col_sig:
            st.markdown("### 🎯 Trading Signal")
            sig   = signal_data["signal"]
            score = signal_data["confidence"]
            css_class = {"BUY": "signal-buy", "SELL": "signal-sell"}.get(sig, "signal-hold")
            icon  = {"BUY": "🟢 BUY ↑", "SELL": "🔴 SELL ↓", "HOLD": "🟡 HOLD"}.get(sig, "🟡 HOLD")
            st.markdown(f'<div class="{css_class}">{icon}</div>', unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown(f"**Confidence Score:** {score:.1f}%")
            st.progress(int(score))

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("**Signal Breakdown:**")
            for reason in signal_data["reasons"]:
                st.markdown(f"- {reason}")

            st.markdown("<br>", unsafe_allow_html=True)
            target = future_prices[-1] if len(future_prices) > 0 else price
            stop   = price * 0.97 if sig == "BUY" else price * 1.03
            risk   = abs(price - stop)
            reward = abs(target - price)
            rr     = reward / risk if risk > 0 else 0

            st.markdown(f"""
            <div class="metric-card">
                <div class="label">Target Price ({forecast_days}D)</div>
                <div class="value" style="color:#3fb950">₹{target:,.2f}</div>
            </div>
            <div class="metric-card">
                <div class="label">Stop Loss</div>
                <div class="value" style="color:#f85149">₹{stop:,.2f}</div>
            </div>
            <div class="metric-card">
                <div class="label">Risk : Reward</div>
                <div class="value" style="color:#d29922">1 : {rr:.2f}</div>
            </div>""", unsafe_allow_html=True)

        with col_forecast:
            st.markdown(f"### 🔮 {forecast_days}-Day Price Forecast ({best_model_name})")

            hist_n = min(60, len(df))
            hist_dates  = df["Date"].tail(hist_n)
            hist_prices = df["Close"].tail(hist_n)

            fig4 = go.Figure()
            fig4.add_trace(go.Scatter(
                x=hist_dates, y=hist_prices,
                name="Historical", line=dict(color="#8b949e", width=2)
            ))

            # Confidence band
            noise = np.linspace(0, 0.015 * price, forecast_days)
            fig4.add_trace(go.Scatter(
                x=list(future_dates) + list(future_dates[::-1]),
                y=list(future_prices + noise) + list((future_prices - noise)[::-1]),
                fill="toself", fillcolor="rgba(88,166,255,0.1)",
                line=dict(color="rgba(0,0,0,0)"),
                name="Confidence Band"
            ))
            fig4.add_trace(go.Scatter(
                x=future_dates, y=future_prices,
                name=f"{best_model_name} Forecast",
                line=dict(color="#58a6ff", width=2.5, dash="dash"),
                mode="lines+markers",
                marker=dict(size=5)
            ))

            # Connect last real to forecast
            fig4.add_trace(go.Scatter(
                x=[hist_dates.iloc[-1], future_dates[0]],
                y=[hist_prices.iloc[-1], future_prices[0]],
                line=dict(color="#58a6ff", width=1, dash="dot"),
                showlegend=False
            ))

            fig4.update_layout(
                template="plotly_dark", paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
                height=420, margin=dict(l=0, r=0, t=10, b=0),
                legend=dict(bgcolor="rgba(0,0,0,0)")
            )
            fig4.update_xaxes(gridcolor="#21262d")
            fig4.update_yaxes(gridcolor="#21262d")
            st.plotly_chart(fig4, use_container_width=True)

        # Forecast Table
        st.markdown('<div class="section-header">Forecast Table</div>', unsafe_allow_html=True)
        forecast_df = pd.DataFrame({
            "Date": future_dates.strftime("%Y-%m-%d"),
            "Predicted Price": [f"₹{p:,.2f}" for p in future_prices],
            "Change from Today": [f"{'▲' if p > price else '▼'} {abs(p-price)/price*100:.2f}%" for p in future_prices],
            "Expected Signal": ["🟢 BUY" if p > price else "🔴 SELL" for p in future_prices]
        })
        st.dataframe(forecast_df, use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════
# TAB 5 — DATA TABLE
# ══════════════════════════════════════════════
with tab5:
    st.markdown('<div class="section-header">Raw Price Data</div>', unsafe_allow_html=True)
    display_df = df.tail(100).copy()
    display_df["Date"] = display_df["Date"].dt.strftime("%Y-%m-%d")
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    st.markdown('<div class="section-header">Technical Indicators Data</div>', unsafe_allow_html=True)
    ind_cols = ["Date", "Close", "RSI", "MACD", "MACD_signal", "EMA_20", "EMA_50",
                "BB_upper", "BB_lower"]
    available_cols = [c for c in ind_cols if c in df_ind.columns]
    display_ind = df_ind[available_cols].tail(50).copy()
    display_ind["Date"] = display_ind["Date"].dt.strftime("%Y-%m-%d")
    for col in display_ind.columns:
        if col != "Date":
            display_ind[col] = display_ind[col].round(4)
    st.dataframe(display_ind, use_container_width=True, hide_index=True)

    col_dl1, col_dl2 = st.columns(2)
    with col_dl1:
        csv_raw = df.to_csv(index=False)
        st.download_button("⬇️ Download Raw Data", csv_raw, "stock_data.csv", "text/csv")
    with col_dl2:
        csv_ind = df_ind[available_cols].to_csv(index=False)
        st.download_button("⬇️ Download Indicator Data", csv_ind, "indicator_data.csv", "text/csv")

# ─────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#8b949e; font-size:12px; padding: 10px 0">
    Smart Stock Analyzer · Built with Streamlit, TensorFlow, Plotly &nbsp;|&nbsp;
    ANN vs LSTM · Technical Analysis · Future Forecasting
</div>""", unsafe_allow_html=True)