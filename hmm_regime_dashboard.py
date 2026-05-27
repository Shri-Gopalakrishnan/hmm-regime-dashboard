"""
Live Markov Regime Switching Dashboard
=======================================
Real-time volatility regime detection using intraday price data from Yahoo Finance.
Hidden Markov Model classifies each bar into LOW, MED, or HIGH volatility regime
using Bayesian inference — identical model architecture to the Interactive Brokers
version, now accessible without any brokerage account.

Auto-refreshes every 60 seconds during market hours.

Run with: streamlit run hmm_regime_dashboard.py
"""

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings("ignore")

# =============================================================================
# PAGE CONFIG
# =============================================================================
st.set_page_config(
    page_title="HMM Regime Dashboard",
    page_icon="🔴",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp { background-color: #0d1117; color: #c9d1d9; }
    .signal-box { background-color: #161b22; border-radius: 8px; padding: 16px;
                  border: 1px solid #30363d; margin: 8px 0; }
    .hmm-box { background-color: #161b22; border-radius: 8px; padding: 12px;
               border: 1px solid #30363d; font-family: monospace; font-size: 0.85em; }
    h1, h2, h3 { color: #58a6ff; }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# DATA FETCHING
# =============================================================================
@st.cache_data(ttl=300)
def fetch_intraday_data(symbol: str, interval: str = "5m", days: int = 5) -> pd.DataFrame:
    """
    Fetch intraday OHLCV bars from Yahoo Finance.

    Yahoo Finance provides up to 60 days of 1m data and longer for 5m/15m.
    Bar volatility computed as (High - Low) / Close — the Parkinson single-bar
    estimator, same as the Interactive Brokers implementation.

    Parameters
    ----------
    symbol   : ticker e.g. 'SPY', 'QQQ', 'AAPL'
    interval : bar size — '1m', '5m', '15m', '1h'
    days     : lookback in trading days (max 7 for 1m, 60 for 5m+)
    """
    import time
    df = pd.DataFrame()
    for attempt in range(3):
        try:
            end   = datetime.now()
            start = end - timedelta(days=days)
            df = yf.download(
                symbol, start=start, end=end,
                interval=interval, progress=False, auto_adjust=True
            )
            if not df.empty:
                break
            time.sleep(2 * (attempt + 1))
        except Exception:
            if attempt < 2:
                time.sleep(3 * (attempt + 1))
            else:
                st.error(f"Yahoo Finance rate limited. Wait 30 seconds then click Refresh.")
                return pd.DataFrame()

    try:
        if df.empty:
            return pd.DataFrame()

        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
        df.index = pd.to_datetime(df.index).tz_localize(None)

        # Bar volatility: (High - Low) / Close
        # This is the single-bar Parkinson estimator
        # Used as the observable for the HMM emission model
        df['bar_vol'] = (df['High'] - df['Low']) / df['Close']

        # Log return for reference
        df['log_return'] = np.log(df['Close'] / df['Close'].shift(1))

        return df.dropna()

    except Exception as e:
        st.error(f"Error fetching intraday data: {e}")
        return pd.DataFrame()


# =============================================================================
# HIDDEN MARKOV MODEL
# =============================================================================
class MarkovRegime:
    """
    Three-state Hidden Markov Model for bar volatility regime classification.

    This is a direct port of the Interactive Brokers live dashboard HMM,
    adapted to run on batch intraday data rather than a streaming tick feed.
    The mathematical structure is identical.

    States
    ------
    0 = LOW  : calm market, tight bars, low intraday range
    1 = MED  : normal conditions, moderate bar sizes
    2 = HIGH : turbulent market, wide bars, large intraday moves

    Bayesian update per bar
    -----------------------
    1. Prior = transition_matrix.T @ current_belief
    2. Likelihood = Gaussian PDF(bar_vol | regime emission params)
    3. Posterior = prior * likelihood, normalised
    4. Regime = argmax(posterior)

    Calibration
    -----------
    Percentile-based segmentation: bottom 33% → LOW, middle 33% → MED,
    top 33% → HIGH. Emission parameters estimated from each segment.
    Transition matrix estimated from empirical consecutive assignments,
    smoothed with Laplace correction to avoid zero entries.
    """

    STATE_NAMES   = ['LOW',  'MED',  'HIGH']
    STATE_COLORS  = ['#7ee787', '#d29922', '#f85149']
    STATE_LABELS  = ['🟢 LOW', '🟡 MED', '🔴 HIGH']

    def __init__(self):
        self.n_states = 3

        # Prior transition matrix — regimes are sticky
        self.T = np.array([
            [0.90, 0.08, 0.02],
            [0.10, 0.80, 0.10],
            [0.02, 0.08, 0.90]
        ])

        # Emission parameters (overwritten by calibrate)
        self.means = np.array([0.002, 0.005, 0.012])
        self.stds  = np.array([0.001, 0.002, 0.005])

        # Belief state
        self.belief = np.ones(3) / 3
        self.calibrated = False

    def calibrate(self, bar_vols: np.ndarray):
        """
        Estimate emission parameters and transition matrix from historical bars.
        Uses percentile segmentation for initial state assignments.
        """
        vols = bar_vols[bar_vols > 0]
        if len(vols) < 20:
            return

        p33 = np.percentile(vols, 33)
        p67 = np.percentile(vols, 67)

        low_mask  = vols < p33
        med_mask  = (vols >= p33) & (vols < p67)
        high_mask = vols >= p67

        for mask, i in [(low_mask, 0), (med_mask, 1), (high_mask, 2)]:
            if mask.sum() >= 3:
                self.means[i] = vols[mask].mean()
                self.stds[i]  = max(vols[mask].std(), 1e-8)

        # Empirical transition matrix
        assignments = np.zeros(len(vols), dtype=int)
        assignments[vols >= p33]  = 1
        assignments[vols >= p67]  = 2

        counts = np.zeros((3, 3))
        for t in range(1, len(assignments)):
            counts[assignments[t-1], assignments[t]] += 1

        for i in range(3):
            row_sum = counts[i].sum()
            if row_sum > 0:
                self.T[i] = (counts[i] + 0.1) / (row_sum + 0.3)

        self.belief = np.ones(3) / 3
        self.calibrated = True

    def _gaussian_pdf(self, x: float, mean: float, std: float) -> float:
        coeff = 1.0 / (std * np.sqrt(2 * np.pi))
        return max(coeff * np.exp(-0.5 * ((x - mean) / std) ** 2), 1e-300)

    def update(self, bar_vol: float) -> int:
        """Single Bayesian update step."""
        prior = self.T.T @ self.belief
        likelihoods = np.array([
            self._gaussian_pdf(bar_vol, self.means[i], self.stds[i])
            for i in range(3)
        ])
        posterior = prior * likelihoods
        total = posterior.sum()
        self.belief = posterior / total if total > 0 else prior
        return int(np.argmax(self.belief))

    def classify_series(self, bar_vols: np.ndarray) -> np.ndarray:
        """Run HMM over full series, returning regime for each bar."""
        self.calibrate(bar_vols)
        return np.array([self.update(v) for v in bar_vols])

    def get_belief_display(self) -> str:
        """Format current belief state for display."""
        return (f"P(LOW)={self.belief[0]:.2f}  "
                f"P(MED)={self.belief[1]:.2f}  "
                f"P(HIGH)={self.belief[2]:.2f}")


# =============================================================================
# CHARTS
# =============================================================================
def plot_candlestick_regimes(df: pd.DataFrame, regimes: np.ndarray,
                              hmm: MarkovRegime, symbol: str,
                              interval: str) -> go.Figure:
    """
    Candlestick chart with regime-coloured backgrounds.
    Bottom panel shows P(HIGH) regime probability over time.
    """
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        row_heights=[0.72, 0.28],
        vertical_spacing=0.05,
        subplot_titles=[
            f"{symbol} ({interval} bars) — HMM Regime Classification",
            "P(HIGH) Regime Probability"
        ]
    )

    # Candlesticks
    fig.add_trace(go.Candlestick(
        x=df.index,
        open=df['Open'],
        high=df['High'],
        low=df['Low'],
        close=df['Close'],
        increasing_line_color='#7ee787',
        decreasing_line_color='#f85149',
        name=symbol,
        hovertext=[
            f"O:{o:.2f} H:{h:.2f} L:{l:.2f} C:{c:.2f} | Regime: {hmm.STATE_NAMES[r]}"
            for o, h, l, c, r in zip(
                df['Open'], df['High'], df['Low'], df['Close'], regimes
            )
        ],
        hoverinfo='text'
    ), row=1, col=1)

    # Regime background shading
    # Add rectangles for each bar coloured by regime
    for i, (idx, regime) in enumerate(zip(df.index, regimes)):
        color = hmm.STATE_COLORS[regime]
        if i < len(df) - 1:
            next_idx = df.index[i + 1]
        else:
            next_idx = idx + pd.Timedelta(minutes=5)

        fig.add_vrect(
            x0=idx, x1=next_idx,
            fillcolor=color,
            opacity=0.08,
            layer='below',
            line_width=0,
            row=1, col=1
        )

    # P(HIGH) probability series
    hmm_prob = MarkovRegime()
    hmm_prob.calibrate(df['bar_vol'].values)
    probs_high = []
    for v in df['bar_vol'].values:
        hmm_prob.update(v)
        probs_high.append(hmm_prob.belief[2])

    fig.add_trace(go.Scatter(
        x=df.index,
        y=probs_high,
        fill='tozeroy',
        fillcolor='rgba(248,81,73,0.2)',
        line=dict(color='#f85149', width=1.5),
        name='P(HIGH)',
        hovertemplate='%{x}<br>P(HIGH): %{y:.3f}<extra></extra>'
    ), row=2, col=1)

    fig.add_hline(y=0.5, line_color='#d29922', line_width=1,
                  line_dash='dash', row=2, col=1)

    fig.update_layout(
        height=580,
        paper_bgcolor='#0d1117',
        plot_bgcolor='#161b22',
        font=dict(color='#c9d1d9'),
        xaxis_rangeslider_visible=False,
        legend=dict(bgcolor='#161b22', bordercolor='#30363d', borderwidth=1, font=dict(color='#c9d1d9', size=13)),
        margin=dict(l=60, r=40, t=60, b=40)
    )
    fig.update_xaxes(gridcolor='#30363d', showgrid=True)
    fig.update_yaxes(gridcolor='#30363d', showgrid=True)
    return fig


def plot_regime_vol_distribution(df: pd.DataFrame, regimes: np.ndarray,
                                  hmm: MarkovRegime) -> go.Figure:
    """Bar volatility distribution by regime — validates state separation."""
    fig = go.Figure()

    for i, (name, color) in enumerate(zip(hmm.STATE_NAMES, hmm.STATE_COLORS)):
        mask = regimes == i
        if mask.sum() < 2:
            continue
        vals = df.loc[mask, 'bar_vol'].values * 100

        fig.add_trace(go.Histogram(
            x=vals,
            name=name,
            marker_color=color,
            opacity=0.7,
            nbinsx=40,
            hovertemplate=f'{name}<br>Bar vol: %{{x:.3f}}%<br>Count: %{{y}}<extra></extra>'
        ))

    fig.update_layout(
        title='Bar Volatility Distribution by Regime',
        xaxis_title='Bar Volatility (High-Low)/Close (%)',
        yaxis_title='Count',
        barmode='overlay',
        paper_bgcolor='#0d1117',
        plot_bgcolor='#161b22',
        font=dict(color='#c9d1d9'),
        legend=dict(bgcolor='#161b22', bordercolor='#30363d', borderwidth=1, font=dict(color='#c9d1d9', size=13)),
        height=320,
        margin=dict(l=60, r=40, t=50, b=50)
    )
    fig.update_xaxes(gridcolor='#30363d', showgrid=True)
    fig.update_yaxes(gridcolor='#30363d', showgrid=True)
    return fig


def plot_regime_transitions(regimes: np.ndarray, hmm: MarkovRegime) -> go.Figure:
    """Regime sequence over time as a step chart."""
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        y=regimes,
        mode='lines',
        line=dict(color='#58a6ff', width=1, shape='hv'),
        name='Regime',
        hovertemplate='Bar %{x}<br>Regime: %{y}<extra></extra>'
    ))

    fig.update_layout(
        title='Regime Sequence',
        yaxis=dict(
            tickvals=[0, 1, 2],
            ticktext=['LOW', 'MED', 'HIGH'],
            gridcolor='#30363d'
        ),
        paper_bgcolor='#0d1117',
        plot_bgcolor='#161b22',
        font=dict(color='#c9d1d9'),
        height=220,
        margin=dict(l=60, r=40, t=50, b=40),
        showlegend=False
    )
    fig.update_xaxes(gridcolor='#30363d', showgrid=True, title='Bar index')
    return fig


# =============================================================================
# REGIME STATISTICS
# =============================================================================
def compute_regime_stats(df: pd.DataFrame, regimes: np.ndarray,
                          hmm: MarkovRegime) -> pd.DataFrame:
    """Statistics per regime — count, mean vol, return profile."""
    rows = []
    for i, name in enumerate(hmm.STATE_NAMES):
        mask = regimes == i
        if mask.sum() == 0:
            continue

        regime_df = df[mask]
        count     = mask.sum()
        pct_time  = mask.mean() * 100
        mean_vol  = regime_df['bar_vol'].mean() * 100
        mean_ret  = regime_df['log_return'].mean() * 100
        std_ret   = regime_df['log_return'].std() * 100
        sharpe    = (mean_ret / std_ret) if std_ret > 0 else 0

        rows.append({
            'Regime':       name,
            'Time in Regime': f"{pct_time:.1f}%",
            'Bars':           count,
            'Mean Bar Vol':   f"{mean_vol:.3f}%",
            'Mean Return':    f"{mean_ret:.4f}%",
            'Return Std':     f"{std_ret:.4f}%",
            'Bar Sharpe':     f"{sharpe:.2f}"
        })

    return pd.DataFrame(rows)


def compute_transition_matrix_display(regimes: np.ndarray) -> pd.DataFrame:
    """Empirical transition matrix from observed regime sequence."""
    counts = np.zeros((3, 3))
    for t in range(1, len(regimes)):
        counts[regimes[t-1], regimes[t]] += 1

    probs = counts.copy()
    for i in range(3):
        row_sum = counts[i].sum()
        if row_sum > 0:
            probs[i] = counts[i] / row_sum

    labels = ['LOW', 'MED', 'HIGH']
    df = pd.DataFrame(probs, index=labels, columns=labels)
    return df.round(3)


# =============================================================================
# MAIN APP
# =============================================================================
def main():
    st.markdown("""
    <h1 style='font-family: JetBrains Mono, monospace; color: #58a6ff;'>
        🔴 Live HMM Regime Dashboard
    </h1>
    <p style='color: #8b949e; font-size: 0.95em;'>
        Real-time volatility regime detection using a Hidden Markov Model.
        Classifies each bar into LOW, MED, or HIGH regime via Bayesian inference —
        transition matrix prior updated by Gaussian emission likelihood.
        Auto-refreshes every 60 seconds.
    </p>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # Sidebar
    with st.sidebar:
        st.markdown("### ⚙️ Configuration")

        symbol = st.text_input("Ticker", value="SPY").upper()

        interval = st.selectbox(
            "Bar size",
            ["1m", "5m", "15m", "1h"],
            index=1
        )

        days_map = {"1m": 2, "5m": 5, "15m": 14, "1h": 30}
        days = days_map.get(interval, 5)

        st.markdown(f"*Fetching {days} days of {interval} bars*")

        auto_refresh = st.checkbox("Auto-refresh (60s)", value=True)

        st.markdown("---")
        st.markdown("### 📖 Model")
        st.markdown("""
        **Three states**
        - 🟢 LOW — calm, tight bars
        - 🟡 MED — normal conditions
        - 🔴 HIGH — turbulent, wide bars

        **Calibration**
        Percentile segmentation of
        historical bar volatilities.
        Empirical transition matrix
        from observed sequences.

        **Bayesian update**
        ```
        prior    = T.T @ belief
        posterior ∝ likelihood × prior
        regime   = argmax(posterior)
        ```

        **Observable**
        Bar volatility = (H-L)/C
        Single-bar Parkinson estimator.
        """)

        st.markdown("---")
        st.markdown("### 🔗 Data")
        st.markdown("Yahoo Finance — free, no API key")
        st.markdown("Updates every market minute")

        if st.button("🔄 Refresh Now"):
            st.cache_data.clear()
            st.rerun()

    # Auto-refresh
    if auto_refresh:
        st.markdown(
            '<meta http-equiv="refresh" content="60">',
            unsafe_allow_html=True
        )

    # Fetch data
    with st.spinner(f"Fetching {symbol} {interval} bars..."):
        df = fetch_intraday_data(symbol, interval, days)

    if df.empty:
        st.error(f"No intraday data for {symbol}. Try SPY, QQQ, AAPL.")
        return

    # Run HMM
    hmm = MarkovRegime()
    regimes = hmm.classify_series(df['bar_vol'].values)
    df['regime'] = regimes
    df['regime_name'] = [hmm.STATE_NAMES[r] for r in regimes]

    current_regime    = regimes[-1]
    current_vol       = df['bar_vol'].iloc[-1] * 100
    current_close     = df['Close'].iloc[-1]
    prev_close        = df['Close'].iloc[-2]
    price_change_pct  = (current_close - prev_close) / prev_close * 100

    # Metric row
    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric(symbol, f"${current_close:.2f}",
                  delta=f"{price_change_pct:.2f}%")
    with col2:
        st.metric("Current Bar Vol",  f"{current_vol:.3f}%")
    with col3:
        label = hmm.STATE_LABELS[current_regime]
        st.metric("Current Regime", label)
    with col4:
        confidence = f"{hmm.belief[current_regime]*100:.0f}%"
        st.metric("Confidence", confidence)
    with col5:
        high_pct = f"{(regimes == 2).mean()*100:.1f}%"
        st.metric("Time in HIGH", high_pct)

    st.markdown("---")

    # Signal box
    regime_name  = hmm.STATE_NAMES[current_regime]
    regime_color = hmm.STATE_COLORS[current_regime]

    if current_regime == 2:
        signal = "HIGH VOLATILITY — wide bars, turbulent conditions. Mean reversion strategies favoured."
    elif current_regime == 1:
        signal = "NORMAL VOLATILITY — standard conditions. Monitor for regime transition."
    else:
        signal = "LOW VOLATILITY — calm market. Momentum strategies favoured. Watch for vol expansion."

    st.markdown(f"""
    <div class='signal-box'>
        <span style='color:#8b949e; font-size:0.85em;'>REGIME SIGNAL</span><br>
        <span style='color:{regime_color}; font-weight:bold; font-size:1.3em;'>
            {regime_name}
        </span>
        &nbsp;&nbsp;
        <span style='color:#c9d1d9;'>{signal}</span>
        <br><br>
        <div class='hmm-box'>
            Belief state: {hmm.get_belief_display()}<br>
            Last bar: {df.index[-1].strftime('%Y-%m-%d %H:%M')} &nbsp;|&nbsp;
            {len(df)} bars &nbsp;|&nbsp;
            Calibrated: {'✅' if hmm.calibrated else '⚠️'}
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Main candlestick chart
    st.plotly_chart(
        plot_candlestick_regimes(df, regimes, hmm, symbol, interval),
        use_container_width=True
    )

    # Analysis row
    col_left, col_right = st.columns(2)

    with col_left:
        st.plotly_chart(
            plot_regime_vol_distribution(df, regimes, hmm),
            use_container_width=True
        )

    with col_right:
        st.plotly_chart(
            plot_regime_transitions(regimes, hmm),
            use_container_width=True
        )

    # Regime statistics
    st.markdown("### Regime Statistics")

    stats_df = compute_regime_stats(df, regimes, hmm)
    st.dataframe(stats_df, use_container_width=True, hide_index=True)

    # Transition matrix
    st.markdown("### Empirical Transition Matrix")
    st.markdown("""
    <span style='color:#8b949e; font-size:0.85em;'>
    Row = current regime, Column = next regime.
    Diagonal values close to 1 confirm regime stickiness —
    once in a regime you tend to stay there.
    </span>
    """, unsafe_allow_html=True)

    trans_df = compute_transition_matrix_display(regimes)
    st.dataframe(trans_df, use_container_width=True)

    # Raw data
    with st.expander("📊 Raw Data (last 50 bars)"):
        display = df[['Open', 'High', 'Low', 'Close',
                       'bar_vol', 'regime_name']].tail(50).copy()
        display.columns = ['Open', 'High', 'Low', 'Close', 'Bar Vol', 'Regime']
        display['Bar Vol'] = display['Bar Vol'].apply(lambda x: f"{x*100:.3f}%")
        st.dataframe(display, use_container_width=True)

    # Footer
    st.markdown("---")
    st.markdown(f"""
    <div style='color:#8b949e; font-size:0.8em;'>
    <strong>Model:</strong> 3-state Hidden Markov Model with Gaussian emissions.
    Observable = bar volatility (High-Low)/Close, the single-bar Parkinson estimator.
    Calibrated from historical bars using percentile segmentation and empirical
    transition matrix estimation with Laplace smoothing.<br><br>
    <strong>Auto-refresh:</strong> Page reloads every 60 seconds when enabled.
    New bars appear as Yahoo Finance updates intraday data.<br><br>
    <strong>Data:</strong> Yahoo Finance via yfinance — free, no API key required.
    Currently showing {len(df)} × {interval} bars for {symbol}.
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
