"""
pages/ml_backtester.py
Rolling ML backtest on synthetic accounting data.
Replicates the 'Virtue of Complexity' result (Kelly, Malamud & Zhou 2024):
    higher-complexity models → better OOS performance.
"""

import streamlit as st
import plotly.graph_objects as go
import numpy as np
from utils.finance import generate_synthetic_returns, rolling_backtest, MODEL_REGISTRY

DARK  = "#0d0f14"
GRID  = "rgba(255,255,255,0.05)"
ACCENT = "#4af4a4"
BLUE   = "#7b8ff7"
AMBER  = "#f4a94a"
RED    = "#f46a6a"
MODEL_COLORS = [RED, BLUE, AMBER, ACCENT, "#c084fc"]


def render():
    st.markdown("## 🤖 ML Return Prediction Backtester")
    st.markdown(
        "<div class='formula-box'>"
        "<b style='color:#7b8ff7'>Virtue of Complexity — Kelly, Malamud &amp; Zhou (2024)</b>"
        "<br>In the p ≫ n regime (params &gt; data), regularised models outperform OLS OOS."
        "<br>R²_OOS ↑ as model complexity ↑ &nbsp;|&nbsp; L/S portfolios built from model rankings"
        "</div>",
        unsafe_allow_html=True,
    )

    # ── Controls ─────────────────────────────────────────────────────────────
    c1, c2, c3 = st.columns(3)
    with c1:
        n_firms    = st.slider("Number of Firms (N)", 100, 500, 300, 50)
        n_years    = st.slider("Total Years",         25,  50,  30,   5)
    with c2:
        train_yrs  = st.slider("Training Window (yrs)", 10, 25, 20, 5)
        n_ls       = st.slider("L/S Portfolio Size",     5, 50, 30,  5)
    with c3:
        sig_str    = st.slider("Signal Strength",    0.01, 0.10, 0.04, 0.005)
        rf         = st.slider("Risk-Free Rate (%)", 0.0, 7.0, 5.25, 0.05) / 100

    models_to_run = st.multiselect(
        "Select models",
        list(MODEL_REGISTRY.keys()),
        default=list(MODEL_REGISTRY.keys()),
    )

    run = st.button("▶ Run Backtest", type="primary", use_container_width=True)

    if run or "bt_results" not in st.session_state or st.session_state.get("bt_config") != (n_firms, n_years, train_yrs, sig_str):
        with st.spinner("Training models and running rolling backtest…"):
            X, y = generate_synthetic_returns(n_firms=n_firms, n_years=n_years, signal_strength=sig_str)
            results = {}
            for name in models_to_run:
                results[name] = rolling_backtest(
                    X, y,
                    train_years=train_yrs,
                    n_firms=n_firms,
                    model_fn=MODEL_REGISTRY[name],
                    n_long_short=n_ls,
                    rf_annual=rf,
                )
            st.session_state["bt_results"] = results
            st.session_state["bt_config"]  = (n_firms, n_years, train_yrs, sig_str)
    else:
        results = st.session_state["bt_results"]

    if not results:
        st.info("Select at least one model and click Run Backtest.")
        return

    # ── Summary Metrics Table ────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("**Model Comparison — Out-of-Sample**")

    cols_header = st.columns([2, 1, 1, 1, 1, 1])
    for col, hdr in zip(cols_header, ["Model", "Ann. Return", "Volatility", "Sharpe", "Win Rate", "Cum. Return"]):
        col.markdown(f"<span style='font-size:10px;color:#7a8499;letter-spacing:0.08em;text-transform:uppercase'>{hdr}</span>", unsafe_allow_html=True)

    for i, (name, res) in enumerate(results.items()):
        col_color = MODEL_COLORS[i % len(MODEL_COLORS)]
        row = st.columns([2, 1, 1, 1, 1, 1])
        row[0].markdown(f"<span style='color:{col_color};font-size:12px'>■</span> {name}", unsafe_allow_html=True)
        row[1].markdown(f"**{res['mean_return']*100:.2f}%**")
        row[2].markdown(f"{res['vol']*100:.2f}%")
        sr_color = "#4af4a4" if res["sharpe"] > 1.0 else "#f4a94a" if res["sharpe"] > 0.5 else "#f46a6a"
        row[3].markdown(f"<span style='color:{sr_color};font-weight:500'>{res['sharpe']:.2f}</span>", unsafe_allow_html=True)
        row[4].markdown(f"{res['win_rate']*100:.0f}%")
        cum_col = "#4af4a4" if res["cumulative"] > 0 else "#f46a6a"
        row[5].markdown(f"<span style='color:{cum_col}'>{res['cumulative']*100:.1f}%</span>", unsafe_allow_html=True)

    st.markdown("---")

    # ── Annual Returns Chart ──────────────────────────────────────────────────
    fig = go.Figure()
    for i, (name, res) in enumerate(results.items()):
        fig.add_trace(go.Scatter(
            x=res["test_years"],
            y=[r * 100 for r in res["annual_returns"]],
            mode="lines+markers",
            name=name,
            line=dict(width=2, color=MODEL_COLORS[i % len(MODEL_COLORS)]),
            marker=dict(size=4),
        ))
    fig.add_hline(y=0, line_color="rgba(255,255,255,0.2)", line_width=1)
    fig.update_layout(
        title="Annual L/S Returns by Model (out-of-sample)",
        paper_bgcolor=DARK, plot_bgcolor=DARK,
        font=dict(family="IBM Plex Mono", color="#e8edf5", size=11),
        xaxis=dict(title="Year", gridcolor=GRID, zerolinecolor=GRID),
        yaxis=dict(title="L/S Return (%)", gridcolor=GRID, zerolinecolor=GRID),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=10)),
        height=340, margin=dict(l=50, r=20, t=50, b=40),
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Sharpe Bar Chart — Virtue of Complexity ────────────────────────────────
    model_names = list(results.keys())
    sharpes = [results[n]["sharpe"] for n in model_names]

    fig2 = go.Figure(go.Bar(
        x=model_names,
        y=sharpes,
        marker_color=[MODEL_COLORS[i % len(MODEL_COLORS)] for i in range(len(model_names))],
        marker_line_width=0,
        text=[f"{s:.2f}" for s in sharpes],
        textposition="outside",
        textfont=dict(color="#e8edf5", size=10),
    ))
    fig2.add_hline(y=1.0, line_color=AMBER, line_dash="dash", line_width=1.5,
                   annotation_text="Target: SR = 1.0", annotation_font_color=AMBER, annotation_font_size=10)
    fig2.update_layout(
        title="Sharpe Ratio by Model — Virtue of Complexity",
        paper_bgcolor=DARK, plot_bgcolor=DARK,
        font=dict(family="IBM Plex Mono", color="#e8edf5", size=11),
        xaxis=dict(gridcolor=GRID),
        yaxis=dict(title="Sharpe Ratio", gridcolor=GRID, zerolinecolor=GRID),
        height=300, margin=dict(l=50, r=20, t=50, b=40),
    )
    st.plotly_chart(fig2, use_container_width=True)

    # ── Cumulative Return ─────────────────────────────────────────────────────
    with st.expander("Cumulative return curves"):
        fig3 = go.Figure()
        for i, (name, res) in enumerate(results.items()):
            cum = np.cumprod(1 + np.array(res["annual_returns"]))
            fig3.add_trace(go.Scatter(
                x=res["test_years"], y=cum,
                mode="lines", name=name,
                line=dict(width=2, color=MODEL_COLORS[i % len(MODEL_COLORS)]),
            ))
        fig3.update_layout(
            paper_bgcolor=DARK, plot_bgcolor=DARK,
            font=dict(family="IBM Plex Mono", color="#e8edf5", size=10),
            xaxis=dict(title="Year", gridcolor=GRID),
            yaxis=dict(title="Cumulative Return (×)", gridcolor=GRID),
            legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=10)),
            height=280, margin=dict(l=50, r=20, t=20, b=40),
        )
        st.plotly_chart(fig3, use_container_width=True)
