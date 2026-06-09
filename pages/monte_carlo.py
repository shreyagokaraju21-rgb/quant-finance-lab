"""pages/monte_carlo.py — GBM Monte Carlo Simulation"""

import streamlit as st
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from utils.finance import simulate_gbm, terminal_stats

DARK   = "#0d0f14"
GRID   = "rgba(255,255,255,0.05)"
ACCENT = "#4af4a4"
BLUE   = "#7b8ff7"
AMBER  = "#f4a94a"
RED    = "#f46a6a"

# Transparent path trace colors — must be rgba strings, NOT hex
ACCENT_T = "rgba(74,244,164,0.15)"
BLUE_T   = "rgba(123,143,247,0.15)"
AMBER_T  = "rgba(244,169,74,0.15)"
RED_T    = "rgba(244,106,106,0.12)"


def render():
    st.markdown("## 🎲 Monte Carlo — GBM Path Simulation")
    st.markdown(
        "<div class='formula-box'>"
        "<b style='color:#7b8ff7'>S(T) = S₀ · exp((μ − σ²/2)·T + σ√T · Z)</b>"
        "&nbsp;&nbsp;|&nbsp;&nbsp;Z ~ N(0,1)&nbsp;&nbsp;|&nbsp;&nbsp;Itô discretisation, dt = 1/252"
        "</div>",
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        mu = st.slider("Annual Return μ (%)", -5.0, 30.0, 12.0, 0.5) / 100
    with col2:
        sigma = st.slider("Volatility σ (%)", 5.0, 60.0, 22.0, 0.5) / 100
    with col3:
        T = st.slider("Horizon (years)", 1, 30, 10, 1)
    with col4:
        n_paths = st.selectbox("Simulations", [500, 2000, 5000, 10000], index=1)

    run = st.button("▶ Run Simulation", type="primary", use_container_width=True)

    if run or "mc_paths" not in st.session_state:
        with st.spinner("Simulating paths…"):
            paths = simulate_gbm(mu=mu, sigma=sigma, T=T, n_paths=n_paths)
            st.session_state["mc_paths"] = paths
    else:
        paths = st.session_state["mc_paths"]

    stats = terminal_stats(paths)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Median Terminal", f"{stats['median']:.2f}x")
    m2.metric("P10 (Bear Case)", f"{stats['p10']:.2f}x")
    m3.metric("P90 (Bull Case)", f"{stats['p90']:.2f}x")
    m4.metric("Prob > 0", f"{stats['prob_pos']*100:.1f}%")
    m5.metric("95% CVaR (loss)", f"{stats['cvar_95']*100:.1f}%")

    st.markdown("---")

    display = min(120, n_paths)
    t_axis  = np.linspace(0, T, paths.shape[1])
    trace_colors = [ACCENT_T, BLUE_T, AMBER_T, RED_T]

    fig = go.Figure()
    for i in range(display):
        c = trace_colors[min(3, int(i / (display / 4)))]
        fig.add_trace(go.Scatter(
            x=t_axis,
            y=paths[i],
            mode="lines",
            line=dict(width=0.6, color=c),
            showlegend=False,
            hoverinfo="skip",
        ))

    for pct, lbl, col in [(10, "P10", RED), (50, "Median", ACCENT), (90, "P90", AMBER)]:
        idx = int(np.abs(paths[:, -1] - np.percentile(paths[:, -1], pct)).argmin())
        fig.add_trace(go.Scatter(
            x=t_axis,
            y=paths[idx],
            mode="lines",
            name=lbl,
            line=dict(width=2.5, color=col),
        ))

    fig.update_layout(
        title="Simulated Price Paths",
        paper_bgcolor=DARK,
        plot_bgcolor=DARK,
        font=dict(family="IBM Plex Mono", color="#e8edf5", size=11),
        xaxis=dict(title="Years", gridcolor=GRID, zerolinecolor=GRID),
        yaxis=dict(title="Portfolio Value (S₀ = 1)", gridcolor=GRID, zerolinecolor=GRID),
        legend=dict(bgcolor="rgba(0,0,0,0)", borderwidth=0),
        height=360,
        margin=dict(l=50, r=20, t=40, b=40),
    )
    st.plotly_chart(fig, use_container_width=True)

    fig2 = px.histogram(
        x=paths[:, -1],
        nbins=60,
        labels={"x": "Terminal Value", "y": "Count"},
        title="Terminal Value Distribution",
        color_discrete_sequence=[BLUE],
    )
    for pct_val, col, lbl in [
        (stats["p10"],    RED,    "P10"),
        (stats["median"], ACCENT, "Median"),
        (stats["p90"],    AMBER,  "P90"),
    ]:
        fig2.add_vline(
            x=pct_val,
            line_width=1.5,
            line_dash="dash",
            line_color=col,
            annotation_text=lbl,
            annotation_font_color=col,
            annotation_font_size=10,
        )
    fig2.update_layout(
        paper_bgcolor=DARK,
        plot_bgcolor=DARK,
        font=dict(family="IBM Plex Mono", color="#e8edf5", size=11),
        xaxis=dict(gridcolor=GRID),
        yaxis=dict(gridcolor=GRID),
        height=300,
        margin=dict(l=50, r=20, t=40, b=40),
        showlegend=False,
    )
    st.plotly_chart(fig2, use_container_width=True)
