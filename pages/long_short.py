"""pages/long_short.py — Market-Neutral Long-Short Strategy Analytics"""

import streamlit as st
import plotly.graph_objects as go
import numpy as np
from utils.finance import ls_portfolio

DARK  = "#0d0f14"
GRID  = "rgba(255,255,255,0.05)"
ACCENT = "#4af4a4"
BLUE   = "#7b8ff7"
AMBER  = "#f4a94a"
RED    = "#f46a6a"


def render():
    st.markdown("## ⚡ Market-Neutral Long-Short Strategy")
    st.markdown(
        "<div class='formula-box'>"
        "P&amp;L = (R_long − R_short) × leverage"
        "<br>σ_LS = lev × √(σ_l² + σ_s² − 2ρσ_lσ_s)"
        "<br>SR = (P&amp;L − R_f) / σ_LS"
        "&nbsp;&nbsp;|&nbsp;&nbsp;α = P&amp;L − R_f − β_net × (R_m − R_f)"
        "</div>",
        unsafe_allow_html=True,
    )

    # ── Controls ─────────────────────────────────────────────────────────────
    c1, c2, c3 = st.columns(3)
    with c1:
        long_ret  = st.slider("Long Leg Return (%)",   5.0,  35.0, 18.0, 0.5) / 100
        short_ret = st.slider("Short Leg Return (%)",  -5.0, 20.0,  4.0, 0.5) / 100
    with c2:
        long_vol  = st.slider("Long Leg Volatility (%)", 10.0, 50.0, 24.0, 0.5) / 100
        corr      = st.slider("Correlation ρ",           0.0,  0.95,  0.4, 0.01)
    with c3:
        leverage  = st.slider("Leverage",      1.0, 4.0, 1.5, 0.1)
        rf        = st.slider("Risk-Free (%)", 0.0, 7.0, 5.25, 0.05) / 100

    short_vol = long_vol * 0.9   # assume short leg slightly less volatile

    stats = ls_portfolio(long_ret, short_ret, long_vol, short_vol, corr, leverage, rf)

    # ── Metrics ───────────────────────────────────────────────────────────────
    st.markdown("---")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("L/S Return",   f"{stats['pnl']*100:.2f}%",  delta="market-neutral")
    m2.metric("L/S Sharpe",   f"{stats['sharpe']:.2f}",   delta="> 1.0 target")
    m3.metric("L/S Volatility", f"{stats['vol']*100:.2f}%")
    m4.metric("CAPM Alpha",   f"{stats['alpha']*100:.2f}%")

    st.markdown("---")

    # ── Leg breakdown ─────────────────────────────────────────────────────────
    lc, sc = st.columns(2)
    with lc:
        st.markdown(f"<div class='metric-card'><div class='metric-label'>▲ Long Leg</div>"
                    f"<div class='metric-val green'>{long_ret*100:.1f}%</div>"
                    f"<div style='color:#7a8499;font-size:11px;margin-top:4px'>"
                    f"Vol {long_vol*100:.1f}% · Sharpe {stats['long_sharpe']:.2f}</div></div>",
                    unsafe_allow_html=True)
    with sc:
        st.markdown(f"<div class='metric-card'><div class='metric-label'>▼ Short Leg (P&L)</div>"
                    f"<div class='metric-val red'>{-short_ret*100:.1f}%</div>"
                    f"<div style='color:#7a8499;font-size:11px;margin-top:4px'>"
                    f"Vol {short_vol*100:.1f}% · Sharpe {stats['short_sharpe']:.2f}</div></div>",
                    unsafe_allow_html=True)

    # ── Risk-Return Scatter (Efficiency Frontier view) ────────────────────────
    points = [
        {"label": "Long Leg",    "vol": long_vol*100,       "ret": long_ret*100,      "color": ACCENT, "size": 14},
        {"label": "Short P&L",   "vol": short_vol*100,      "ret": -short_ret*100,    "color": RED,    "size": 14},
        {"label": "L/S Strategy","vol": stats["vol"]*100,   "ret": stats["pnl"]*100,  "color": AMBER,  "size": 20},
        {"label": "Risk-Free",   "vol": 0.0,                "ret": rf*100,            "color": "#7a8499","size": 10},
    ]

    fig = go.Figure()
    for p in points:
        fig.add_trace(go.Scatter(
            x=[p["vol"]], y=[p["ret"]],
            mode="markers+text",
            name=p["label"],
            text=[p["label"]],
            textposition="top center",
            textfont=dict(size=10, color=p["color"]),
            marker=dict(size=p["size"], color=p["color"], line=dict(width=0)),
        ))

    # Capital Market Line
    max_vol = max(p["vol"] for p in points) * 1.1
    fig.add_trace(go.Scatter(
        x=[0, max_vol],
        y=[rf*100, rf*100 + (stats["pnl"] - rf) / stats["vol"] * max_vol / 100 * 100],
        mode="lines", name="CML",
        line=dict(color=AMBER, width=1, dash="dot"),
    ))

    fig.update_layout(
        title="Risk-Return Frontier",
        paper_bgcolor=DARK, plot_bgcolor=DARK,
        font=dict(family="IBM Plex Mono", color="#e8edf5", size=11),
        xaxis=dict(title="Volatility (σ %)", gridcolor=GRID, zerolinecolor=GRID, range=[-1, max_vol+2]),
        yaxis=dict(title="Expected Return (%)", gridcolor=GRID, zerolinecolor=GRID),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=10)),
        height=360, margin=dict(l=50, r=20, t=50, b=40),
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Leverage sensitivity ──────────────────────────────────────────────────
    with st.expander("Leverage sensitivity — Sharpe vs leverage"):
        levs   = np.arange(1.0, 4.1, 0.1)
        sharpes = [ls_portfolio(long_ret, short_ret, long_vol, short_vol, corr, l, rf)["sharpe"] for l in levs]
        returns = [ls_portfolio(long_ret, short_ret, long_vol, short_vol, corr, l, rf)["pnl"] * 100 for l in levs]

        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(x=levs, y=sharpes, mode="lines", name="Sharpe", line=dict(color=AMBER, width=2)))
        fig3.add_trace(go.Scatter(x=levs, y=returns, mode="lines", name="Return %", line=dict(color=ACCENT, width=2), yaxis="y2"))
        fig3.update_layout(
            paper_bgcolor=DARK, plot_bgcolor=DARK,
            font=dict(family="IBM Plex Mono", color="#e8edf5", size=10),
            xaxis=dict(title="Leverage", gridcolor=GRID),
            yaxis=dict(title="Sharpe Ratio", gridcolor=GRID, titlefont=dict(color=AMBER)),
            yaxis2=dict(title="Return (%)", overlaying="y", side="right", titlefont=dict(color=ACCENT), tickfont=dict(color=ACCENT)),
            legend=dict(bgcolor="rgba(0,0,0,0)"),
            height=260, margin=dict(l=50, r=60, t=20, b=40),
        )
        st.plotly_chart(fig3, use_container_width=True)
