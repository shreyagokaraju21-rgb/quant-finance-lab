"""pages/factor_model.py — Fama-French 4-Factor Attribution"""

import streamlit as st
import plotly.graph_objects as go
import numpy as np
from utils.finance import (
    expected_return_ff4, factor_attribution,
    portfolio_variance_ff4, information_ratio,
    FACTOR_PREMIUMS, FACTOR_VOLS, t_stat,
)

DARK  = "#0d0f14"
GRID  = "rgba(255,255,255,0.05)"
ACCENT = "#4af4a4"
BLUE   = "#7b8ff7"
AMBER  = "#f4a94a"
RED    = "#f46a6a"
MUTED  = "#7a8499"
BAR_COLORS = [BLUE, ACCENT, AMBER, RED, ACCENT, MUTED]

# Approximate OLS standard errors for t-stat display
BETA_SES = {"MKT": 0.08, "SMB": 0.12, "HML": 0.11, "MOM": 0.13, "alpha": 0.02}


def render():
    st.markdown("## 📐 Fama-French 4-Factor Model")
    st.markdown(
        "<div class='formula-box'>"
        "R_i − R_f = α + β_MKT(R_m − R_f) + β_SMB·SMB + β_HML·HML + β_MOM·MOM + ε"
        "<br>E[R] = R_f + α + Σ β_k · λ_k"
        "</div>",
        unsafe_allow_html=True,
    )

    # ── Controls ─────────────────────────────────────────────────────────────
    c1, c2 = st.columns(2)
    with c1:
        b_mkt = st.slider("Market Beta (β_MKT)", 0.3, 2.0, 1.0, 0.05)
        b_smb = st.slider("Size (SMB) Exposure", -1.0, 1.5, 0.30, 0.05)
        rf    = st.slider("Risk-Free Rate (%)", 0.0, 8.0, 5.25, 0.05) / 100
    with c2:
        b_hml = st.slider("Value (HML) Exposure", -1.0, 1.5, 0.20, 0.05)
        b_mom = st.slider("Momentum Exposure",    -1.0, 1.5, 0.15, 0.05)
        alpha = st.slider("Alpha (annualised %)", -5.0, 10.0, 2.0, 0.25) / 100

    residual_vol = 0.08  # assumed idiosyncratic volatility

    # ── Compute ──────────────────────────────────────────────────────────────
    exp_ret  = expected_return_ff4(b_mkt, b_smb, b_hml, b_mom, alpha, rf)
    port_var = portfolio_variance_ff4(b_mkt, b_smb, b_hml, b_mom, residual_vol)
    port_vol = port_var ** 0.5
    syst_var = port_var - residual_vol ** 2
    r2       = syst_var / port_var
    te       = residual_vol
    ir       = information_ratio(alpha, te)
    attr     = factor_attribution(b_mkt, b_smb, b_hml, b_mom, alpha, rf)

    # ── Top Metrics ───────────────────────────────────────────────────────────
    st.markdown("---")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Expected Return", f"{exp_ret*100:.2f}%")
    m2.metric("Portfolio Vol",   f"{port_vol*100:.2f}%")
    m3.metric("Info Ratio (IR)", f"{ir:.2f}")
    m4.metric("R² (factor fit)", f"{r2*100:.1f}%")

    st.markdown("---")

    # ── Factor Cards ─────────────────────────────────────────────────────────
    st.markdown("**Factor Exposures & t-statistics**")
    factors = [
        ("Market",   "MKT", b_mkt),
        ("Size",     "SMB", b_smb),
        ("Value",    "HML", b_hml),
        ("Momentum", "MOM", b_mom),
    ]
    cols = st.columns(4)
    for col, (name, key, beta) in zip(cols, factors):
        ts  = t_stat(beta, BETA_SES[key])
        sig = "★" if abs(ts) > 2 else ""
        col.metric(
            label=f"{name} (β)",
            value=f"{beta:.2f}",
            delta=f"t = {ts:.2f} {sig}",
        )

    # Alpha card
    a1, a2, a3 = st.columns(3)
    ts_alpha = t_stat(alpha, BETA_SES["alpha"])
    a1.metric("Alpha (α)", f"{alpha*100:.2f}%", delta=f"t = {ts_alpha:.2f} {'★' if abs(ts_alpha)>2 else ''}")
    a2.metric("Residual Vol", f"{residual_vol*100:.1f}%", delta="idiosyncratic")
    a3.metric("Tracking Error", f"{te*100:.1f}%")

    st.markdown("---")

    # ── Attribution Bar Chart ─────────────────────────────────────────────────
    labels = list(attr.keys())
    values = list(attr.values())

    fig = go.Figure(go.Bar(
        x=labels, y=values,
        marker_color=[BLUE, ACCENT, AMBER, RED, ACCENT, MUTED],
        marker_line_width=0,
        text=[f"{v:.2f}%" for v in values],
        textposition="outside",
        textfont=dict(color="#e8edf5", size=10),
    ))
    fig.update_layout(
        title="Factor Return Attribution (annualised %)",
        paper_bgcolor=DARK, plot_bgcolor=DARK,
        font=dict(family="IBM Plex Mono", color="#e8edf5", size=11),
        xaxis=dict(gridcolor=GRID, zerolinecolor=GRID),
        yaxis=dict(title="Contribution (%)", gridcolor=GRID, zerolinecolor=GRID),
        height=320, margin=dict(l=50, r=20, t=50, b=40),
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Sensitivity table ─────────────────────────────────────────────────────
    with st.expander("Beta sensitivity — how each 0.1 change in β affects expected return"):
        rows = []
        for name, key, beta in factors:
            delta = FACTOR_PREMIUMS[key] * 0.1 * 100
            rows.append({"Factor": name, "Current β": f"{beta:.2f}", "λ (premium)": f"{FACTOR_PREMIUMS[key]*100:.1f}%",
                          "ΔE[R] per +0.1β": f"+{delta:.2f}%"})
        import pandas as pd
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
