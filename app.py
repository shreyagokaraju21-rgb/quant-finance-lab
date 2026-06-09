"""
Quant Finance Lab — Streamlit Dashboard
Monte Carlo · Factor Model · Long-Short · ML Backtester
"""

import streamlit as st

st.set_page_config(
    page_title="Quant Finance Lab",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&display=swap');
    html, body, [class*="css"] { font-family: 'IBM Plex Mono', monospace; }
    .formula-box {
        background: #1a2030; border-left: 2px solid #7b8ff7;
        border-radius: 0 6px 6px 0; padding: 12px 16px;
        font-family: 'IBM Plex Mono', monospace; font-size: 12px;
        color: #b0b8cc; margin-bottom: 12px; line-height: 1.8;
    }
</style>
""", unsafe_allow_html=True)

st.sidebar.markdown("## 📈 Quant Finance Lab")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigate",
    ["🎲 Monte Carlo", "📐 Factor Model", "⚡ Long-Short Strategy", "🤖 ML Backtester", "📚 Formulas"],
    label_visibility="collapsed",
)
st.sidebar.markdown("---")
st.sidebar.markdown(
    "<small style='color:#4a5368'>GBM · Fama-French · Kelly et al. (2024)</small>",
    unsafe_allow_html=True,
)

if page == "🎲 Monte Carlo":
    from pages.monte_carlo import render
    render()
elif page == "📐 Factor Model":
    from pages.factor_model import render
    render()
elif page == "⚡ Long-Short Strategy":
    from pages.long_short import render
    render()
elif page == "🤖 ML Backtester":
    from pages.ml_backtester import render
    render()
elif page == "📚 Formulas":
    from pages.formulas import render
    render()
