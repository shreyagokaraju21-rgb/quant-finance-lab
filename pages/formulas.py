"""pages/formulas.py — Financial Formulas Reference"""

import streamlit as st


def render():
    st.markdown("## 📚 Formula Reference")

    formulas = [
        ("Geometric Brownian Motion (GBM)",
         "dS = μS dt + σS dW\n"
         "S(T) = S₀ · exp((μ − σ²/2)T + σ√T · Z)\n"
         "Z ~ N(0,1)  |  Itô correction term: −σ²/2",
         "Foundation of Black-Scholes pricing and Monte Carlo simulation. The −σ²/2 Itô correction prevents log-return overestimation under Jensen's inequality."),

        ("Fama-French + Carhart 4-Factor Model",
         "R_i − R_f = α + β_MKT(R_m − R_f) + β_SMB·SMB + β_HML·HML + β_MOM·MOM + ε\n"
         "E[R] = R_f + α + Σ β_k · λ_k\n"
         "Historical premiums: λ_MKT≈7.0%, λ_SMB≈2.2%, λ_HML≈3.5%, λ_MOM≈8.0%",
         "Standard academic framework for risk-adjusting returns. Alpha (α) is the return unexplained by factor exposures — what your ML models are trying to predict."),

        ("Sharpe & Risk-Adjusted Return Metrics",
         "SR = (R_p − R_f) / σ_p\n"
         "Sortino = (R_p − R_f) / σ_downside\n"
         "Calmar  = R_ann / |Max Drawdown|\n"
         "IR      = α / Tracking Error",
         "Sharpe penalises all volatility equally; Sortino only penalises downside. IR measures alpha efficiency."),

        ("Market-Neutral Long-Short Portfolio",
         "P&L     = (R_long − R_short) × leverage\n"
         "σ_L/S   = lev × √(σ_l² + σ_s² − 2ρσ_lσ_s)\n"
         "SR      = (P&L − R_f) / σ_L/S\n"
         "CAPM α  = P&L − R_f − β_net · (R_m − R_f)",
         "Lower correlation ρ reduces portfolio vol (diversification benefit). Market-neutral means β_net ≈ 0 so CAPM α ≈ total excess return."),

        ("Virtue of Complexity — Kelly, Malamud & Zhou (2024)",
         "y_it = f(X_it) + ε_it   (accounting signal + noise)\n"
         "p ≫ n regime: regularised models dominate OLS\n"
         "R²_OOS ↑ monotonically with model complexity\n"
         "Optimal λ* via cross-validation on Compustat data",
         "In finance, more parameters than observations is common. The paper proves that ridge regression, PCA, and neural nets improve OOS prediction because they correctly weight the bias-variance tradeoff in high dimensions."),

        ("Capital Market Line & Efficient Frontier",
         "E[R_p] = R_f + SR_tangency · σ_p   (CML)\n"
         "Optimal risky portfolio: max (E[R] − R_f) / σ\n"
         "Two-fund separation: any efficient portfolio = R_f + weight × tangency",
         "The CML is the highest achievable Sharpe ratio. L/S strategies with SR > 1.0 beat most long-only benchmarks on the frontier."),

        ("Value at Risk & Conditional VaR",
         "VaR_α = −inf{x | P(R < x) ≥ α}\n"
         "CVaR_α = E[R | R ≤ VaR_α]  (Expected Shortfall)\n"
         "For normal returns: VaR_95 = μ − 1.645σ\n"
         "CVaR_95 = μ − σ · φ(1.645)/0.05",
         "CVaR is coherent (sub-additive) while VaR is not. Regulators (Basel III/IV) moved to Expected Shortfall for market risk capital."),
    ]

    for title, formula, explanation in formulas:
        st.markdown(f"**{title}**")
        st.markdown(
            f"<div class='formula-box'><code>{formula.replace(chr(10), '<br>')}</code></div>",
            unsafe_allow_html=True,
        )
        st.markdown(f"<small style='color:#7a8499'>{explanation}</small>", unsafe_allow_html=True)
        st.markdown("---")

    st.markdown("**Key References**")
    refs = [
        "Kelly, B., Malamud, S., & Zhou, G. (2024). *The Virtue of Complexity in Return Prediction.* Journal of Finance.",
        "Fama, E. F., & French, K. R. (1993). *Common risk factors in the returns on stocks and bonds.* JFE.",
        "Carhart, M. M. (1997). *On persistence in mutual fund performance.* Journal of Finance.",
        "Black, F., & Scholes, M. (1973). *The pricing of options and corporate liabilities.* JPE.",
        "Markowitz, H. (1952). *Portfolio selection.* Journal of Finance.",
    ]
    for r in refs:
        st.markdown(f"- {r}", unsafe_allow_html=True)
