# 📈 Quant Finance Lab

**Interactive Streamlit dashboard** implementing core quantitative finance models from scratch — Monte Carlo simulation, Fama-French factor attribution, market-neutral long-short strategy analytics, and a rolling ML return-prediction backtester replicating the *Virtue of Complexity* result.

[![Python](https://img.shields.io/badge/Python-3.11+-blue?style=flat-square&logo=python)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-red?style=flat-square&logo=streamlit)](https://streamlit.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

---

## Modules

| Tab | What it does | Key formula |
|-----|--------------|-------------|
| 🎲 Monte Carlo | GBM path simulation, terminal distribution, VaR/CVaR | `S(T) = S₀·exp((μ−σ²/2)T + σ√T·Z)` |
| 📐 Factor Model | Fama-French + Carhart 4-factor attribution | `R_i−R_f = α + β·λ + ε` |
| ⚡ Long-Short | Market-neutral portfolio Sharpe, alpha, CML | `σ_LS = lev·√(σ_l²+σ_s²−2ρσ_lσ_s)` |
| 🤖 ML Backtester | 5 models, rolling train/test, Virtue of Complexity | `p≫n`: regularised > OLS (Kelly et al. 2024) |
| 📚 Formulas | Annotated reference: GBM, FF4, VaR, CVaR, CML | — |

---

## Virtue of Complexity

The ML Backtester replicates the core empirical finding of **Kelly, Malamud & Zhou (2024)**:

> In the `p ≫ n` regime (parameters exceed data points), regularised models — Ridge, Lasso, PCA+Ridge, ElasticNet — produce **higher out-of-sample R²** and **higher long-short Sharpe ratios** than OLS.

Models tested on synthetic firm accounting data (mimics Compustat structure, 94 characteristics):

| Model | Complexity | Expected Sharpe |
|-------|-----------|-----------------|
| OLS (Baseline) | Low | ~0.4 – 0.6 |
| Ridge (L2) | Medium | ~0.8 – 1.0 |
| Lasso (L1) | Medium | ~0.7 – 0.9 |
| PCA + Ridge | High | ~0.9 – 1.1 |
| ElasticNet | High | ~0.9 – 1.1 |

---

## Quickstart

```bash
git clone https://github.com/<your-username>/quant-finance-lab.git
cd quant-finance-lab
pip install -r requirements.txt
streamlit run app.py
```

Runs locally at `http://localhost:8501`.

---

## Deploy to Streamlit Cloud (free)

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io) → New app
3. Point to `app.py` → Deploy

---

## Project Structure

```
quant_finance_lab/
├── app.py                    # Entry point, navigation
├── requirements.txt
├── pages/
│   ├── monte_carlo.py        # GBM simulation page
│   ├── factor_model.py       # FF4 attribution page
│   ├── long_short.py         # L/S strategy page
│   ├── ml_backtester.py      # Rolling ML backtest page
│   └── formulas.py           # Formula reference page
└── utils/
    └── finance.py            # All financial math (pure NumPy/SciPy)
```

---

## Financial Formulas Implemented

**Geometric Brownian Motion**
```
S(T) = S₀ · exp((μ − σ²/2)·T + σ√T · Z),  Z ~ N(0,1)
```
The Itô correction `−σ²/2` prevents overestimation of log-returns under Jensen's inequality.

**Fama-French 4-Factor (Carhart)**
```
R_i − R_f = α + β_MKT(R_m − R_f) + β_SMB·SMB + β_HML·HML + β_MOM·MOM + ε
```

**Market-Neutral Long-Short**
```
P&L   = (R_long − R_short) × leverage
σ_L/S = lev × √(σ_l² + σ_s² − 2ρσ_lσ_s)
SR    = (P&L − R_f) / σ_L/S
```

---

## References

- Kelly, B., Malamud, S., & Zhou, G. (2024). *The Virtue of Complexity in Return Prediction.* Journal of Finance.
- Fama, E. F., & French, K. R. (1993). *Common risk factors in the returns on stocks and bonds.* JFE 33(1).
- Carhart, M. M. (1997). *On persistence in mutual fund performance.* Journal of Finance 52(1).
- Black, F., & Scholes, M. (1973). *The pricing of options and corporate liabilities.* JPE 81(3).

---

## Author

Built by **Shreya Gokaraju** — MS Finance, University at Buffalo (2026)  
[GitHub](https://github.com/shreyagokaraju21-rgb) · [LinkedIn](https://linkedin.com/in/shreya-gokaraju)
