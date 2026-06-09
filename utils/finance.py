"""
utils/finance.py
Core financial formulas used across all pages.
All functions are pure-Python / NumPy — no external financial libraries required.
"""

import numpy as np
from scipy import stats


# ── Geometric Brownian Motion ────────────────────────────────────────────────

def simulate_gbm(
    S0: float = 1.0,
    mu: float = 0.12,
    sigma: float = 0.22,
    T: float = 10.0,
    n_paths: int = 2000,
    steps_per_year: int = 252,
    seed: int | None = None,
) -> np.ndarray:
    """
    Simulate GBM paths using the exact discretisation:
        S(t+dt) = S(t) * exp((μ - σ²/2)dt + σ√dt · Z),  Z ~ N(0,1)

    Returns
    -------
    paths : ndarray of shape (n_paths, n_steps + 1)
        Each row is one simulated price path starting at S0.
    """
    if seed is not None:
        np.random.seed(seed)

    n_steps = int(T * steps_per_year)
    dt = 1.0 / steps_per_year
    drift = (mu - 0.5 * sigma ** 2) * dt
    vol   = sigma * np.sqrt(dt)

    Z = np.random.standard_normal((n_paths, n_steps))
    log_returns = drift + vol * Z          # shape (n_paths, n_steps)
    log_prices  = np.cumsum(log_returns, axis=1)

    # Prepend S0 column
    paths = S0 * np.exp(np.hstack([np.zeros((n_paths, 1)), log_prices]))
    return paths


def terminal_stats(paths: np.ndarray) -> dict:
    """
    Compute summary statistics from the terminal column of simulated paths.
    """
    terminal = paths[:, -1]
    return {
        "median":   float(np.median(terminal)),
        "p10":      float(np.percentile(terminal, 10)),
        "p25":      float(np.percentile(terminal, 25)),
        "p75":      float(np.percentile(terminal, 75)),
        "p90":      float(np.percentile(terminal, 90)),
        "mean":     float(np.mean(terminal)),
        "prob_pos": float(np.mean(terminal > 1.0)),
        "var_95":   float(1.0 - np.percentile(terminal, 5)),   # VaR as loss from S0=1
        "cvar_95":  float(1.0 - np.mean(terminal[terminal <= np.percentile(terminal, 5)])),
    }


# ── Sharpe & Risk Metrics ────────────────────────────────────────────────────

def sharpe_ratio(returns: np.ndarray, rf_annual: float = 0.0525, freq: int = 252) -> float:
    """Annualised Sharpe ratio from a return series (daily by default)."""
    rf_daily = (1 + rf_annual) ** (1 / freq) - 1
    excess   = returns - rf_daily
    if excess.std() == 0:
        return 0.0
    return float(excess.mean() / excess.std() * np.sqrt(freq))


def sortino_ratio(returns: np.ndarray, rf_annual: float = 0.0525, freq: int = 252) -> float:
    """Annualised Sortino ratio (downside deviation denominator)."""
    rf_daily   = (1 + rf_annual) ** (1 / freq) - 1
    excess     = returns - rf_daily
    downside   = excess[excess < 0]
    down_std   = downside.std() * np.sqrt(freq) if len(downside) > 1 else 1e-6
    return float(excess.mean() * freq / down_std)


def max_drawdown(prices: np.ndarray) -> float:
    """Maximum peak-to-trough drawdown of a price series."""
    peak = np.maximum.accumulate(prices)
    dd   = (prices - peak) / peak
    return float(dd.min())


def calmar_ratio(returns: np.ndarray, prices: np.ndarray, freq: int = 252) -> float:
    """Calmar ratio = annualised return / |max drawdown|."""
    ann_ret = (1 + returns.mean()) ** freq - 1
    mdd     = abs(max_drawdown(prices))
    return float(ann_ret / mdd) if mdd > 0 else np.nan


# ── Fama-French 4-Factor Model ───────────────────────────────────────────────

# Historical annual factor premiums (Ken French data library averages, 1963-2023)
FACTOR_PREMIUMS = {
    "MKT":  0.0700,   # equity risk premium
    "SMB":  0.0220,   # small minus big
    "HML":  0.0350,   # high minus low (value)
    "MOM":  0.0800,   # Carhart momentum
}

FACTOR_VOLS = {
    "MKT":  0.160,
    "SMB":  0.110,
    "HML":  0.120,
    "MOM":  0.150,
}


def expected_return_ff4(
    beta_mkt: float,
    beta_smb: float,
    beta_hml: float,
    beta_mom: float,
    alpha:    float,
    rf:       float = 0.0525,
) -> float:
    """
    Fama-French + Carhart 4-factor expected return:
        E[R] = R_f + α + β_MKT·λ_MKT + β_SMB·λ_SMB + β_HML·λ_HML + β_MOM·λ_MOM
    """
    return (
        rf + alpha
        + beta_mkt * FACTOR_PREMIUMS["MKT"]
        + beta_smb * FACTOR_PREMIUMS["SMB"]
        + beta_hml * FACTOR_PREMIUMS["HML"]
        + beta_mom * FACTOR_PREMIUMS["MOM"]
    )


def factor_attribution(
    beta_mkt: float,
    beta_smb: float,
    beta_hml: float,
    beta_mom: float,
    alpha:    float,
    rf:       float = 0.0525,
) -> dict:
    """Return a breakdown of each factor's contribution to expected return (annualised %)."""
    betas = {"MKT": beta_mkt, "SMB": beta_smb, "HML": beta_hml, "MOM": beta_mom}
    return {
        **{k: v * FACTOR_PREMIUMS[k] * 100 for k, v in betas.items()},
        "Alpha":     alpha * 100,
        "Risk-Free": rf * 100,
    }


def portfolio_variance_ff4(
    beta_mkt: float,
    beta_smb: float,
    beta_hml: float,
    beta_mom: float,
    residual_vol: float = 0.08,
) -> float:
    """Systematic + idiosyncratic portfolio variance under FF4."""
    betas = [beta_mkt, beta_smb, beta_hml, beta_mom]
    factor_names = ["MKT", "SMB", "HML", "MOM"]
    syst_var = sum((b * FACTOR_VOLS[f]) ** 2 for b, f in zip(betas, factor_names))
    return syst_var + residual_vol ** 2


def information_ratio(alpha: float, tracking_error: float) -> float:
    """IR = α / TE. Returns NaN when TE = 0."""
    return float(alpha / tracking_error) if tracking_error > 0 else np.nan


def t_stat(beta: float, se: float) -> float:
    """OLS t-statistic."""
    return float(beta / se) if se > 0 else np.nan


# ── Long-Short (Market-Neutral) Strategy ────────────────────────────────────

def ls_portfolio(
    long_ret:  float,
    short_ret: float,
    long_vol:  float,
    short_vol: float,
    corr:      float,
    leverage:  float = 1.0,
    rf:        float = 0.0525,
    beta_net:  float = 0.05,
    mkt_prem:  float = 0.07,
) -> dict:
    """
    Market-neutral long-short portfolio analytics.

    P&L  = (R_long - R_short) × leverage
    σ_LS = leverage × √(σ_l² + σ_s² - 2ρσ_lσ_s)
    SR   = (P&L - R_f) / σ_LS
    α    = P&L - R_f - β_net × (R_m - R_f)
    """
    pnl    = (long_ret - short_ret) * leverage
    vol_ls = leverage * np.sqrt(long_vol**2 + short_vol**2 - 2*corr*long_vol*short_vol)
    sharpe = (pnl - rf) / vol_ls if vol_ls > 0 else np.nan
    alpha  = pnl - rf - beta_net * mkt_prem

    return {
        "pnl":        pnl,
        "vol":        vol_ls,
        "sharpe":     sharpe,
        "alpha":      alpha,
        "long_sharpe":  (long_ret - rf) / long_vol  if long_vol > 0 else np.nan,
        "short_sharpe": (-short_ret - rf) / short_vol if short_vol > 0 else np.nan,
    }


# ── ML Backtester Helpers ────────────────────────────────────────────────────

def generate_synthetic_returns(
    n_firms: int = 300,
    n_years: int = 30,
    signal_strength: float = 0.04,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Synthetic accounting-based return dataset (mimics Compustat structure).
    Returns (X, y) where X = firm characteristics, y = annual excess returns.

    Replicates the data-generating process assumed in Kelly, Malamud & Zhou (2024):
        y_it = f(X_it) + ε_it,  where f is a sparse linear function + noise
    """
    np.random.seed(seed)
    T = n_years
    N = n_firms
    n_obs = T * N
    p = 94  # number of accounting characteristics (WRDS convention)

    # Firm characteristics (standardised, cross-sectionally)
    X = np.random.standard_normal((n_obs, p))

    # True signal: sparse loadings on first 8 characteristics (e.g. B/M, E/P, ROE...)
    true_betas = np.zeros(p)
    true_betas[:8] = signal_strength * np.array([1.2, -0.8, 0.6, 0.5, -0.4, 0.3, -0.25, 0.2])

    # Returns: signal + Fama-French factor exposure + idiosyncratic noise
    signal = X @ true_betas
    factor_noise = 0.12 * np.random.standard_normal(n_obs)
    idio_noise   = 0.20 * np.random.standard_normal(n_obs)
    y = signal + factor_noise + idio_noise

    return X, y


def rolling_backtest(
    X: np.ndarray,
    y: np.ndarray,
    train_years: int = 20,
    n_firms: int = 300,
    model_fn=None,
    n_long_short: int = 30,
    rf_annual: float = 0.0525,
) -> dict:
    """
    Rolling train/test backtest with long-short portfolio construction.

    For each test year:
        1. Train model on preceding `train_years` of data
        2. Predict returns for the next year's cross-section
        3. Go long top-quintile, short bottom-quintile firms

    Returns dict of annual metrics.
    """
    from sklearn.linear_model import Ridge, Lasso
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    import warnings
    warnings.filterwarnings("ignore")

    n_years = len(y) // n_firms
    test_years = n_years - train_years

    annual_returns, annual_vols = [], []

    for t in range(train_years, n_years):
        # Train window
        train_idx = np.arange(0, t * n_firms)
        test_idx  = np.arange(t * n_firms, (t + 1) * n_firms)

        X_train, y_train = X[train_idx], y[train_idx]
        X_test,  y_test  = X[test_idx],  y[test_idx]

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s  = scaler.transform(X_test)

        if model_fn is None:
            model = Ridge(alpha=10.0)
        else:
            model = model_fn()

        model.fit(X_train_s, y_train)
        preds = model.predict(X_test_s)

        # Long-short construction
        rank     = np.argsort(preds)
        long_idx  = rank[-n_long_short:]
        short_idx = rank[:n_long_short]

        long_ret  = float(y_test[long_idx].mean())
        short_ret = float(y_test[short_idx].mean())
        ls_ret    = long_ret - short_ret
        annual_returns.append(ls_ret)
        annual_vols.append(float(y_test.std()))

    returns_arr = np.array(annual_returns)
    rf_adj = rf_annual
    sharpe = float((returns_arr.mean() - rf_adj) / returns_arr.std()) if returns_arr.std() > 0 else np.nan

    return {
        "annual_returns":  returns_arr.tolist(),
        "mean_return":     float(returns_arr.mean()),
        "vol":             float(returns_arr.std()),
        "sharpe":          sharpe,
        "cumulative":      float(np.prod(1 + returns_arr) - 1),
        "test_years":      list(range(train_years + 1, n_years + 1)),
        "win_rate":        float(np.mean(returns_arr > 0)),
    }


MODEL_REGISTRY = {
    "OLS (Baseline)": lambda: __import__("sklearn.linear_model", fromlist=["LinearRegression"]).LinearRegression(),
    "Ridge (L2)":     lambda: __import__("sklearn.linear_model", fromlist=["Ridge"]).Ridge(alpha=10.0),
    "Lasso (L1)":     lambda: __import__("sklearn.linear_model", fromlist=["Lasso"]).Lasso(alpha=0.01, max_iter=2000),
    "PCA + Ridge":    lambda: __import__("sklearn.pipeline", fromlist=["make_pipeline"]).make_pipeline(
                          __import__("sklearn.decomposition", fromlist=["PCA"]).PCA(n_components=20),
                          __import__("sklearn.linear_model", fromlist=["Ridge"]).Ridge(alpha=5.0),
                      ),
    "ElasticNet":     lambda: __import__("sklearn.linear_model", fromlist=["ElasticNet"]).ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=2000),
}
