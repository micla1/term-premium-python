"""
Adrian, Crump & Moench (2013), "Pricing the term structure with linear
regressions", Journal of Financial Economics.

A no-arbitrage affine term-structure model estimated entirely by OLS, in
three steps:

1. Extract K principal components (factors) from the yield curve.
2. Fit a VAR(1) on the factors.
3. Regress excess bond returns on the VAR residuals (contemporaneous
   pricing-kernel shocks) and lagged factors; the no-arbitrage restriction
   ties the loadings on lagged factors to the loadings on shocks through
   the price of risk (lambda_0, lambda_1), recovered by a cross-sectional
   regression.

**Data-driven simplification, disclosed upfront.** The publicly available
Gurkaynak-Sack-Wright zero-coupon curve (`feds200628.csv`) only reports
yields at integer-year maturities (1y, 2y, ..., 30y) -- there is no
sub-annual maturity grid. The original ACM paper uses a monthly holding
period. Here, the holding period is instead set to **one year** (h = 1),
matching the available maturity grid exactly with no interpolation. The
VAR step is estimated at the same one-year horizon for internal
consistency, using overlapping monthly-sampled observations (a standard
device in the term-structure literature, e.g. Cochrane & Piazzesi 2005)
to retain statistical power despite the coarser holding period. This
means point estimates are directly comparable to ACM's officially
published series in level and shape, but not expected to match to the
same precision as a genuinely monthly implementation would.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class ACMFactors:
    factors: pd.DataFrame        # T x K, PCA scores
    loadings: pd.DataFrame       # N x K, PCA loadings (eigenvectors)
    explained_variance_ratio: np.ndarray
    yield_mean: pd.Series


def extract_pca_factors(yields: pd.DataFrame, n_factors: int = 5) -> ACMFactors:
    """PCA on a T x N matrix of yields (percent). Returns the first
    `n_factors` principal components, standardized the way ACM do (raw
    yields, not standardized to unit variance -- factors are just
    orthogonal linear combinations of yield levels)."""
    Y = yields.values
    mean = yields.mean(axis=0)
    Yc = Y - mean.values

    # SVD-based PCA (numerically stable, avoids explicitly forming the
    # covariance matrix).
    U, S, Vt = np.linalg.svd(Yc, full_matrices=False)
    explained = (S ** 2) / np.sum(S ** 2)

    loadings = Vt[:n_factors, :].T  # N x K
    scores = Yc @ loadings          # T x K

    factors = pd.DataFrame(scores, index=yields.index,
                            columns=[f"PC{i+1}" for i in range(n_factors)])
    loadings_df = pd.DataFrame(loadings, index=yields.columns,
                                columns=[f"PC{i+1}" for i in range(n_factors)])
    return ACMFactors(factors=factors, loadings=loadings_df,
                       explained_variance_ratio=explained[:n_factors], yield_mean=mean)


def compute_annual_excess_returns(yields: pd.DataFrame, maturities: list[int]) -> pd.DataFrame:
    """
    Annual (h=1 year) excess log holding-period returns, computed from
    monthly-sampled zero-coupon yields, for each maturity n in
    `maturities` (n >= 2; uses yields at n and n-1 years, plus the 1-year
    yield as the risk-free rate over the holding period).

        rx_{t+1}^{(n)} = -(n-1) * y_{t+1}^{(n-1)} + n * y_t^{(n)} - y_t^{(1)}

    yields must be in percent; returns are in percent as well (i.e. not
    yet divided by 100), matching the convention of the input data.
    """
    y1 = yields["y01"]
    out = {}
    for n in maturities:
        y_n_t = yields[f"y{n:02d}"]
        y_nm1_tp1 = yields[f"y{n-1:02d}"].shift(-12)  # 12 months ahead
        y1_t = y1
        rx = -(n - 1) * y_nm1_tp1 + n * y_n_t - y1_t
        out[f"rx{n:02d}"] = rx
    return pd.DataFrame(out, index=yields.index)


def fit_var1_annual(factors: pd.DataFrame) -> dict:
    """VAR(1) at the one-year (h=12 month) horizon, estimated on
    overlapping monthly-sampled factor observations:

        X_{t+12} = mu + Phi X_t + v_{t+12}

    Returns mu (K,), Phi (K,K), residuals (T x K, aligned to the X_t index
    at which the shock v_{t+12} is realized -- i.e. indexed by t, the
    *start* of the period, for direct alignment with excess returns
    rx_{t+1}^{(n)} which are similarly indexed by t).
    """
    X = factors
    X_t = X.iloc[:-12]
    X_tp1 = X.iloc[12:]
    X_tp1.index = X_t.index  # align on the *starting* date t

    valid = X_t.notna().all(axis=1) & X_tp1.notna().all(axis=1)
    X_t, X_tp1 = X_t[valid], X_tp1[valid]

    Xd = np.column_stack([np.ones(len(X_t)), X_t.values])  # T x (K+1)
    coefs, *_ = np.linalg.lstsq(Xd, X_tp1.values, rcond=None)  # (K+1) x K
    mu = coefs[0, :]
    Phi = coefs[1:, :].T  # K x K, so that X_tp1 ~ mu + Phi @ X_t

    fitted = Xd @ coefs
    resid = X_tp1.values - fitted
    resid_df = pd.DataFrame(resid, index=X_t.index, columns=X.columns)

    return dict(mu=mu, Phi=Phi, resid=resid_df, X_t=X_t)


@dataclass
class ACMEstimate:
    mu: np.ndarray
    Phi: np.ndarray
    Sigma: np.ndarray
    sigma2: float
    delta0: float
    delta1: np.ndarray
    lambda0: np.ndarray
    lambda1: np.ndarray
    B: np.ndarray            # N x K, loadings on VAR shocks
    A: np.ndarray            # N,     intercepts
    C: np.ndarray            # N x K, loadings on lagged factors
    maturities: list[int]
    factor_cols: list[str]


def estimate_acm(yields: pd.DataFrame, maturities: list[int], n_factors: int = 5) -> tuple[ACMEstimate, ACMFactors]:
    """
    NOTE ON UNITS: the no-arbitrage convexity term in the affine pricing
    recursion (0.5 * (B'SigmaB + sigma2)) is quadratic in the shock scale,
    so it must be computed in decimal (not percent) units for its
    magnitude to be consistent with the linear terms. Yields are
    internally converted to decimal (yield / 100) for the entire
    estimation; `price_recursion` converts fitted yields back to percent
    at the end for readability and comparability with the officially
    published ACM series.
    """
    yields_dec = yields / 100.0

    pca = extract_pca_factors(yields_dec, n_factors=n_factors)
    rx = compute_annual_excess_returns(yields_dec, maturities)
    var = fit_var1_annual(pca.factors)

    mu, Phi, resid, X_t = var["mu"], var["Phi"], var["resid"], var["X_t"]

    # Align excess returns (indexed at t, realized over [t, t+1yr]) with
    # the VAR shocks (also indexed at t) and lagged factors X_t.
    common_idx = resid.index.intersection(rx.index)
    resid, X_t = resid.loc[common_idx], X_t.loc[common_idx]
    rx = rx.loc[common_idx]

    K = n_factors
    N = len(maturities)
    A = np.zeros(N)
    B = np.zeros((N, K))
    C = np.zeros((N, K))
    resid_vars = np.zeros(N)

    Xd = np.column_stack([np.ones(len(X_t)), resid.values, X_t.values])  # T x (1+K+K)
    for i, n in enumerate(maturities):
        y = rx[f"rx{n:02d}"].values
        valid = ~np.isnan(y)
        coefs, *_ = np.linalg.lstsq(Xd[valid], y[valid], rcond=None)
        A[i] = coefs[0]
        B[i, :] = coefs[1:1 + K]
        C[i, :] = coefs[1 + K:1 + 2 * K]
        e = y[valid] - Xd[valid] @ coefs
        resid_vars[i] = np.var(e, ddof=Xd.shape[1])

    Sigma = np.cov(resid.values.T)
    sigma2 = float(np.mean(resid_vars))

    # delta0, delta1: short-rate proxy (1-year yield, decimal) as an affine function of X_t
    y1_aligned = yields_dec["y01"].loc[X_t.index]
    Xd_delta = np.column_stack([np.ones(len(X_t)), X_t.values])
    coefs_delta, *_ = np.linalg.lstsq(Xd_delta, y1_aligned.values, rcond=None)
    delta0 = float(coefs_delta[0])
    delta1 = coefs_delta[1:]

    # No-arbitrage price-of-risk recovery
    BtB_inv = np.linalg.inv(B.T @ B)
    lambda1 = BtB_inv @ B.T @ C

    BSigmaB_diag = np.array([B[i, :] @ Sigma @ B[i, :] for i in range(N)])
    convexity = 0.5 * (BSigmaB_diag + sigma2)
    lambda0 = BtB_inv @ B.T @ (A + convexity)

    return ACMEstimate(mu=mu, Phi=Phi, Sigma=Sigma, sigma2=sigma2, delta0=delta0,
                        delta1=delta1, lambda0=lambda0, lambda1=lambda1, B=B, A=A, C=C,
                        maturities=maturities, factor_cols=list(pca.factors.columns)), pca


def price_recursion(est: ACMEstimate, X: pd.DataFrame, max_maturity: int,
                     risk_neutral: bool = False) -> pd.DataFrame:
    """
    Recursive no-arbitrage bond pricing, one year per recursion step
    (matching the model's 1-year 'period'). Returns fitted zero-coupon
    yields (percent) for maturities 1..max_maturity, for every date in X.

    risk_neutral=True uses the Q-measure dynamics (lambda_0=lambda_1=0,
    i.e. mu_Q=mu, Phi_Q=Phi) instead of the estimated P-measure dynamics
    adjusted for the price of risk -- this isolates the expectations
    component of yields, with no risk compensation.
    """
    K = len(est.mu)
    lambda0 = np.zeros(K) if risk_neutral else est.lambda0
    lambda1 = np.zeros((K, K)) if risk_neutral else est.lambda1

    mu_eff = est.mu - lambda0
    Phi_eff = est.Phi - lambda1

    Xv = X.values  # T x K

    B_prev = -est.delta1.copy()   # B_1
    A_prev = -est.delta0          # A_1
    yields_out = {1: -A_prev / 1 - (Xv @ B_prev) / 1}

    for n in range(2, max_maturity + 1):
        B_n = B_prev @ Phi_eff - est.delta1
        A_n = A_prev + B_prev @ mu_eff + 0.5 * (B_prev @ est.Sigma @ B_prev + est.sigma2) - est.delta0
        yields_out[n] = -A_n / n - (Xv @ B_n) / n
        B_prev, A_prev = B_n, A_n

    out = pd.DataFrame({f"y{n:02d}_fitted": yields_out[n] for n in range(1, max_maturity + 1)},
                        index=X.index)
    return out * 100.0  # decimal -> percent, matching the official ACM series convention


def compute_term_premia(est: ACMEstimate, X: pd.DataFrame, max_maturity: int) -> pd.DataFrame:
    fitted = price_recursion(est, X, max_maturity, risk_neutral=False)
    riskneutral = price_recursion(est, X, max_maturity, risk_neutral=True)
    riskneutral.columns = [c.replace("_fitted", "_rn") for c in riskneutral.columns]

    tp = pd.DataFrame(index=X.index)
    for n in range(1, max_maturity + 1):
        tp[f"tp{n:02d}"] = fitted[f"y{n:02d}_fitted"] - riskneutral[f"y{n:02d}_rn"]

    return pd.concat([fitted, riskneutral, tp], axis=1)
