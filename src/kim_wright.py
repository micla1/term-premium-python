"""
Kim & Wright (2005), "An Arbitrage-Free Three-Factor Term Structure Model
and the Recent Behavior of Long-Term Yields and Distant-Horizon Forward
Rates", Federal Reserve Board FEDS 2005-33.

**Identification note, disclosed upfront.** Kim-Wright is a latent-factor
Gaussian affine term-structure model. Latent-factor models are only
identified up to an arbitrary rotation of the state (any invertible
linear transform of X_t, with correspondingly transformed parameters,
prices the yield curve identically) -- a well-known estimation
difficulty in this literature (see e.g. Joslin, Singleton & Zhu, 2011).
The original Kim-Wright paper resolves this, and the related small-sample
bias in the physical-measure persistence of the factors, by anchoring the
model with survey forecasts of future short rates (Blue Chip / SPF data),
which are not used here.

Instead, this replication uses the standard practical shortcut: the
latent state is identified with the first three principal components of
the yield curve (the same observable factors as the ACM replication),
which resolves the rotational indeterminacy for free (PCA gives a unique
rotation). This makes Kim-Wright and ACM directly comparable: **both
share the same three-factor state and the same no-arbitrage pricing
recursion (reused from `acm.py`)**; they differ only in how the price of
risk (lambda_0, lambda_1) is estimated -- ACM via a closed-form
cross-sectional regression on excess returns, Kim-Wright here via
nonlinear least squares fitting the entire cross-section of yields
directly, with the full price-of-risk slope matrix (lambda_1, K x K) freely
estimated -- structurally the same "essentially affine" risk-price
specification as ACM, but recovered by NLS rather than ACM's closed-form
regression.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from acm import ACMEstimate, extract_pca_factors, price_recursion


def fit_var1_monthly(factors: pd.DataFrame) -> dict:
    """Standard VAR(1) at the native monthly frequency (no overlap,
    unlike the annual VAR used for ACM -- Kim-Wright needs no excess
    returns, so there is no reason to depart from the natural monthly
    step of the input data)."""
    X = factors
    X_t = X.iloc[:-1]
    X_tp1 = X.iloc[1:]
    X_tp1.index = X_t.index

    Xd = np.column_stack([np.ones(len(X_t)), X_t.values])
    coefs, *_ = np.linalg.lstsq(Xd, X_tp1.values, rcond=None)
    mu = coefs[0, :]
    Phi = coefs[1:, :].T

    fitted = Xd @ coefs
    resid = X_tp1.values - fitted
    Sigma = np.cov(resid.T)

    return dict(mu=mu, Phi=Phi, Sigma=Sigma)


def fit_short_rate_loading(yields_dec: pd.DataFrame, factors: pd.DataFrame) -> tuple[float, np.ndarray]:
    """delta0, delta1 such that the shortest available yield (proxy for
    the instantaneous short rate) is affine in the factors, exactly as
    for ACM."""
    y1 = yields_dec["y01"].loc[factors.index]
    Xd = np.column_stack([np.ones(len(factors)), factors.values])
    coefs, *_ = np.linalg.lstsq(Xd, y1.values, rcond=None)
    return float(coefs[0]), coefs[1:]


def estimate_kim_wright(yields: pd.DataFrame, maturities: list[int], n_factors: int = 3) -> tuple[ACMEstimate, pd.DataFrame]:
    """
    Fit the Kim-Wright-style model: same state (PCA factors) and pricing
    engine as ACM, but the price of risk is estimated by nonlinear least
    squares directly on yield-fitting errors, with lambda_1 restricted to
    be diagonal.
    """
    yields_dec = yields / 100.0
    pca = extract_pca_factors(yields_dec, n_factors=n_factors)
    var = fit_var1_monthly(pca.factors)
    mu, Phi, Sigma = var["mu"], var["Phi"], var["Sigma"]

    delta0, delta1 = fit_short_rate_loading(yields_dec, pca.factors)

    K = n_factors
    y_obs = yields[[f"y{n:02d}" for n in maturities]].loc[pca.factors.index] / 100.0  # decimal

    def residuals(theta):
        lambda0 = theta[:K]
        lambda1 = theta[K:].reshape(K, K)
        est = ACMEstimate(mu=mu, Phi=Phi, Sigma=Sigma, sigma2=0.0, delta0=delta0,
                           delta1=delta1, lambda0=lambda0, lambda1=lambda1,
                           B=None, A=None, C=None, maturities=maturities,
                           factor_cols=list(pca.factors.columns))
        fitted = price_recursion(est, pca.factors, max(maturities), risk_neutral=False) / 100.0
        fitted = fitted[[f"y{n:02d}_fitted" for n in maturities]]
        err = (fitted.values - y_obs.values).ravel()
        return err

    n_params = K + K * K
    theta0 = np.zeros(n_params)
    best_sol, best_cost = None, np.inf
    rng = np.random.default_rng(0)
    starts = [theta0] + [rng.normal(scale=0.3, size=n_params) for _ in range(4)]
    for start in starts:
        sol = least_squares(residuals, start, method="trf", max_nfev=5000,
                             xtol=1e-14, ftol=1e-14, gtol=1e-14)
        if sol.cost < best_cost:
            best_cost, best_sol = sol.cost, sol
    sol = best_sol

    lambda0 = sol.x[:K]
    lambda1 = sol.x[K:].reshape(K, K)

    resid_final = residuals(sol.x)
    sigma2 = float(np.var(resid_final))

    est = ACMEstimate(mu=mu, Phi=Phi, Sigma=Sigma, sigma2=sigma2, delta0=delta0,
                       delta1=delta1, lambda0=lambda0, lambda1=lambda1,
                       B=None, A=None, C=None, maturities=maturities,
                       factor_cols=list(pca.factors.columns))
    return est, pca.factors
