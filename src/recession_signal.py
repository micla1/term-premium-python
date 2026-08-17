"""
Does removing the term premium from the yield-curve slope improve its
ability to predict recessions?

Motivated by Bauer & Mertens (2018, SF Fed Economic Letter), "Information
in the Yield Curve about Future Recessions": the standard 10y-minus-short
slope conflates two very different things -- the market's expected
average path of short rates, and the term premium investors demand for
duration risk. Bauer & Mertens show that stripping out the term premium
(using an ACM-style decomposition) leaves an "expectations-only" spread
that is a *better* recession predictor than the raw slope, consistent
with the idea that it's the expected-rate-path component (reflecting the
market's own growth/policy expectations) that carries genuine predictive
signal, while the term-premium component is closer to noise for this
particular question.

**Data-driven substitution, disclosed upfront.** Bauer & Mertens use the
10y-minus-3-month slope. The public Gürkaynak-Sack-Wright curve used
throughout this repository has no sub-1-year maturities, so the
short-maturity leg here is the **1-year** yield instead of the 3-month
bill. This is a legitimate substitution (the 1y-10y slope is also a
widely used recession-predictor variant) but not an exact reproduction
of the original study's specification.

NBER recession dates are the official, publicly published business-cycle
chronology (https://www.nber.org/research/business-cycle-dating).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Official NBER peak (recession start) dates, 1960-present. Public data;
# no new peak has been declared since the Feb 2020 - Apr 2020 COVID
# recession (confirmed current as of this notebook's last data pull).
NBER_RECESSION_STARTS = pd.to_datetime([
    "1960-04-01", "1969-12-01", "1973-11-01", "1980-01-01", "1981-07-01",
    "1990-07-01", "2001-03-01", "2007-12-01", "2020-02-01",
])


def build_recession_dummy(index: pd.DatetimeIndex, horizon_months: int = 12) -> pd.Series:
    """1 if an NBER recession *starts* within the next `horizon_months`
    months after date t (exclusive of t itself), else 0."""
    idx = pd.DatetimeIndex(index)
    out = pd.Series(0, index=idx, dtype=int)
    for t in idx:
        window_end = t + pd.DateOffset(months=horizon_months)
        if ((NBER_RECESSION_STARTS > t) & (NBER_RECESSION_STARTS <= window_end)).any():
            out.loc[t] = 1
    return out


def build_spreads(yields_pct: pd.DataFrame, term_premia_pct: pd.DataFrame,
                   long_mat: int = 10, short_mat: int = 1) -> pd.DataFrame:
    """
    Raw slope: y_long - y_short (percent).
    Expectations-only slope: (y_long - TP_long) - (y_short - TP_short),
    i.e. the slope of the model's risk-neutral (expectations) yield curve.
    """
    y_long = yields_pct[f"y{long_mat:02d}"]
    y_short = yields_pct[f"y{short_mat:02d}"]
    tp_long = term_premia_pct[f"tp{long_mat:02d}"]
    tp_short = term_premia_pct[f"tp{short_mat:02d}"]

    raw_spread = y_long - y_short
    expectations_spread = (y_long - tp_long) - (y_short - tp_short)

    return pd.DataFrame({
        "raw_spread": raw_spread,
        "expectations_spread": expectations_spread,
    })


def fit_logit(y: np.ndarray, x: np.ndarray) -> dict:
    """Simple Newton-Raphson logistic regression (y ~ const + x), avoiding
    an extra dependency on statsmodels. Returns coefficients, fitted
    probabilities, McFadden pseudo-R^2, and in-sample AUC."""
    X = np.column_stack([np.ones(len(x)), x])
    beta = np.zeros(2)
    for _ in range(100):
        z = X @ beta
        p = 1 / (1 + np.exp(-z))
        W = p * (1 - p)
        grad = X.T @ (y - p)
        H = -(X * W[:, None]).T @ X
        step = np.linalg.solve(H, grad)
        beta -= step
        if np.max(np.abs(step)) < 1e-10:
            break

    z = X @ beta
    p = 1 / (1 + np.exp(-z))
    eps = 1e-12
    ll_model = np.sum(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
    p_null = y.mean()
    ll_null = np.sum(y * np.log(p_null + eps) + (1 - y) * np.log(1 - p_null + eps))
    mcfadden_r2 = 1 - ll_model / ll_null

    # In-sample AUC via rank-sum (Mann-Whitney U) formula
    pos, neg = p[y == 1], p[y == 0]
    if len(pos) and len(neg):
        auc = float(np.mean(pos[:, None] > neg[None, :]) + 0.5 * np.mean(pos[:, None] == neg[None, :]))
    else:
        auc = np.nan

    return dict(beta=beta, fitted_prob=p, mcfadden_r2=mcfadden_r2, auc=auc, log_likelihood=ll_model)
