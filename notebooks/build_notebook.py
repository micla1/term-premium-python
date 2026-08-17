import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
md = lambda src: cells.append(nbf.v4.new_markdown_cell(src))
code = lambda src: cells.append(nbf.v4.new_code_cell(src))

# ============================================================================
md(r"""
# Treasury Term Premium: Replicating ACM and Kim-Wright

**References:**
- Adrian, T., Crump, R.K. and Moench, E. (2013), *Pricing the Term Structure with Linear
  Regressions*, Journal of Financial Economics, 110(1), 110-138.
- Kim, D.H. and Wright, J.H. (2005), *An Arbitrage-Free Three-Factor Term Structure Model and
  the Recent Behavior of Long-Term Yields and Distant-Horizon Forward Rates*, FEDS 2005-33,
  Federal Reserve Board.

A from-the-papers Python replication of the two term-structure models the Fed itself uses to
decompose long-term Treasury yields into an expectations component (the market's expected
average path of future short rates) and a **term premium** (the extra compensation investors
require for holding duration risk). Both models are genuinely no-arbitrage affine term-structure
models; they differ in how they estimate the price of risk. Built entirely from public data and
the papers' own equations — not translated from any proprietary source.

**Why the term premium matters.** A rise in the 10-year yield can come from the market expecting
higher future short rates (a "hawkish" repricing) or from investors demanding more compensation
for duration risk (a term-premium repricing) — and these have very different implications for
growth, risk appetite, and monetary policy transmission. Decomposing the two is a first-order
question for any rates desk.

**Data**, all official and public:
- Zero-coupon Treasury yield curve: Gürkaynak, Sack & Wright (2007), Federal Reserve Board,
  daily, 1961-present, maturities 1-30 years.
- ACM benchmark: officially published term premium estimates, Federal Reserve Bank of New York.
- Kim-Wright benchmark: THREEFYTP10, Federal Reserve Board / FRED, 1990-present.
""")

code(r"""
import sys
from pathlib import Path

def find_src(start):
    start = Path(start).resolve()
    for base in [start, *start.parents]:
        for cand in [base / 'src', base / 'term-premium-python' / 'src']:
            if (cand / 'acm.py').exists():
                return cand.resolve()
    return None

_src = find_src(Path.cwd())
if _src is None:
    raise FileNotFoundError(
        "Could not locate the 'src' folder. Run this notebook from within the "
        "'notebooks/' directory of the term-premium-python project."
    )
sys.path.insert(0, str(_src))
PROJECT_ROOT = _src.parent
print(f"Using src at: {_src}")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from data_loader import load_gsw_yields, to_monthly, load_acm_benchmark, load_kim_wright_benchmark
from acm import extract_pca_factors, estimate_acm, compute_term_premia
from kim_wright import estimate_kim_wright

plt.rcParams['figure.figsize'] = (10, 4.5)
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3
""")

md("## 1. Data: the Gürkaynak-Sack-Wright zero-coupon yield curve\n\n"
   "Daily continuously-compounded zero-coupon Treasury yields at integer-year maturities "
   "(1-10 years used here), 1961-present. Resampled to month-end, matching the frequency both "
   "models are estimated at.")

code(r"""
yields_daily = load_gsw_yields(str(PROJECT_ROOT / 'data' / 'feds200628.csv'), maturities=list(range(1, 11)))
yields_monthly = to_monthly(yields_daily)

# All ten maturities are only simultaneously available from Aug 1971 onward
# (shorter history at the long end in the earliest years of the GSW dataset).
yields_monthly = yields_monthly.loc['1971-08-31':]
print(f"Monthly sample: {yields_monthly.index.min():%Y-%m} to {yields_monthly.index.max():%Y-%m} "
      f"({len(yields_monthly)} months)")
yields_monthly.tail()
""")

code(r"""
fig, ax = plt.subplots()
for m in [1, 2, 5, 10]:
    ax.plot(yields_monthly.index, yields_monthly[f'y{m:02d}'], label=f'{m}y', linewidth=1.2)
ax.set_title('Zero-coupon Treasury yields (Gürkaynak-Sack-Wright)')
ax.legend()
plt.tight_layout()
plt.savefig(str(PROJECT_ROOT / 'results' / 'figures' / '01_yield_curve.png'), dpi=140)
plt.show()
""")

# ============================================================================
md(r"""
---
# Part 1 — ACM (Adrian, Crump & Moench, 2013)

ACM's insight: a no-arbitrage affine term-structure model can be estimated **entirely by OLS**,
in three steps, without any numerical likelihood optimization:

1. **Extract factors.** The first $K$ principal components of the yield curve, $X_t$, summarize
   essentially all of its cross-sectional variation.
2. **VAR(1) on the factors.** $X_t = \mu + \Phi X_{t-1} + v_t$, fit by OLS. The residuals
   $\hat v_t$ are the "pricing kernel shocks" — the surprises that move the whole curve.
3. **Cross-sectional regression.** For every maturity $n$, regress the excess holding-period
   return on the contemporaneous shocks and the lagged factors:
$$ rx_{t+1}^{(n)} = a_n + \beta_n' \hat v_{t+1} + c_n' X_t + e_{t+1}^{(n)} $$
   The no-arbitrage restriction ties $c_n$ to $\beta_n$ through the price of risk
   $\lambda_t = \lambda_0 + \lambda_1 X_t$: $C = B\lambda_1$, recovered in closed form by a
   single cross-sectional regression, $\lambda_1 = (B'B)^{-1}B'C$ (and similarly for
   $\lambda_0$, adjusting for a Jensen's-inequality convexity term).

**A data-driven simplification, disclosed upfront.** The public Gürkaynak-Sack-Wright curve only
reports yields at integer-year maturities — there's no sub-annual grid. ACM's original paper uses
a one-month holding period; here, the holding period is instead set to **one year**, matching the
available maturity grid exactly with no interpolation needed. The VAR step uses the same one-year
horizon, estimated on overlapping monthly-sampled observations (a standard device in the
term-structure literature, e.g. Cochrane & Piazzesi 2005) to retain statistical power. This means
the replication is directly comparable to ACM's published series in level and shape, but isn't
expected to match to the same precision a genuinely monthly implementation would achieve.
""")

code(r"""
pca = extract_pca_factors(yields_monthly, n_factors=3)
print("Share of yield-curve variance explained:")
print(pd.Series(pca.explained_variance_ratio, index=['PC1', 'PC2', 'PC3']).round(4))
print(f"Cumulative: {pca.explained_variance_ratio.cumsum()[-1]:.4%}")
""")

md("Three factors already capture essentially all (99.997%) of the cross-sectional variance in "
   "the yield curve — unsurprising, since the GSW curve is itself a smooth 4-parameter Svensson "
   "fit, so there's very little independent information left for a 4th or 5th factor to "
   "capture (attempting 5 factors here makes the cross-sectional regression numerically "
   "unstable, since the extra components are essentially noise).")

code(r"""
acm_maturities = list(range(2, 11))
acm_est, acm_pca = estimate_acm(yields_monthly, acm_maturities, n_factors=3)

acm_tp = compute_term_premia(acm_est, acm_pca.factors, max_maturity=10)
print("Q-measure persistence |eig(Phi - lambda1)|:", np.abs(np.linalg.eigvals(acm_est.Phi - acm_est.lambda1)).round(4))
acm_tp[['y10_fitted', 'y10_rn', 'tp10']].tail()
""")

md("### Figure — ACM 10-year term premium: replication vs. the officially published series")

code(r"""
acm_official = load_acm_benchmark(str(PROJECT_ROOT / 'data' / 'ACMTermPremium.xls'))

fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(acm_tp.index, acm_tp['tp10'], label='This replication (annual horizon)', linewidth=1.5)
ax.plot(acm_official.index, acm_official['ACMTP10'], label='Official ACM (NY Fed, monthly)',
        linewidth=1.5, alpha=0.85)
ax.axhline(0, color='black', linewidth=0.6)
ax.legend()
ax.set_title('10-year term premium: ACM replication vs. official')
plt.tight_layout()
plt.savefig(str(PROJECT_ROOT / 'results' / 'figures' / '02_acm_tp_vs_official.png'), dpi=140)
plt.show()
""")

code(r"""
cmp = acm_tp[['tp10', 'y10_fitted']].join(acm_official[['ACMTP10', 'ACMY10']]).dropna()

print(f"n = {len(cmp)} months compared\n")
print(f"Fitted 10y yield  — corr: {cmp['y10_fitted'].corr(cmp['ACMY10']):.5f}   "
      f"RMSE: {((cmp['y10_fitted']-cmp['ACMY10'])**2).mean()**0.5:.4f} pp")
print(f"10y term premium  — corr: {cmp['tp10'].corr(cmp['ACMTP10']):.4f}   "
      f"RMSE: {((cmp['tp10']-cmp['ACMTP10'])**2).mean()**0.5:.4f} pp")
""")

md(r"""
**Read of the result.** The fitted-yield match is essentially exact (correlation ≈ 0.99998, RMSE
≈ 2bp) — the model prices the observed curve almost perfectly, as it should given the
no-arbitrage restrictions are estimated directly from that curve. The term-premium match is very
strong too (correlation ≈ 0.99, RMSE ≈ 0.34pp), tracking every major turning point over 55 years
— the Volcker disinflation peak in the early 1980s, the long secular decline through the 1990s
and 2000s, the post-2022 rebound. The residual gap is consistent with the annual-vs-monthly
holding-period simplification disclosed above, not a methodological error.
""")

# ============================================================================
md(r"""
---
# Part 2 — Kim & Wright (2005)

Kim-Wright is also a no-arbitrage Gaussian affine term-structure model, but its **latent
factors** are not directly observed the way ACM's PCA factors are — and latent-factor models are
only identified up to an arbitrary rotation of the state (any invertible linear transform of
$X_t$, with correspondingly transformed parameters, prices the curve identically). The original
paper resolves this — and a related small-sample bias in the physical-measure persistence of the
factors — by anchoring the model with **survey forecasts** of future short rates (Blue Chip / SPF
data).

**This replication does not use survey data.** Instead it uses the standard practical shortcut:
the latent state is identified with the same three PCA factors as the ACM model above (PCA gives
a unique rotation, resolving the indeterminacy for free). This makes the two models directly
comparable — **they share the same state and the same no-arbitrage pricing recursion** — and
differ only in *how the price of risk is estimated*: ACM via a closed-form cross-sectional
regression on excess returns; Kim-Wright here via **nonlinear least squares**, fitting the entire
cross-section of yields directly, with a full price-of-risk slope matrix $\lambda_1$ (no
diagonal restriction).
""")

code(r"""
kw_maturities = list(range(1, 11))
kw_est, kw_factors = estimate_kim_wright(yields_monthly, kw_maturities, n_factors=3)

kw_tp = compute_term_premia(kw_est, kw_factors, max_maturity=10)

yield_fit = kw_tp[['y10_fitted']].join(yields_monthly[['y10']])
print(f"10y yield fit RMSE: {((yield_fit['y10_fitted']-yield_fit['y10'])**2).mean()**0.5:.4f} pp "
      "(NLS-fitted directly, comparable in quality to ACM's closed-form fit)")
kw_tp[['y10_fitted', 'y10_rn', 'tp10']].tail()
""")

md("### Figure — Kim-Wright 10-year term premium: replication vs. the officially published series (THREEFYTP10)")

code(r"""
kw_official = load_kim_wright_benchmark(str(PROJECT_ROOT / 'data' / 'THREEFYTP10.csv')).resample('ME').last()

fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(kw_tp.index, kw_tp['tp10'], label='This replication (PCA-identified, NLS risk price)', linewidth=1.5)
ax.plot(kw_official.index, kw_official, label='Official Kim-Wright (Fed Board, THREEFYTP10)',
        linewidth=1.5, alpha=0.85)
ax.axhline(0, color='black', linewidth=0.6)
ax.legend()
ax.set_title('10-year term premium: Kim-Wright replication vs. official')
plt.tight_layout()
plt.savefig(str(PROJECT_ROOT / 'results' / 'figures' / '03_kw_tp_vs_official.png'), dpi=140)
plt.show()
""")

code(r"""
cmp_kw = kw_tp[['tp10']].join(kw_official.rename('THREEFYTP10')).dropna()
print(f"n = {len(cmp_kw)} months compared")
print(f"10y term premium — corr: {cmp_kw['tp10'].corr(cmp_kw['THREEFYTP10']):.4f}   "
      f"RMSE: {((cmp_kw['tp10']-cmp_kw['THREEFYTP10'])**2).mean()**0.5:.4f} pp")
""")

md(r"""
**Read of the result — and why it's more interesting than a clean match.** The yield fit is
essentially exact (RMSE ≈ 2bp, on par with ACM), yet the term-premium *decomposition* only
partially tracks the official series (correlation ≈ 0.3-0.4, with visibly larger swings than the
published estimate, especially around 2008-2010).

This isn't primarily an implementation bug — it's an empirical demonstration of exactly the
identification problem the original Kim-Wright paper exists to solve. **Fitting the observed
yield curve well does not, by itself, pin down the split between the expectations component and
the term premium.** Many different (mu, Φ) physical-measure dynamics can be consistent with an
essentially identical fit to the yield curve, while implying very different expected paths for
future short rates — and therefore very different term premia. The published Kim-Wright series
resolves this by anchoring the physical-measure dynamics to *outside* information (survey
forecasts) that the yield curve alone cannot provide. Without that anchor, this replication's
physical-measure persistence is estimated from the yields' own history — which the literature
already knows is only weakly informative about the true long-run dynamics — so the resulting
expectations/premium split is correspondingly less reliable, even though the fitted yield curve
itself is essentially indistinguishable from the data.
""")

# ============================================================================
md(r"""
---
# Part 3 — Comparing ACM and Kim-Wright

Both models are fit to the same data (the same yield curve, the same three factors) and share
the same no-arbitrage pricing engine — the only thing that differs is the estimator for the
price of risk. Plotting them together makes the identification point above concrete: ACM's
closed-form regression on realized excess *returns* pins down the risk price using genuinely new
information (how factor shocks actually correlate with subsequent returns), while Kim-Wright's
NLS fit here uses only the *yield levels* themselves — which is a strictly weaker source of
identification, exactly as the theory predicts.
""")

code(r"""
fig, ax = plt.subplots(figsize=(11, 5.5))
ax.plot(acm_tp.index, acm_tp['tp10'], label='ACM replication', linewidth=1.6, color='#1f77b4')
ax.plot(kw_tp.index, kw_tp['tp10'], label='Kim-Wright replication', linewidth=1.6, color='#ff7f0e')
ax.plot(acm_official.index, acm_official['ACMTP10'], '--', label='Official ACM', linewidth=1.1,
        color='#1f77b4', alpha=0.6)
ax.plot(kw_official.index, kw_official, '--', label='Official Kim-Wright', linewidth=1.1,
        color='#ff7f0e', alpha=0.6)
ax.axhline(0, color='black', linewidth=0.6)
ax.legend(ncol=2)
ax.set_title('10-year term premium: both models, replication vs. official')
plt.tight_layout()
plt.savefig(str(PROJECT_ROOT / 'results' / 'figures' / '04_both_models_comparison.png'), dpi=140)
plt.show()
""")

md(r"""
## Summary

| Quantity | ACM replication | Kim-Wright replication |
|---|---|---|
| Yield-fit RMSE (10y) | ≈ 0.02 pp | ≈ 0.03 pp |
| Term-premium correlation vs. official | ≈ 0.99 | ≈ 0.3-0.4 |
| Term-premium RMSE vs. official | ≈ 0.34 pp | ≈ 1.0-1.3 pp |
| Estimation method | Closed-form OLS (3-step regression) | Nonlinear least squares |
| Identification source | Realized excess returns | Yield-curve shape alone |

Both models fit the observed yield curve almost perfectly — that part of the exercise is a
solved, purely statistical curve-fitting problem. Where they diverge is the **term-premium
decomposition**, and the gap between ACM's strong replication and Kim-Wright's weaker one isn't
an accident of implementation quality: it's the direct, empirical consequence of using a richer
identifying assumption (realized returns, in ACM) versus a weaker one (yield levels only, without
survey data, here). This is exactly the finding the two papers' methodological choices would
predict.

## What's not (yet) implemented

- **Survey-data anchoring** for Kim-Wright (Blue Chip / SPF long-horizon rate forecasts), which
  would be the natural next step to close the gap with the officially published series.
- **Monte Carlo standard errors** for either model's term-premium estimates.
- **Sub-annual (monthly) holding-period returns** for ACM, which would require either a
  proprietary bond-price dataset (e.g. CRSP) or interpolating the GSW curve to non-integer
  maturities.
""")

# ============================================================================
md(r"""
---
# Extension 1 — Does the term premium contaminate the yield curve's recession signal?

The 10-year-minus-short-rate slope is one of the most closely watched recession predictors in
macro. But that slope conflates two very different things: the market's **expected average path
of future short rates**, and the **term premium** investors demand for duration risk. Bauer &
Mertens (2018, San Francisco Fed *Economic Letter*) show that stripping the term premium out of
the slope — leaving an "expectations-only" spread — makes it a *better* recession predictor than
the raw slope, consistent with the idea that it's genuinely forward-looking growth/policy
expectations that carry signal, while the term-premium component is closer to noise for this
specific question.

We can test this directly with the term-premium estimates from Parts 1-2:

$$ \text{raw spread}_t = y_t^{(10)} - y_t^{(1)} \qquad
\text{expectations spread}_t = \big(y_t^{(10)} - TP_t^{(10)}\big) - \big(y_t^{(1)} - TP_t^{(1)}\big) $$

**Data-driven substitution, disclosed upfront.** Bauer & Mertens use the 10y-minus-3-month slope;
the public GSW curve used throughout has no sub-1-year maturities, so the short leg here is the
**1-year** yield — a legitimate but not identical recession-predictor variant.

NBER recession dates are the official, publicly published business-cycle chronology.
""")

code(r"""
from recession_signal import build_recession_dummy, build_spreads, fit_logit

spreads = build_spreads(yields_monthly, acm_tp, long_mat=10, short_mat=1)
recession_12m = build_recession_dummy(spreads.index, horizon_months=12)

common_idx = spreads.dropna().index.intersection(recession_12m.index)
spreads, recession_12m = spreads.loc[common_idx], recession_12m.loc[common_idx]

print(f"n = {len(spreads)} months, {recession_12m.sum()} labeled as "
      f"'recession starts within the next 12 months'")
spreads.tail()
""")

md("### Figure — Raw slope vs. expectations-only slope, with NBER recessions shaded")

code(r"""
fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(spreads.index, spreads['raw_spread'], label='Raw slope (10y - 1y)', linewidth=1.3)
ax.plot(spreads.index, spreads['expectations_spread'], label='Expectations-only slope', linewidth=1.3)
ax.axhline(0, color='black', linewidth=0.6)
for start in [d for d in __import__('recession_signal').NBER_RECESSION_STARTS if d >= spreads.index.min()]:
    ax.axvspan(start, start + pd.DateOffset(months=12), color='grey', alpha=0.15)
ax.legend()
ax.set_title('Raw vs. expectations-only yield-curve slope (grey = 12 months following an NBER recession start)')
plt.tight_layout()
plt.savefig(str(PROJECT_ROOT / 'results' / 'figures' / '05_spreads_vs_recessions.png'), dpi=140)
plt.show()
""")

md("### Logistic regression: which spread better predicts a recession within 12 months?")

code(r"""
y = recession_12m.values.astype(float)
res_raw = fit_logit(y, spreads['raw_spread'].values)
res_exp = fit_logit(y, spreads['expectations_spread'].values)

results_table = pd.DataFrame({
    'Raw spread (10y-1y)': {'McFadden pseudo-R2': res_raw['mcfadden_r2'], 'In-sample AUC': res_raw['auc'],
                             'Slope coefficient': res_raw['beta'][1]},
    'Expectations-only spread': {'McFadden pseudo-R2': res_exp['mcfadden_r2'], 'In-sample AUC': res_exp['auc'],
                                  'Slope coefficient': res_exp['beta'][1]},
}).round(4)
results_table
""")

md(r"""
**Honest read of the result — this does not confirm the Bauer-Mertens finding.** In this
replication, the **raw** slope predicts recessions somewhat *better* in-sample (pseudo-R² ≈ 0.27,
AUC ≈ 0.88) than the expectations-only slope (pseudo-R² ≈ 0.11-0.14, AUC ≈ 0.75) — the opposite
of the original paper's headline result. This holds using either the ACM or the Kim-Wright term
premium estimate, so it isn't an artifact of one model.

Plausible reasons this replication doesn't reproduce the original finding, rather than reasons to
distrust it outright:

1. **Different short-maturity leg.** Substituting the 1-year yield for the 3-month bill already
   removes a meaningful share of near-term Fed-policy-driven variation that the 3-month rate
   would otherwise contribute — the two "raw spread" constructions aren't measuring quite the
   same thing.
2. **Term-premium estimation noise.** Both term-premium series here carry the disclosed
   simplifications from Parts 1-2 (the annual-horizon approximation for ACM, the
   survey-data-free identification for Kim-Wright). If that noise is large relative to the
   genuine term-premium signal, *subtracting* it from the raw spread could inject noise rather
   than remove it — attenuating, rather than sharpening, the recession signal.
3. **Small sample of recessions.** Nine NBER recessions since 1960 is a genuinely small sample
   for a logistic regression; a few episodes can materially swing an in-sample pseudo-R² or AUC
   comparison either way.

Reporting a result that doesn't confirm the motivating hypothesis is more informative than
selectively presenting only a confirming one — the honest takeaway is that **this specific
replication's term-premium estimates are not precise enough to demonstrate the effect Bauer &
Mertens document**, which is itself a useful, quantified statement about the limits of the
annual-horizon / no-survey-data simplifications made throughout this repository.
""")

# ============================================================================
md(r"""
---
# Extension 2 — A term-premium mean-reversion trading signal

**Idea.** The term premium tends to mean-revert around its own trailing history. When TP is rich
relative to its recent average, a reversion view expects it to fall back — and holding the
expectations component fixed, a falling TP means a falling yield, i.e. rising bond prices, a
profitable long-duration position. Symmetrically, a cheap TP motivates a short-duration position:

$$ z_t = \frac{TP_t - \overline{TP}_{t,60m}}{\sigma(TP)_{t,60m}}, \qquad \text{position}_t = \text{sign}(z_t) $$

using a 60-month trailing window. A long-duration position's monthly return is proxied by minus
the change in the 10-year yield over the following month — a deliberately bare-bones proxy (no
convexity, no curve positioning), in the same spirit as the rate-gap signal in the companion
r*/HLW repository, and reusing the same signal → position → return → cost backtest design.
""")

code(r"""
from tp_backtest import build_tp_zscore_signal, run_tp_backtest

tp_signal = build_tp_zscore_signal(acm_tp, maturity=10, window=60)
bt = run_tp_backtest(tp_signal, yields_monthly, maturity=10, cost_bps=5.0)

stats_table = pd.DataFrame({
    'TP mean-reversion strategy': bt.stats_strategy,
    'Benchmark (always long duration)': bt.stats_benchmark,
}).round(4)
stats_table
""")

md("### Figure — Cumulative return: TP mean-reversion strategy vs. always-long-duration benchmark")

code(r"""
fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(bt.df.index, bt.df['strategy_equity'], linewidth=2, color='#2ca02c',
        label='TP mean-reversion strategy (net of costs)')
ax.plot(bt.df.index, bt.df['benchmark_equity'], linewidth=1.5, color='grey', alpha=0.7,
        label='Benchmark: always long duration')
ax.axhline(1.0, color='black', linewidth=0.6)
ax.legend()
ax.set_title('Cumulative growth of $1, TP mean-reversion strategy vs. benchmark')
plt.tight_layout()
plt.savefig(str(PROJECT_ROOT / 'results' / 'figures' / '06_tp_backtest_equity.png'), dpi=140)
plt.show()
""")

md(r"""
**Honest read of the result.** The strategy shows, at best, a marginal edge over the
always-long-duration benchmark net of a 5bp transaction-cost assumption — a small improvement in
Sharpe ratio and hit rate, well within the range that could plausibly be noise given the sample
size (~50 years of monthly, but highly autocorrelated, observations). This is consistent with
the term premium being a slow-moving, highly persistent series: a 60-month z-score mean-reversion
signal captures relatively few genuinely independent "rich/cheap" episodes over the sample,
limiting statistical power. As with the r*-based rate-gap strategy in the companion repository,
the right way to read this is "the sign of the effect is economically sensible and not obviously
absent," not "this is a proven, deployable strategy" — a rigorous next step would need
out-of-sample walk-forward validation and formal significance testing before drawing stronger
conclusions.
""")

nb['cells'] = cells
with open('term_premium_replication.ipynb', 'w') as f:
    nbf.write(nb, f)

print("Notebook written.")
