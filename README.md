# Treasury Term Premium — Replicating ACM and Kim-Wright, in Python

A from-the-papers Python replication of the two term-structure models the Federal Reserve uses
to decompose Treasury yields into an expectations component and a **term premium**:

- Adrian, T., Crump, R.K. and Moench, E. (2013), *Pricing the Term Structure with Linear
  Regressions*, Journal of Financial Economics, 110(1), 110-138.
- Kim, D.H. and Wright, J.H. (2005), *An Arbitrage-Free Three-Factor Term Structure Model and
  the Recent Behavior of Long-Term Yields and Distant-Horizon Forward Rates*, FEDS 2005-33,
  Federal Reserve Board.

Both models decompose a long-term yield into (a) the market's expected average path of future
short rates, and (b) the extra compensation investors demand for holding duration risk. Getting
that split right matters: a rise in the 10-year yield driven by rate-hike expectations has very
different implications than one driven by a repriced term premium.

## Status

- ✅ **ACM** — three-step, closed-form OLS estimation (PCA factors → VAR(1) → cross-sectional
  regression on excess returns, no-arbitrage price of risk in closed form). Validated against
  the officially published NY Fed series: fitted-yield correlation ≈ 0.99998 (RMSE ≈ 2bp),
  term-premium correlation ≈ 0.99 (RMSE ≈ 0.34pp) over 1971-2026.
- ✅ **Kim-Wright** — same three-factor state and no-arbitrage pricing engine as ACM, price of
  risk estimated instead by nonlinear least squares on the full yield cross-section. Fitted-yield
  quality matches ACM (RMSE ≈ 3bp), but the term-premium decomposition only partially tracks the
  officially published series (correlation ≈ 0.3-0.4) — see below for why that's the expected,
  informative result rather than an implementation failure.
- ✅ **Extension 1 — does the term premium contaminate the recession signal?** Tests whether
  stripping the term premium out of the yield-curve slope improves its recession-predicting
  power (following Bauer & Mertens, 2018). Result, reported honestly: in this replication, the
  **raw** slope predicts better in-sample than the expectations-only slope — the opposite of the
  motivating hypothesis — with a disclosed discussion of why (short-leg substitution, term-premium
  estimation noise, small recession sample).
- ✅ **Extension 2 — a term-premium mean-reversion trading signal.** A no-hindsight duration
  z-score signal on the 10-year term premium, backtested net of transaction costs against an
  always-long-duration benchmark, reusing the same signal/backtest design as the companion r*
  repository.
- 🔜 **Further extension** — survey-data anchoring (Blue Chip / SPF) for Kim-Wright.

## The central finding

Both models fit the *observed yield curve* almost perfectly — that part is a solved curve-fitting
problem. Where they diverge is the **decomposition** into expectations and term premium. ACM
identifies the price of risk from realized excess *returns* — genuinely new information beyond
the yield curve's shape. Kim-Wright, without survey data, can only be identified here from *yield
levels* — a strictly weaker source of information, and the theory predicts exactly this: many
different physical-measure dynamics can fit an (almost) identical yield curve while implying very
different term premia. This replication makes that identification problem *empirically visible*:
Kim-Wright's fitted yields are as good as ACM's, but its risk decomposition is far more volatile
and far less aligned with the officially published (survey-anchored) series — precisely why the
original Kim-Wright paper needed the survey-forecast anchor in the first place.

![Both models vs. official](results/figures/04_both_models_comparison.png)

## Repository structure

```
term-premium-python/
├── README.md
├── requirements.txt
├── data/
│   ├── feds200628.csv              # Gürkaynak-Sack-Wright zero-coupon yield curve (Fed Board)
│   ├── ACMTermPremium.xls          # official ACM estimates (NY Fed)
│   └── THREEFYTP10.csv             # official Kim-Wright 10y term premium (Fed Board / FRED)
├── src/
│   ├── data_loader.py              # loads all three data sources
│   ├── acm.py                      # PCA factors, VAR(1), no-arbitrage pricing recursion, ACM estimator
│   ├── kim_wright.py                # Kim-Wright estimator (NLS), reuses acm.py's pricing engine
│   ├── recession_signal.py          # raw vs expectations-only spread, NBER recession logit
│   └── tp_backtest.py               # term-premium mean-reversion signal + backtest
├── notebooks/
│   ├── build_notebook.py           # generates the notebook (for reproducibility)
│   └── term_premium_replication.ipynb   # the complete narrative — start here
└── results/
    ├── figures/                    # yield curve, term premium, recession-spread, backtest charts
    └── tables/
```

## Getting started

```bash
pip install -r requirements.txt
jupyter notebook notebooks/term_premium_replication.ipynb
```

Runs in well under a minute — both models are estimated by direct OLS/NLS, no iterative
maximum-likelihood optimization needed (unlike the companion HLW r* replication in this same
portfolio, which uses a genuinely slow Kalman-filter MLE).

## Data sources

- Zero-coupon yield curve: [Federal Reserve Board — Nominal Yield
  Curve](https://www.federalreserve.gov/data/nominal-yield-curve.htm) (Gürkaynak, Sack & Wright,
  2007).
- ACM term premium: [Federal Reserve Bank of New York — Treasury Term
  Premia](https://www.newyorkfed.org/research/data_indicators/term-premia-tabs).
- Kim-Wright term premium: [FRED — THREEFYTP10](https://fred.stlouisfed.org/series/THREEFYTP10).

## References

- Cochrane, J.H. and Piazzesi, M. (2005), "Bond Risk Premia," American Economic Review, 95(1).
- Joslin, S., Singleton, K.J. and Zhu, E. (2011), "A New Perspective on Gaussian Dynamic Term
  Structure Models," Review of Financial Studies, 24(3).
