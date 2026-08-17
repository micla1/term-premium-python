"""
A simple, honestly-scoped term-premium mean-reversion trading signal and
backtest, in the same spirit as the rate-gap signal in the companion
r*/HLW repository (same signal -> position -> return -> cost design).

Idea: the term premium tends to mean-revert around its own trailing
history. When TP is rich relative to its recent average (z-score high),
a reversion view expects TP to fall back down; holding the expectations
component fixed, a falling TP means a falling yield, i.e. rising bond
prices -- a profitable long-duration position. Symmetrically, a cheap TP
(z-score low) motivates a short-duration position.

    z_t = (TP_t - rolling_mean(TP, window)) / rolling_std(TP, window)
    position_t = sign(z_t)   [+1 long duration, -1 short duration]

A long-duration position's return is proxied by minus the change in the
10-year yield over the following period (it gains when yields fall).
This is a deliberately bare-bones proxy (no convexity, no curve
positioning) -- the point is to test whether the signal has *any*
directional information before building anything more elaborate.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def build_tp_zscore_signal(term_premia_pct: pd.DataFrame, maturity: int = 10,
                            window: int = 60) -> pd.DataFrame:
    tp = term_premia_pct[f"tp{maturity:02d}"]
    roll_mean = tp.rolling(window).mean()
    roll_std = tp.rolling(window).std()
    z = (tp - roll_mean) / roll_std

    df = pd.DataFrame({"tp": tp, "z": z})
    df["position"] = np.sign(df["z"])
    return df.dropna()


def _perf_stats(returns: pd.Series, periods_per_year: int = 12) -> dict:
    returns = returns.dropna()
    ann_return = returns.mean() * periods_per_year
    ann_vol = returns.std() * np.sqrt(periods_per_year)
    sharpe = ann_return / ann_vol if ann_vol > 0 else np.nan
    equity = (1 + returns).cumprod()
    max_dd = (equity / equity.cummax() - 1).min()
    hit_rate = (returns > 0).mean()
    return {
        "Annualized return": ann_return,
        "Annualized vol": ann_vol,
        "Sharpe ratio": sharpe,
        "Max drawdown": max_dd,
        "Hit rate": hit_rate,
        "Total return": equity.iloc[-1] - 1 if len(equity) else np.nan,
    }


@dataclass
class TPBacktestResult:
    df: pd.DataFrame
    stats_strategy: dict
    stats_benchmark: dict


def run_tp_backtest(signal_df: pd.DataFrame, yields_pct: pd.DataFrame, maturity: int = 10,
                     cost_bps: float = 5.0) -> TPBacktestResult:
    df = signal_df.copy()
    y = yields_pct[f"y{maturity:02d}"].reindex(df.index)
    df["yield_next"] = y.shift(-1)
    df["delta_yield"] = df["yield_next"] - y
    df["gross_return"] = df["position"] * (-df["delta_yield"]) / 100

    df["position_change"] = df["position"].diff().abs().fillna(df["position"].abs())
    df["cost"] = df["position_change"] * (cost_bps / 10000)
    df["net_return"] = df["gross_return"] - df["cost"]
    df["benchmark_return"] = (-df["delta_yield"]) / 100

    df = df.dropna(subset=["net_return", "benchmark_return"])
    df["strategy_equity"] = (1 + df["net_return"]).cumprod()
    df["benchmark_equity"] = (1 + df["benchmark_return"]).cumprod()

    return TPBacktestResult(
        df=df,
        stats_strategy=_perf_stats(df["net_return"]),
        stats_benchmark=_perf_stats(df["benchmark_return"]),
    )
