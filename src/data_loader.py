"""
Data loading for the term premium replication.

Sources (all official, publicly released by the Fed):
- Gurkaynak, Sack & Wright (2007) daily zero-coupon Treasury yield curve
  (Fed Board, 'feds200628.csv') -- the raw input for both ACM and Kim-Wright.
- Adrian, Crump & Moench (2013) term premium estimates (NY Fed,
  'ACMTermPremium.xls') -- benchmark for the ACM replication.
- Kim & Wright (2005) term premium estimate for the 10-year zero-coupon
  bond (Fed Board / FRED series THREEFYTP10, 'THREEFYTP10.csv') --
  benchmark for the Kim-Wright replication.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xlrd


GSW_MATURITIES = list(range(1, 31))  # SVENY01..SVENY30, in years


def load_gsw_yields(csv_path: str, maturities: list[int] | None = None) -> pd.DataFrame:
    """Load the daily Gurkaynak-Sack-Wright zero-coupon yield curve.

    Returns a DataFrame indexed by date, columns 'y01'..'yNN' (years),
    continuously-compounded zero-coupon yields in percent.
    """
    maturities = maturities or GSW_MATURITIES
    df = pd.read_csv(csv_path, skiprows=9)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.set_index("Date").sort_index()

    cols = {f"SVENY{m:02d}": f"y{m:02d}" for m in maturities}
    out = df[list(cols.keys())].rename(columns=cols)
    return out


def to_monthly(df: pd.DataFrame, how: str = "last") -> pd.DataFrame:
    """Resample a daily-indexed DataFrame to end-of-month observations,
    matching the frequency ACM and most academic term-structure papers use."""
    if how == "last":
        return df.resample("ME").last()
    raise ValueError(how)


def load_acm_benchmark(xls_path: str, sheet: str = "ACM Monthly") -> pd.DataFrame:
    """Load the officially published ACM fitted yields, term premia, and
    risk-neutral yields (1-10 year maturities), monthly."""
    wb = xlrd.open_workbook(xls_path)
    ws = wb.sheet_by_name(sheet)
    header = ws.row_values(0)
    rows = [ws.row_values(r) for r in range(1, ws.nrows)]
    df = pd.DataFrame(rows, columns=header)
    df["DATE"] = pd.to_datetime(df["DATE"], format="%d-%b-%Y")
    df = df.set_index("DATE").sort_index()
    return df


def load_kim_wright_benchmark(csv_path: str) -> pd.Series:
    """Load the officially published Kim-Wright 10-year term premium
    (THREEFYTP10, daily). Returns a Series indexed by date."""
    df = pd.read_csv(csv_path)
    date_col = "observation_date" if "observation_date" in df.columns else df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col).sort_index()
    return df["THREEFYTP10"].astype(float)
