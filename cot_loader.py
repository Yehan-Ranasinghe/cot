"""
COT Positioning Loader — point-in-time aware.

The CFTC Commitment of Traders report is published WEEKLY (Fridays), but the
data it reports is as-of the prior TUESDAY. This 3-day gap is the entire game:
if you align a signal to the Tuesday date and then trade on that Tuesday, you
are using data that did not exist yet (it was released the following Friday).

Every function here keeps two dates explicit:
    report_date    -> the Tuesday the positions were measured (CFTC's date)
    release_date   -> the Friday the public could first act on it
You build signals on report_date but may only ACT from release_date onward.
"""

from __future__ import annotations
import pandas as pd
import numpy as np


CFTC_RELEASE_LAG = pd.Timedelta(days=3)  # Tuesday report -> Friday release


def add_release_date(df: pd.DataFrame, report_col: str = "report_date") -> pd.DataFrame:
    """Attach the date the data actually became public. Use THIS for any
    backtest entry, never the report date."""
    out = df.copy()
    out["release_date"] = pd.to_datetime(out[report_col]) + CFTC_RELEASE_LAG
    return out


def net_spec_position(df: pd.DataFrame) -> pd.Series:
    """Non-commercial (speculative) net = longs - shorts.
    Speculators are the 'smart-money-chasing-momentum' crowd; commercials are
    the hedgers on the other side. Extreme spec positioning is the classic
    contrarian setup."""
    return df["noncomm_long"] - df["noncomm_short"]


def positioning_zscore(net: pd.Series, lookback: int = 156) -> pd.Series:
    """Z-score of net positioning vs a TRAILING window (default ~3yrs of weeks).

    Critical: the window is trailing-only (min_periods enforced, shift handled
    by caller). A z-score computed over the full history would leak the future
    into the past — a classic look-ahead bug. We compute mean/std on data up to
    and including t, which is legitimate because that data was all known by t.
    """
    roll = net.rolling(window=lookback, min_periods=52)
    z = (net - roll.mean()) / roll.std()
    return z


def crowding_flag(z: pd.Series, threshold: float = 2.0) -> pd.Series:
    """Label extreme positioning. +1 = crowded long (reversal-DOWN risk),
    -1 = crowded short (reversal-UP risk), 0 = neutral."""
    flag = pd.Series(0, index=z.index)
    flag[z >= threshold] = 1
    flag[z <= -threshold] = -1
    return flag
