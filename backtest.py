"""
Honest backtest for the COT crowding signal.

Design principle: this is a RESEARCH backtest, not a strategy pitch. The goal
is to characterise whether extreme speculative positioning has any forward
relationship with returns — and to be loud about where it doesn't. A research
team trusts a candidate who shows the signal breaking more than one who hides it.

Entry rule under test:
    When spec positioning is crowded (|z| >= threshold), take the CONTRARIAN
    side: crowded long -> expect mean reversion down, and vice versa.
    Entry is only permitted on/after release_date (point-in-time honest).
Evaluation:
    Forward N-week return of the underlying, conditioned on the flag.
    We report hit-rate, mean forward return, and — importantly — the
    distribution, regime-dependence, and sample size, because n is small.
"""

from __future__ import annotations
import pandas as pd
import numpy as np


def forward_return(price: pd.Series, weeks: int = 4) -> pd.Series:
    """N-week-ahead simple return, aligned to the signal date."""
    return price.shift(-weeks) / price - 1.0


def conditional_stats(flag: pd.Series, fwd_ret: pd.Series) -> pd.DataFrame:
    """Forward-return stats conditioned on the crowding flag.
    Contrarian expectation: crowded-long (+1) -> negative fwd ret,
    crowded-short (-1) -> positive fwd ret."""
    df = pd.DataFrame({"flag": flag, "fwd": fwd_ret}).dropna()
    rows = []
    for f, label in [(-1, "crowded_short"), (0, "neutral"), (1, "crowded_long")]:
        s = df.loc[df["flag"] == f, "fwd"]
        if len(s) == 0:
            continue
        rows.append({
            "regime": label,
            "n": len(s),
            "mean_fwd": s.mean(),
            "median_fwd": s.median(),
            "hit_rate_down": (s < 0).mean(),
            "std": s.std(),
        })
    return pd.DataFrame(rows)


def failure_report(stats: pd.DataFrame) -> str:
    """Plain-English honesty pass. Flags the things an interviewer will probe:
    small n, signal that doesn't separate, regime fragility."""
    notes = []
    crowded = stats[stats["regime"].str.startswith("crowded")]
    for _, r in crowded.iterrows():
        if r["n"] < 30:
            notes.append(
                f"- {r['regime']}: only n={int(r['n'])} observations. "
                f"Any edge here is statistically fragile; treat as directional, not tradable."
            )
        if abs(r["mean_fwd"]) < r["std"] / max(np.sqrt(r["n"]), 1) * 1.0:
            notes.append(
                f"- {r['regime']}: mean forward return ({r['mean_fwd']:.2%}) is within "
                f"one standard error of zero. The signal does not cleanly separate from noise."
            )
    if not notes:
        notes.append("- No automatic red flags, but cross-check regime stability before trusting.")
    return "FAILURE / CAVEAT REPORT\n" + "\n".join(notes)
