"""
End-to-end demo on SYNTHETIC data so the pipeline is provably runnable before
you plug in real CFTC + price data. Replace `make_synthetic()` with real loaders:
  - COT: CFTC publishes free weekly txt/csv (Legacy & Disaggregated reports).
  - Price: weekly close of the matching future/ETF (e.g. ES future or SPY).
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
from cot_loader import add_release_date, net_spec_position, positioning_zscore, crowding_flag
from backtest import forward_return, conditional_stats, failure_report

rng = np.random.default_rng(42)

def make_synthetic(n_weeks=400):
    dates = pd.bdate_range("2018-01-02", periods=n_weeks, freq="W-TUE")
    # mean-reverting spec positioning with noise
    net = np.zeros(n_weeks); 
    for i in range(1, n_weeks):
        net[i] = 0.95 * net[i-1] + rng.normal(0, 8000)
    price = 100 * np.exp(np.cumsum(rng.normal(0.0008, 0.02, n_weeks)))
    return pd.DataFrame({
        "report_date": dates,
        "noncomm_long": 100000 + net/2 + rng.normal(0, 2000, n_weeks),
        "noncomm_short": 100000 - net/2 + rng.normal(0, 2000, n_weeks),
        "price": price,
    })

df = make_synthetic()
df = add_release_date(df)
df["net_spec"] = net_spec_position(df)
df["z"] = positioning_zscore(df["net_spec"])
df["flag"] = crowding_flag(df["z"], threshold=2.0)

# point-in-time: forward return measured from the price series, signal known at t
df = df.set_index("report_date")
df["fwd_4w"] = forward_return(df["price"], weeks=4)

stats = conditional_stats(df["flag"], df["fwd_4w"])
print("CONDITIONAL FORWARD-RETURN STATS (4-week horizon)\n")
print(stats.to_string(index=False))
print()
print(failure_report(stats))
print(f"\nWeeks flagged crowded: {(df['flag']!=0).sum()} of {len(df)}")
print("Note: synthetic data has no real edge by construction — this only proves the plumbing.")
