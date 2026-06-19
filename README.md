# COT Positioning Signal

Does extreme speculative positioning in CFTC Commitment-of-Traders data
precede mean reversion? A point-in-time-honest research study, not a strategy pitch.

## Why this project
Fund-flow / positioning research is the literal subject of the work. COT is the
cleanest free positioning dataset that exists. The hard parts it forces you to get
right — point-in-time alignment, trailing-window statistics, honest small-sample
reporting — are the same things a discretionary-PM-facing research team cares about.

## The one design decision that matters: point-in-time
COT positions are measured each **Tuesday** but only released the following
**Friday**. Aligning a signal to Tuesday and trading Tuesday uses data that did
not exist yet. `cot_loader.add_release_date()` keeps `report_date` (when measured)
and `release_date` (when actionable) separate. Signals are built on report_date;
entries are only permitted from release_date. This three-day discipline is what
"experience working with point-in-time data" means in practice.

The z-score uses a **trailing** window only (`positioning_zscore`), so the
normalisation never sees the future. A full-history z-score is the most common
look-ahead bug in this kind of work.

## What it computes
1. Net non-commercial (speculative) positioning = longs − shorts
2. Trailing z-score of that net (≈3yr window)
3. Crowding flag at |z| ≥ 2
4. Forward N-week return conditioned on the flag (contrarian hypothesis)
5. An automatic **failure/caveat report** — small n, no separation from noise

## Run it
```
pip install pandas numpy statsmodels
python3 run_demo.py        # synthetic data, proves the plumbing
```

## Wiring in real data (next steps)
- **COT:** CFTC publishes free weekly Legacy & Disaggregated reports (csv/txt).
  Replace `make_synthetic()` with a loader for your chosen market (e.g. E-mini
  S&P, crude, 10Y note).
- **Price:** weekly close of the matching future or ETF, aligned to report_date.
- Re-run; read the failure report before believing anything.

## What I'd claim about this in an interview
- I can handle release-lagged data without leaking the future.
- I report where the signal fails (small samples in the crowded tails) rather
  than cherry-picking the headline hit rate.
- The output is built to answer a PM's question ("is positioning crowded and
  which way?"), not to show off modelling.

## What this is NOT
Not a tradable strategy. Extreme positioning is rare, so the interesting buckets
are always small-n. It's a study of a relationship, honestly characterised.
