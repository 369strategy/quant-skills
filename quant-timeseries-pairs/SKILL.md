---
name: quant-timeseries-pairs
description: "Time-series analysis for spreads, pairs, basis, funding and volatility: stationarity, cointegration, half-life, variance ratio, structural breaks, regimes, GARCH and range-based volatility. Use when the user asks whether a spread mean-reverts, wants to find or test pairs, a hedge ratio, half-life or z-score, volatility forecasts, autocorrelation, or whether a series changed its behaviour."
---

# Time series, spreads and volatility

```python
import os, sys, numpy as np
np.set_printoptions(legacy="1.25")                    # plain numbers when printing results
sys.path.insert(0, os.path.expanduser("~/.claude/skills/quant-timeseries-pairs/scripts"))
import tsa as ts
```

**Certainty: always ask.** Before any test, range or verdict, ask the user how sure it must be: one level or several (90%, 95%, 99%, any number). Pass their levels on and report each: `~/.claude/skills/quant-review/references/certainty.md`.

## Does this spread mean-revert?

1. **Weights fixed in advance** (basis, funding, 1:1, 3x ETF): `ts.stationarity(spread)`.
   **Hedge ratio estimated**: `ts.cointegration(log_y, log_x)`. Plain ADF on an estimated residual finds "cointegration" far too often, because the regression already made the residual look stationary.
2. **How fast?** `h = ts.half_life(spread)`. Quote `h["ci"]`, not the point. An upper end of infinity means it may not revert at all: a pure random walk of 500 points shows an OLS half-life around 80.
   If `h["noisy"]` is true, bounce or stale quotes make it look faster than it is: use `half_life_denoised`.
3. **Tradable?** A move of one standard deviation must exceed the round-trip cost of all legs, and the half-life must be shorter than the holding you can afford. Entry levels: `ou_bands` in quant-stochastic-models.
4. **Still the same?** `ts.level_shift(spread)` tests for a break at an unknown date. Funding regimes, index changes and contract rolls all shift the mean.
5. **Backtest** with `ts.zscore(spread, window=60)` (trailing only), then quant-backtest-validation.

Many pairs: `ts.pairs_scan(log_prices)`. 50 names give 1,225 pairs and about 61 false hits at 5%, hence the correction. Three or more series: `ts.johansen(df)`.

**Costs and latency first.** Before calling anything tradable, ask the user which exchange, broker or data feed they use, their fees, median and average spread, order size and latency (where it runs, median and p99 delay). Offer to pull the history, or to build a recorder if there is none, at the frequency they want: `costs-first.md` and `latency-first.md` in `~/.claude/skills/quant-microstructure/references/`.

## Trend or reversion in one price?

`ts.variance_ratio(log_price)`. On trade prices a ratio under 1 at lag 2 is usually bid-ask bounce: repeat it on mid prices.

## Volatility

| Need | Call |
|---|---|
| Size positions (no look-ahead) | `ts.ewma_vol(returns, halflife=30, periods_per_year=365)` |
| Best estimate from candles | `ts.ohlc_vol(df, periods_per_year=365, method="rogers_satchell")` for 24/7 markets, `yang_zhang` for stocks |
| **GARCH forecast from today** for the next 10 periods, persistence, crash asymmetry | `ts.garch(returns, periods_per_year=365, horizon=10, asymmetric=True)` |
| **GARCH forecasts for every past date**, no look-ahead | `ts.garch_forecasts(returns, periods_per_year=365, horizon=10)` |
| Which forecast is better | `ts.compare_vol_forecasts(realized_var, f1, f2)` |

GARCH parameters fitted on all data are look-ahead when used in a backtest: use `garch_forecasts` there. Test it against the simple one before trusting it, both made with past data only:

```python
g = ts.garch_forecasts(returns, periods_per_year=365)
e = ts.ewma_vol(returns, halflife=30, periods_per_year=365)
ts.compare_vol_forecasts(returns ** 2 * 365, g ** 2, e ** 2)      # negative qlike_diff = GARCH better
```

For regimes use `ts.regime_probabilities(returns)`, which only looks back; smoothed regime charts from ordinary HMM code do not.

Forecasting the level of a series (SARIMAX and friends): quant-forecasting.

## Traps

- Correlation of price levels means nothing. Correlate returns, or test cointegration of levels.
- Asynchronous closes (US stocks against 24/7 crypto) create false lead-lag and too-small betas.
- Resampling without `label="right", closed="right"` puts the future into the bar.
- Hurst exponents from R/S on short samples do not separate trend from noise. Use the variance ratio.

## Limits: warn about these

End every answer that gives a result with **Limits**: the one to three rows below that matter most for this data, in plain words, saying which way the result would be wrong. When the data clearly breaks a row, say so before the result, not after it. Leave out rows that do not apply.

| Method | Assumes or ignores | So the result |
|---|---|---|
| `stationarity` | one regime, enough history | low power: "not stationary" may be too little data; a break looks like a unit root |
| `cointegration`, `johansen` | a constant hedge ratio over the whole sample | past cointegration often ends, without notice |
| `pairs_scan` | corrects only for the pairs scanned here | survivors are still candidates: test them on new data |
| `half_life` | steady pull at every distance (AR(1)) | too quick with bounce or stale quotes, wrong if the spread has shifted |
| `variance_ratio` | average over the sample | trend and reversion periods cancel out; bounce looks like reversion |
| `zscore` | recent mean and spread are the right ones | a "3 sigma" gap may be a new level, and the loss has no limit |
| `ohlc_vol` | frequent trading, right highs and lows | too low when trading is thin; one bad tick inflates it |
| `ewma_vol` | tomorrow resembles recent days | late: too low just before a crash, too high after it |
| `garch`, `garch_forecasts` | stable parameters, 1000+ rows, one volatility process | misses jumps and scheduled events; full-sample fit is look-ahead in a backtest; with `no_long_run` true a forecast beyond a few days is only today's vol carried forward |
| `compare_vol_forecasts` | the realised measure is unbiased | a biased proxy picks the wrong winner |
| `level_shift` | at most one break | several shifts can hide each other; the date is rough |
| `regime_probabilities` | a fixed number of regimes, normal within each | labels arrive late, and two regimes may just be fat tails |
