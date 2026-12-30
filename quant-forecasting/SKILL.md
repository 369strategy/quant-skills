---
name: quant-forecasting
description: "Forecasting and how to judge it: SARIMAX, naive benchmarks, rolling out-of-sample tests, Diebold-Mariano and Clark-West comparisons, Brier score with calibration, CRPS and prediction-interval checks; points to GARCH volatility forecasts. Use when predicting a time series, comparing forecasting models, or scoring probabilities, including whether a model beats the odds of a prediction market or bookmaker."
---

# Forecasting

```python
import os, sys, numpy as np
np.set_printoptions(legacy="1.25")                    # plain numbers when printing results
sys.path.insert(0, os.path.expanduser("~/.claude/skills/quant-forecasting/scripts"))
import forecast as fc
```

**Certainty: always ask.** Before any test, range or verdict, ask the user how sure it must be: one level or several (90%, 95%, 99%, any number). Pass their levels on and report each: `~/.claude/skills/quant-review/references/certainty.md`.

## A number (price, volume, funding, volatility)

1. **Benchmarks first**: `fc.naive`, `fc.seasonal_naive(24)`, `fc.historical_mean`. For prices, naive is close to unbeatable.
2. **Model**: `s = fc.select_sarimax(y, max_p=3, max_q=3)`. Decide differencing with `stationarity` in quant-timeseries-pairs, not with AIC. `leftover_autocorr_p` under 0.05 means structure remains.
3. **Rolling test**:
   ```python
   t = fc.rolling_origin(y, {"naive": fc.naive, "ar": fc.sarimax((1, 0, 0), trend="c")}, horizon=1, initial=250)
   fc.compare_forecasts(t, benchmark="naive", horizon=1)
   ```
   Use `nested=True` when the model contains the benchmark (AR against mean); the ordinary test then almost never finds an improvement.
4. **Outside variables** must be known at forecast time. Feeding actual future values is the classic SARIMAX look-ahead.

An R-squared near 1 on price levels is the naive forecast in disguise. Judge on changes, against naive.

## Volatility (GARCH)

The code is in **quant-timeseries-pairs**: `garch` (forecast from today), `garch_forecasts` (walk-forward, for tests), `ewma_vol`, `regime_probabilities`, and `compare_vol_forecasts` to see which is better. Load that skill. Volatility is far easier to forecast than price direction.

## A probability

```python
fc.brier(p, y)                                          # score, skill, reliability, resolution, table
fc.calibration_test(p, y, clusters=event_id)            # slope under 1 = overconfident; ["recalibrate"](0.70)
fc.compare_probabilities(p_model, p_mid, y, clusters=event_id)   # negative difference = model better
fc.market_weight(p_model, p_mid, y, clusters=event_id)  # does the model add anything to the price? 0 = no
```

**Better forecast and tradable profit are two questions.** For profit, take the rows where the model is above ask + fee and test `y - ask - fee` per contract with `mean_test(..., clusters=event_id)` in quant-stat-tests. Compare with buying everything: if that does as well, the profit is not the model's. Then `trades_needed` for how many more bets it takes to know.

- Compare forecasters only on the **same** events. Brier scores from different question sets measure how hard the questions were.
- Beating the base rate is easy. The bar is the market price at the moment you could have traded. Use the **mid** to compare forecasts and the **ask** for profit and stakes. With only the ask, say that half the spread flatters the model.
- Outcomes of one match, election or day are one cluster.
- A forecast that is better on Brier but only where nobody quotes is not tradable.
- 200 events rarely separate two good forecasters. Report the interval.

Turning a probability into a stake: quant-bet-sizing.

**Costs and latency first.** Before calling anything tradable, ask the user which exchange, broker or data feed they use, their fees, median and average spread, order size and latency (where it runs, median and p99 delay). Offer to pull the history, or to build a recorder if there is none, at the frequency they want: `costs-first.md` and `latency-first.md` in `~/.claude/skills/quant-microstructure/references/`.

## A whole distribution

`fc.crps(samples, actual)` to score, `fc.pit_test(samples, actual)` for the width. Most model intervals are too narrow because they ignore parameter error: check that a stated 80% range really held about 80% of outcomes.

## Limits: warn about these

End every answer that gives a result with **Limits**: the one to three rows below that matter most for this data, in plain words, saying which way the result would be wrong. When the data clearly breaks a row, say so before the result, not after it. Leave out rows that do not apply.

| Method | Assumes or ignores | So the result |
|---|---|---|
| `naive`, `seasonal_naive`, `drift`, `historical_mean` | nothing changes | benchmarks, but hard to beat on prices |
| `sarimax`, `select_sarimax` | linear, stable, constant variance, normal errors | intervals too narrow for returns; breaks at regime changes; prices are hardly forecastable with it |
| Picking the order by AIC | one winner among many | the winner's fit is flattered: judge it only in `rolling_origin` |
| `rolling_origin` | data as known then; models chosen before the test | trying many models on the same test is overfitting again |
| `compare_forecasts` | stable loss difference | small samples rarely separate two models; more accurate is not more profitable |
| `brier` | same set of questions | cannot be compared across question sets; hides rare disasters |
| `calibration_test` | a straight line in log-odds; enough outcomes near 0 and 1 | says little at extreme probabilities |
| `market_weight`, `compare_probabilities` | price and forecast from the same moment; the past edge persists | a late or stale market price makes your model look better than it is |
| `crps`, `pit_test` | draws from the whole predictive distribution | can pass overall and fail in the tail |
