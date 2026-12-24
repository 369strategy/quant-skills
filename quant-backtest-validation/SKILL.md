---
name: quant-backtest-validation
description: "Audits a backtest for look-ahead, survivorship, bad data, unrealistic fills, missing costs, overfitting and fragility. Use whenever a backtest is written, reviewed or looks too good, when parameters were optimised, before a strategy goes to paper or live, or when the user mentions deflated Sharpe, PBO, walk-forward, robustness, placebo, purged cross-validation, survivorship bias or curve fitting."
---

# Can this backtest be believed?

Start with `full_review` in quant-review: it runs most of the steps below in one call and lists what it could not check. Then go deeper where it found something, in this order. When a step fails, stop trusting the headline number, but finish steps 0-3 and measure how much each flaw is worth: the user wants to know what kills it, not only that something is wrong.

```python
import os, sys, numpy as np
np.set_printoptions(legacy="1.25")                    # plain numbers when printing results
sys.path.insert(0, os.path.expanduser("~/.claude/skills/quant-backtest-validation/scripts"))
import backtest_checks as bt
```

## 0. Reproduce it, then compare with doing nothing

```python
h = bt.versus_holding(net, returns, periods_per_year=365)    # same assets, just held
```

For anything mostly long this comes first and often ends the review: Sharpe 1.9 in a market where holding also gave 1.9 is zero. From here on use `h["excess"]` instead of the raw returns in steps 4 and 5. Every test below asks "better than zero?", and in a bull market everything is.

## 1. Data

```python
bt.audit_prices(prices)                       # splits, frozen prices, spikes, holes
u = bt.audit_universe(membership, prices)     # asset, start, end as recorded AT THE TIME
bt.missing_return_bounds(period_returns, n_held, n_missing)   # does the edge survive if the missing ones lost 30-100%?
```

- The number that matters is `coverage_of_leavers`. No leavers in the list means today's list was used backwards: survivorship bias.
- **No membership list** (just a price file, "today's top 25"): bias is certain, the size is not. First look for the real history (index changes, delisted symbols): it settles the question. Until then the result is **not proven**, whatever these two say:
  - `bt.survivor_placebo(run_fn, prices, n_listed=3000)`: made-up assets with no edge, keeping only the winners. It can fail a backtest, never pass one. `n_listed` is everything that could have made the list, a guess: try several.
  - `bt.winners_removed(run_fn, prices)`: the same strategy without the list's biggest risers. Shows how much hangs on names that may not have been there. A pessimistic bound, not an estimate.
- `versus_holding` and `pnl_from_weights` stop with an error on returns that look like bad data. Look the asset up and repair or drop it; do not reach for `allow_jumps=True` to get past it.
- Flags from `audit_prices` are questions. Rerun with and without the flagged points; if the verdict does not change, one line is enough.
- Data vendors reuse tickers. A series that starts after a gap may be a different company. A failed download is not "no data": never store it as an empty result.
- Revised data (fundamentals, macro) must carry the date it was published, not the period it describes.

## 2. Look-ahead

```python
bt.lookahead_test(signal_fn, data)            # recomputes with the future deleted
bt.delay_curve(weights, returns, periods_per_year=365)
```

`lookahead_test` catches full-sample scaling, centred windows and `bfill`. It says yes or no, not how much: rerun with a causal version (expanding or rolling, with a warm-up) and report both Sharpes. It cannot see look-ahead already baked into the input file. Sharpe that collapses from delay 1 to 2 needs a perfect fill or has a timestamp shifted by one bar.

## 3. Fills and costs

- Returns: `pnl = bt.pnl_from_weights(weights, returns, cost_bps=5, funding=funding)`; `weights.loc[t]` is held over t+1.
- `bt.breakeven_cost_bps(pnl, benchmark=returns.mean(axis=1))` (drop the benchmark for long/short) against real fee + half-spread + slippage. Under twice the real cost is fragile.
- Limit orders: `bt.limit_fill(open_, high, low, limit, side, trade_through=0.0005)`. Touching a price is not a fill. If the bar opens beyond the limit, the fill is at the open.
- When stop and target are both inside one bar, the order is unknown: take the stop, or use finer data.
- Perp funding: check the venue's interval (hourly on some, 8-hourly on others). Getting it wrong is a factor of 8.

## 4. Overfitting

Needs the returns of **every** variant tried, as columns. If only the winner was kept, rebuild the grid or state the count honestly.

```python
# long-only: subtract holding from every column first: trial_returns.sub(returns.mean(axis=1), axis=0)
bt.deflated_sharpe(best, trial_sharpes=trial_returns.mean() / trial_returns.std())   # PER PERIOD, not annualised; above 0.95 wanted
bt.pbo(trial_returns)                                  # 0.5 = choosing on noise, want below 0.1-0.2
bt.reality_check(trial_returns)                        # p for the best, and which variants survive
bt.walk_forward_select(trial_returns, train=365, test=90)
```

For models on overlapping labels: `bt.purged_kfold(label_start, label_end, k=5, embargo=5)`.

## 5. Robustness

```python
bt.shift_placebo(weights, returns)                     # is the TIMING worth anything, or is it just being long?
bt.sensitivity(run_fn, base_params, pct=0.2)           # a real edge degrades slowly
bt.concentration(trade_pnl, events=event_ids)          # result without the best 1, 3, 5; with weights only, use P&L per asset or month
```

Then per year and per regime. Significance of the final series: `quant-stat-tests`.

## Report

First line: believable, not believable, or cannot be told from this data. Then a table: check, result, verdict. Separate the user's rules from choices you made, and do not add rules the user did not ask for. State what was not checked.
