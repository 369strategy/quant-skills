---
name: quant-options
description: "Options maths: Black-Scholes prices and Greeks, implied volatility, forwards from put-call parity, SVI smile fitting, arbitrage checks, risk-neutral probabilities and densities, VIX-style volatility, delta-hedging P&L. Use for any option pricing, Greeks, vol surface or gamma question, and for comparing option-implied probabilities with prediction markets or digital and touch bets."
---

# Options

```python
import os, sys, numpy as np
np.set_printoptions(legacy="1.25")                    # plain numbers when printing results
sys.path.insert(0, os.path.expanduser("~/.claude/skills/quant-options/scripts"))
import options as op
```

## From a chain to a usable smile

1. **Quotes**: use bid and ask, drop crossed, stale and one-sided ones. Mid of a 0.05 / 0.60 market is not a price.
2. **Forward first**: `f = op.implied_forward(strikes, calls, puts, T)`. A wrong forward looks like a gap between call and put vols.
3. **Sanity**: `op.check_arbitrage(strikes, call_prices, discount=f["discount"])`. On mids, small violations are noise.
4. **Vols** from out-of-the-money options only: `op.implied_vol(price, S, K, T, r, q, kind)`. NaN means the price is outside its bounds.
5. **Smile**: `sm = op.fit_smile(strikes, vols, F, T)`. Stop if `arb_free` is False.

T is in years of 365 days, to the minute for short expiries. Crypto venues differ in settlement: inverse (coin-settled) options have different deltas from the formulas here.

## Probability of finishing above K

`op.prob_above(sm, K)`, not N(d2) at that strike's vol: with a steep smile the difference is several points. The full curve: `op.density(sm, grid)`.

Against a prediction market, line up first: same expiry time, same price source, finish or **touch** (`touch_probability` in quant-stochastic-models), fees on both sides, and money locked until settlement. The option number is risk-neutral: it includes a risk premium, so a small gap is not an arbitrage.

## Greeks and hedging

`g = op.black_scholes(S, K, T, sigma, r, q, kind)`: vega per 1.00 of vol (divide by 100 per point), theta per year (divide by 365 per day).

Vol trading: `op.delta_hedge(path, K, T, hedge_vol, price_received, cost_bps=2)` over many paths. Rule of thumb for a hedged position: daily P&L is about half gamma times S squared times (realised move squared minus implied variance for the day). Being right on average vol can still lose when the moves come away from the strike.

`op.model_free_vol(strikes, otm_prices, F, T)` is biased down when far strikes are missing; look at `tail_gap`.

## Limits: warn about these

End every answer that uses this skill with **Limits**: the one to three rows below that matter most for this data, in plain words, saying which way the result would be wrong. When the data clearly breaks a row, say so before the result, not after it. Leave out rows that do not apply.

| Method | Assumes or ignores | So the result |
|---|---|---|
| `black_scholes`, `implied_vol` | constant volatility, no jumps, free continuous hedging, European exercise | wrong for American exercise near dividends; one vol cannot fit all strikes |
| Greeks | small moves, vol unchanged | a delta hedge fails in gaps; vol usually moves with the spot |
| `implied_forward` | European options, calls and puts quoted at the same moment | stale quotes shift the forward and every vol |
| `check_arbitrage` | mids can be traded | most "arbitrage" is bad data or inside the spread |
| `fit_smile` (SVI) | smooth curve, one expiry | wings are extrapolated; no check between expiries |
| `prob_above`, `density` | risk-neutral, after a smooth fit | includes a risk premium: overstates crash odds, not a forecast |
| `model_free_vol` | strikes reach far enough | too low when far strikes are missing; includes a premium over later realised vol |
| `delta_hedge` | the path you give, fixed cost | real hedging costs jump exactly when you must trade |
| Coin-settled crypto options | not covered by these formulas | delta and P&L are different: convert first |
