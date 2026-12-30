---
name: quant-options
description: "Options: Black-Scholes and American prices, Greeks, implied volatility, smiles and surfaces across expiries, implied probabilities, digital, touch, range and barrier bets, Heston and jump models, coin-settled crypto options, strategy payoffs with breakevens and odds, stress grids, P&L explanation, delta hedging, implied against realised volatility, event moves. Use for any question about calls, puts, spreads, straddles, premium selling, gamma, vol surfaces, or comparing options with prediction markets."
---

# Options

```python
import os, sys, numpy as np
np.set_printoptions(legacy="1.25")                    # plain numbers when printing results
sys.path.insert(0, os.path.expanduser("~/.claude/skills/quant-options/scripts"))
import options as op, option_models as om, option_book as ob
```

T is in years of 365 days, to the minute for short expiries. Vols are annual (0.6 = 60%).

## Ask first

Before testing, judging, sizing or recording anything that trades, ask the user in ONE message, with the question tool if there is one (in rounds if it limits the number). Skip what this conversation or the project already answers, and repeat those values back. Offer options and say what each means, but the user decides: never pick an exchange, a recording frequency or a certainty for them. Ask as well for any rule of the strategy that is not defined in numbers ("thin", "a few seconds").

1. **Source**: which exchange, broker or data feed?
2. **Fees**: maker and taker, which tier? Market or limit orders?
3. **Spread**: median and average, for these assets at the hours traded?
4. **Order size** in dollars?
5. **Latency**: where will it run (this computer, a server, which region), and what are the median and p99 delay from decision to order at the source?
6. **Data**: may I pull the price, spread and slippage history that source offers? If it has none: do you want a recorder, for that source or another one you name? May I test the delay from the machine that will trade?
7. **Recording**, only when one is wanted: how often (every change, every second, every minute, any number) and for how long?
8. **Certainty**: how sure must the result be, one level or several (90%, 95%, 99%, any number)? Ask this every time, also when everything else is known.

Then follow `~/.claude/skills/quant-microstructure/references/costs-first.md`, `~/.claude/skills/quant-microstructure/references/latency-first.md` and `~/.claude/skills/quant-review/references/certainty.md`: how to get the data, how to build the recorder, and what to do without an answer. Never assume zero cost or zero delay, and never present a guess as measured.

## Which tool

| Question | Call |
|---|---|
| Price and Greeks, European | `op.black_scholes(S, K, T, sigma, r, q, kind)` |
| US stock or ETF option, dividends | `om.american(S, K, T, sigma, r, q, kind, dividends=[(0.12, 0.85)])`, `om.american_implied_vol(price, S, K, T, r, q, kind)` |
| Premium paid in the coin | `op.coin_settled(F, K, T, sigma, kind)` |
| Pays if it FINISHES beyond K | with a smile `op.prob_above(sm, K)`, without `om.digital(S, K, T, sigma)` |
| Pays if it TOUCHES a level | `om.touch(S, H, T, sigma, pay_at="hit")`; checked now and then: `monitor_dt=` |
| Pays if it STAYS in a range | `om.stay_inside(S, low, high, T, sigma)` |
| Knock-in, knock-out | `om.barrier(S, K, H, T, sigma, kind=kind, knock="out")` |
| Any other path-dependent payoff | `om.monte_carlo(payoff, S, T, sigma, steps)` |
| Is this spread, condor, straddle worth it? | `ob.strategy(legs, S, sigma=my_forecast)` |
| What if price and vol both move? | `ob.scenarios(legs, S, days=5)`, `ob.book_greeks(legs, S)` |
| Why did I make or lose money? | `ob.explain_pnl(leg, S0, S1, vol0, vol1, days)` |
| Is implied vol too expensive? | `ob.vol_premium(implied, returns, horizon, 365)`, `ob.vol_cone(returns, 365)` |
| Move priced in for earnings or news | `op.event_move(T, vol, base_vol)`, `op.forward_vol(T1, vol1, T2, vol2)` |
| Jumps or random volatility | `om.calibrate_model(strikes, expiries, vols, S, "heston")`, then `om.model_price(S, K, T, params)` |

## From a chain to a usable smile

1. **Quotes**: use bid and ask, drop crossed, stale and one-sided ones. Mid of a 0.05 / 0.60 market is not a price.
2. **Forward first**: `f = op.implied_forward(strikes, calls, puts, T)`. A wrong forward looks like a gap between call and put vols.
3. **Sanity**: `op.check_arbitrage(strikes, call_prices, discount=f["discount"])`. On mids, small violations are noise.
4. **Vols** from out-of-the-money options only: `op.implied_vol(price, S, K, T, r, q, kind)`. NaN means the price is outside its bounds.
5. **Smile**: `sm = op.fit_smile(strikes, vols, F, T)`. Stop if `arb_free` is False.

Several expiries: `op.calendar_check([sm1, sm2])`, then `op.smile_at([sm1, sm2], T)` for a date in between. American quotes: get vols with `om.american_implied_vol`, because put-call parity does not hold exactly.

## Probability of finishing above K

`op.prob_above(sm, K)`, not N(d2) at that strike's vol: with a steep smile the difference is several points. The full curve: `op.density(sm, grid)`.

Against a prediction market, line up first: same expiry time, same price source, finish or **touch** (`om.touch`), fees on both sides, and money locked until settlement. The option number is risk-neutral: it includes a risk premium, so a small gap is not an arbitrage.

## Judge a trade

A leg is a dict; qty minus = sold, contract size included:

```python
legs = [dict(kind="put", qty=-1, K=90, T=30/365, price=2.1, vol=0.62),
        dict(kind="put", qty=1, K=80, T=30/365, price=0.8, vol=0.70)]
ob.strategy(legs, S=100, sigma=0.55, fees=0.05)       # breakevens, worst case, odds, expected P&L
ob.scenarios(legs, S=100, days=5)                      # rows: price jump, columns: vol change
```

1. **Prices you can get**: buy at the ask, sell at the bid. At mids nearly every spread looks good.
2. **`sigma` is your own forecast**, not the implied vol. With the implied vol the expected P&L is about minus the costs, by construction. Get the forecast from `garch` or `ewma_vol` in quant-timeseries-pairs and run it 10 points higher and lower: if the sign flips, the trade is a bet on that forecast, so say so.
3. **A high chance of profit is not an edge.** Selling far strikes wins 90% of the time at a fair price. Judge `expected_pnl` against `max_loss`.
4. **Unlimited or huge `max_loss`**: show the crash row of `scenarios` with vol up, before the odds.
5. **Size** from the worst case with quant-bet-sizing, never from the margin asked.

What each common structure bets on, and how it dies: `references/structures.md`.

## Is selling volatility paid?

`ob.vol_premium` compares implied with the vol that followed, on periods that do not overlap. Give an implied vol whose maturity equals `horizon`. Read `worst` first: many small gains and one crash is the normal shape, and a sample without a crash proves nothing. `ob.vol_cone` says if today's implied is high for that length. For a tradable test use real option bids with `op.delta_hedge` or full cash settlement, then quant-backtest-validation.

An option backtest is worthless when option prices were made up from a constant vol, quotes are end-of-day mids, strikes are picked using the later price, or expired and illiquid contracts are missing. Check these first.

## Greeks and hedging

`g = op.black_scholes(S, K, T, sigma, r, q, kind)`: vega per 1.00 of vol (divide by 100 per point), theta per year (divide by 365 per day).

With a skew, `op.smile_delta(sm, K, kind)` lets the smile travel with the price; compare it with `rule="sticky_strike"`. The gap is the uncertainty of your hedge.

Vol trading: `op.delta_hedge(path, K, T, hedge_vol, price_received, cost_bps=2)` over many paths. Rule of thumb for a hedged position: daily P&L is about half gamma times S squared times (realised move squared minus implied variance for the day). Being right on average vol can still lose when the moves come away from the strike.

`op.model_free_vol(strikes, otm_prices, F, T)` is biased down when far strikes are missing; look at `tail_gap`.

## Jump and random-vol models

Use them to interpolate between quotes, to price odd payoffs consistently, or to ask "what if it gaps". Not to find mispricing: a gap between model and quote is usually the model. Accept a fit only if `rmse_vol` is within half the bid-ask in vol and `at_bounds` is empty. `heston` for longer expiries and smooth skews, `merton` for expiries of days and event risk, `bates` for both with 15+ quotes.

## Limits: warn about these

End every answer that gives a result with **Limits**: the one to three rows below that matter most for this data, in plain words, saying which way the result would be wrong. When the data clearly breaks a row, say so before the result, not after it. Leave out rows that do not apply.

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
| `american`, `american_implied_vol` | known dividends, one constant vol | early exercise misjudged when dividends or borrow cost change; hard-to-borrow stocks need a higher `q` |
| `coin_settled` | S is the forward of that expiry | wrong with the spot when the basis is large; losses in the coin grow as the coin falls |
| `digital` | flat vol unless `dvol_dK` is given | several points off with a steep smile; cannot be hedged near K at expiry |
| `touch`, `stay_inside`, `barrier` | one constant vol, no jumps, continuous watching unless `monitor_dt` | wrong by several points with a smile; gaps jump over the barrier; what counts as a touch is in the venue's rules |
| `monte_carlo` | Black-Scholes world | `se` is only the simulation error, not the model error; barriers on a grid are missed |
| `model_price`, `calibrate_model` (Heston, Merton, Bates) | constant parameters | they change at every refit; far strikes are extrapolated; Heston alone is too flat for expiries of days |
| `calendar_check`, `smile_at`, `forward_vol` | clean quotes, variance spread evenly between expiries | wrong around scheduled events; most violations are stale quotes |
| `event_move` | ordinary days keep `base_vol` | a small error in `base_vol` changes the move a lot; includes a premium, so usually above the average real move |
| `smile_delta` | the smile moves by a fixed rule | real markets switch between the rules |
| `strategy` | held to expiry, lognormal prices with YOUR vol, prices really available | odds too good: crashes are rarer in the formula than in life; early assignment and margin calls are ignored |
| `scenarios`, `book_greeks` | every strike and expiry gets the same vol change | short expiries move more in a panic: true loss is larger for short-dated sellers |
| `explain_pnl` | small move, one step | unexplained is large after jumps and close to expiry |
| `vol_premium` | the sample contains the crash; implied has the same maturity | too rosy after calm years; with fat tails p is too small: ask for 0.01 |
| `vol_cone` | overlapping windows of one history | extremes rest on a few periods; "high" can go higher |
