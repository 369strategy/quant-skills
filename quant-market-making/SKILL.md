---
name: quant-market-making
description: "Market-making quotes and optimal execution: Avellaneda-Stoikov, GLFT, fill-intensity fitting, inventory skew, maker edge after fees and adverse selection, Almgren-Chriss, Obizhaeva-Wang, square-root impact and implementation shortfall. Use when designing or tuning a market-making or volume-farming bot, choosing spreads or skew, splitting a large order, or estimating slippage. Also holds the checklist for a new perp DEX."
---

# Market making and execution

```python
import os, sys, numpy as np
np.set_printoptions(legacy="1.25")                    # plain numbers when printing results
sys.path.insert(0, os.path.expanduser("~/.claude/skills/quant-market-making/scripts"))
import mm_exec as mx
```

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

## Before a new venue

Read `references/venue-checklist.md` and fill it in from the venue's docs plus measurements. Venue rules cause more losses than the fee tier. For volume farming also read `references/volume-farming.md`.

## Is there an edge at all?

```python
mx.maker_edge_bp(half_spread_bp=2.0, maker_fee_bp=0.2, adverse_bp=1.5, hedge_cost_bp=3.0, share_hedged=0.1)
```

`adverse_bp` comes from your own fills (`markouts` in quant-microstructure), never from the average market trade. If this is negative, no quoting model rescues it.

## Quotes

1. Fit fills by distance: `f = mx.fit_fill_intensity(distance, exposure, fills)` gives A and k. Count time actually resting at each distance.
2. `mx.glft_quotes(mid, q, sigma, gamma, k=f["k"], A=f["A"], maker_fee=fee, adverse=adverse)` for markets that never close. `mx.avellaneda_stoikov(mid, q, sigma, gamma, k, time_left)` only when there is a real end time.
3. Compare rules with `mx.simulate_quoting(quote_fn, mid, sigma, A, k, T, dt)`. In that world nobody is informed, so it ranks rules and finds sign errors. It does not forecast profit.
4. Real test: quant-paper-trading with latency and queue.

**Units**: sigma in price per square root of the same time unit as A and T; q in lots; k per unit of price. Most broken implementations are unit errors: check that the spread is a sane number of ticks.

What the formulas leave out, and you must add: tick size, queue position, fees, position limits, pulling quotes when the reference feed is stale or jumps.

## Execute a large order

| Situation | Call |
|---|---|
| Rough cost first | `mx.sqrt_impact_bp(order_usd, daily_volume_usd, daily_vol)` |
| Cost against price risk | `mx.almgren_chriss(X, T, N, sigma, eta, gamma, risk_aversion)` |
| Book that refills after each hit | `mx.obizhaeva_wang(X, T, resilience, N=20)` |
| Compare any schedules | `mx.transient_cost(trades, times, resilience, impact)` |
| Judge what happened | `mx.implementation_shortfall(side, decision_mid, fills, qty_wanted, end_mid, fees)` |

Shortfall counts the part that never filled. A passive strategy with beautiful fill prices often loses there.

## Scope

These functions compute numbers. This skill never handles keys, signs or sends orders.

## Limits: warn about these

End every answer that gives a result with **Limits**: the one to three rows below that matter most for this data, in plain words, saying which way the result would be wrong. When the data clearly breaks a row, say so before the result, not after it. Leave out rows that do not apply.

| Method | Assumes or ignores | So the result |
|---|---|---|
| `fit_fill_intensity` | fills fall off exponentially with distance, like a Poisson process | wrong near the touch, where queue position decides |
| `avellaneda_stoikov` (Avellaneda-Stoikov) | Brownian mid, uninformed takers, one asset, a known end time, no tick, queue or fees | spread too narrow when flow is toxic; a small `gamma` lets inventory grow |
| `glft_quotes` | the same, without an end time | the same, and `adverse` as one average misses the bad minutes |
| `simulate_quoting` | the model's own world, nobody informed | profit far too high: use it to compare rules only |
| `maker_edge_bp` | averages of your past fills | a rebate or toxic flow change turns it around |
| `almgren_chriss` (Almgren-Chriss) | linear impact, constant volatility, no signal, schedule fixed at the start | understates small-order and overstates large-order cost; the schedule is easy to read by others |
| `obizhaeva_wang`, `transient_cost` (Obizhaeva-Wang) | the book refills at one constant rate, flat depth | first and last blocks too large for a real thin book |
| `sqrt_impact_bp` | a typical market, `coef` about 1 | order of magnitude: can be off by a factor of two or more in thin coins |
| `implementation_shortfall` | the decision mid was tradable | noisy per order: judge over many orders |
