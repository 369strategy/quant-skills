---
name: quant-microstructure
description: "Market microstructure measurement from trades and quotes: spreads, markouts, adverse selection, order-flow imbalance, price impact, lead-lag and price discovery between venues, with the Roll, Kyle, Glosten-Milgrom and Hasbrouck models. Use when analysing order books, tick or trade data, toxic flow, who moves first between exchanges, why fills lose money, or whether a spread covers informed trading."
---

# Market microstructure

```python
import os, sys, numpy as np
np.set_printoptions(legacy="1.25")                    # plain numbers when printing results
sys.path.insert(0, os.path.expanduser("~/.claude/skills/quant-microstructure/scripts"))
import micro as mm
```

## Before any number

- **Clock**: order events by local receive time. Exchange timestamps from two venues are two clocks.
- **Freshness**: measure how often each feed really updates. Some public order-book channels push every 10+ seconds while best-bid/offer updates in milliseconds. A maker simulation on a stale book invents profits.
- **Join**: `mm.asof(quote_time, mid, trade_time, strict=True, max_age=5)`. `strict` matters: a quote with the trade's own timestamp may already contain its effect.
- **Mid, not last trade**: trade prices bounce between bid and ask and look mean-reverting.

## Questions and tools

| Question | Call |
|---|---|
| Do makers earn here? Is flow toxic? | `mm.markouts(trade_time, trade_price, side, quote_time, mid, size, horizons=(1, 5, 15, 60))` |
| Who moves first, A or B? | `mm.lead_lag(time_a, price_a, time_b, price_b, lags)` |
| Where is the price set? | `mm.price_discovery(price_1, price_2)` |
| How far does flow push the price? | `mm.kyle_lambda(price_change, signed_volume)`, lasting part: `mm.hasbrouck_impact(returns, signed_flow)` |
| Does the book predict the next move? | `mm.order_flow_imbalance(bid, bid_size, ask, ask_size)` |
| Spread when only trades exist | `mm.roll_spread(prices)` |
| Aggressor side missing | `mm.classify_trades(price, mid_before)` |

Reading markouts: `effective_bp` is what the maker collected, `impact_bp` what the price then took back, `realised_bp` what is left before fees. Realised below zero after 5-15 seconds means toxic flow. If `stale_mid` is 1, the quotes are too slow for the trades and the numbers are not usable: record the best bid/offer channel. Raising `max_age` only hides it.

Always pass `size`: informed trades are the large ones, and equal weighting can turn a loss into a "makers earn here".

`side` is the aggressor's. For your own bot run it on **your fills**, where a maker fill has the opposite sign: `mm.markouts(fill_time, fill_price, -my_side, quote_time, mid, fill_size)`. They are worse than the market's average, because you are filled more when you are wrong.

## The models, and what each is good for

- **Roll**: spread from bounce alone. NaN is common and means trending flow, not a zero spread.
- **Kyle** `mm.kyle_equilibrium(sigma_v, sigma_u)`: impact rises with information and falls with noise volume. Why thin markets move more per dollar.
- **Glosten-Milgrom** `mm.glosten_milgrom(p_high, v_high, v_low, informed)`: a spread exists even with zero fees, because a buy is news. Good for prediction markets and event contracts.
- **Survival check** `mm.max_informed_share(half_spread, jump)`: with a 2 bp half-spread and 10 bp jumps, more than 20% informed takers and you lose.

Quoting and execution: quant-market-making. Arrival clustering (Hawkes): quant-stochastic-models.

## Limits: warn about these

End every answer that uses this skill with **Limits**: the one to three rows below that matter most for this data, in plain words, saying which way the result would be wrong. When the data clearly breaks a row, say so before the result, not after it. Leave out rows that do not apply.

| Method | Assumes or ignores | So the result |
|---|---|---|
| `asof`, `markouts` | quotes fresh and on the same clock as trades | a stale mid turns losses into fake spread income |
| `markouts` of the market | the average maker | your own fills are worse: you are behind in the queue |
| `classify_trades` | a correct mid before the trade | 15-25% wrong sides, more in fast markets |
| `roll_spread` (Roll) | independent buys and sells, constant spread, no information | too small when orders come in runs; NaN is not zero |
| `kyle_equilibrium` (Kyle) | one insider, normal values, one auction | explains direction, not a number to trade on |
| `kyle_lambda` | linear impact, flow causes price | too high when both react to news; not valid for large orders (impact is concave) |
| `glosten_milgrom` (Glosten-Milgrom) | two outcomes, one-unit trades, competing makers without inventory cost | spread too small for a real maker; the informed share cannot be observed |
| `max_informed_share` | one jump size, all informed trades right | a rough survival line, not a forecast |
| `order_flow_imbalance` | the best level tells the story | explains the same moment well, the next one poorly; hidden and spoofed size mislead |
| `lead_lag` | comparable clocks | your own network delay looks like a lead; a lead under your latency cannot be traded |
| `price_discovery` (Hasbrouck share) | same asset, synchronous prices | wide bounds with slow sampling; the busier feed looks like the leader |
| `hasbrouck_impact` | linear, stable; price does not move flow within a step | too strong with coarse bars |
