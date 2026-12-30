---
name: quant-microstructure
description: "Trading costs and latency: spread and slippage by order size from order books, recorders for any exchange, broker or feed, delay to an exchange and what being late costs. Also market microstructure measurement from trades and quotes: spreads, markouts, adverse selection, order-flow imbalance, price impact, lead-lag and price discovery between venues, with the Roll, Kyle, Glosten-Milgrom and Hasbrouck models. Use when analysing order books, tick or trade data, toxic flow, who moves first between exchanges, why fills lose money, or whether a spread covers informed trading."
---

# Market microstructure

```python
import os, sys, numpy as np
np.set_printoptions(legacy="1.25")                    # plain numbers when printing results
sys.path.insert(0, os.path.expanduser("~/.claude/skills/quant-microstructure/scripts"))
import micro as mm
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

Then follow `references/costs-first.md`, `references/latency-first.md` and `~/.claude/skills/quant-review/references/certainty.md`: how to get the data, how to build the recorder, and what to do without an answer. Never assume zero cost or zero delay, and never present a guess as measured.

## Measure spread and slippage

No exchange, broker or feed is built in. Write a connection file for the one the user chose from `assets/source_template.py`, test it, then record at the frequency they asked for (`--every 0` = every change):

```bash
python ~/.claude/skills/quant-microstructure/scripts/check_source.py --source my_source.py --symbol SYMBOL
python ~/.claude/skills/quant-microstructure/scripts/record_book.py --source my_source.py --symbols SYMBOL --every SECONDS --minutes MINUTES --out books.jsonl
```

```python
import trade_costs as tc
books = tc.load_books("books.jsonl", sym="SYMBOL")
q = tc.quotes(books)
tc.spread_stats(q.ts, q.bid, q.ask)                    # median, average, p90, by hour; also for any ts/bid/ask file
tc.slippage_table(books, sizes=[1000, 10000, 50000])   # cost of a market order by size
tc.cost_per_side(books, size=10000, fee_bp=4.5)        # typical, average, bad, and what the recording misses
tc.cost_range(books, size=10000, fee_bp=4.5, conf=[0.90, 0.99])   # how sure is the average, at the levels the user chose
tc.cost_from_fills(price, side, mid, size, fee)        # the user's own fills: the best evidence
```

## Measure latency

```bash
python ~/.claude/skills/quant-microstructure/scripts/measure_latency.py --source my_source.py --symbol SYMBOL --requests 1000 --out latency.json
python ~/.claude/skills/quant-microstructure/scripts/record_quotes.py --source my_source.py --symbol SYMBOL --every 0 --minutes MINUTES --out quotes.csv
```

Run it on the machine that will trade. Then, with `import latency as la`: `la.delay_cost(quote_time, mid, decided, side)` for takers, `la.stale_quote_risk(quote_time, bid, ask)` for makers, `la.delay_budget(cost_table, edge_bp)` for the longest delay the edge survives, `la.order_latency(decided=d, sent=s, filled=f)` for the bot's own log. Details and when it matters: `references/latency-first.md`.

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

End every answer that gives a result with **Limits**: the one to three rows below that matter most for this data, in plain words, saying which way the result would be wrong. When the data clearly breaks a row, say so before the result, not after it. Leave out rows that do not apply.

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
| `record_book.py`: `record`, `record_stream`, `snapshot`, `load_source`, `get_json`, `load_books` | snapshots at the frequency asked for, visible levels only | misses what happens between snapshots and hidden orders; too slow to simulate a market maker |
| `check_source.py`: `check_source` | a few seconds of data | finds swapped sides and wrong time units; a wrong quantity unit only shows when compared with the source's website |
| `cost_range` | hours are like independent draws, the recorded days are like the future | too narrow when a wild week is missing; more snapshots per minute add almost nothing |
| `spread_stats`, `quotes` | the recorded hours are like the hours traded | too low without nights, weekends, news and crashes |
| `book_slippage`, `slippage_table`, `cost_per_side` | the book stands still while you trade; one order at a time | too low for repeated orders, delays and thin books; quotes vanish when everybody sells |
| `cost_from_fills` | the mid at decision time is right; only orders that filled | flatters limit orders: the ones that ran away are missing |
| `measure_latency.py`: `measure`, `ping`, `feed_age`, `summary`, `open_feed`, `WebSocket` | this machine, these minutes, public requests | a real order is slower (checks, queue, matching), and worst in busy markets; feed age is only as good as the clock comparison |
| `record_quotes.py`: `record_quotes` | best prices only, no sizes; holes after a dropped line | feeds that bundle updates hide the fastest moves |
| `delay_cost` | your order does not move the price, quotes keep up with the delay | too low in thin books and with slow quotes; few signals give a wide interval |
| `delay_budget` | straight lines between measured delays, one edge for all trades | a rough limit; the best trades are often the most urgent |
| `stale_quote_risk` | always quoting at the best price, everyone faster hits you | shows the danger, not the realised loss: use `markouts` on real fills |
| `order_latency` | all stages on one clock | mixing the exchange's clock with yours gives nonsense, often negative |
