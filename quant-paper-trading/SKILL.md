---
name: quant-paper-trading
description: "Builds and judges live paper-trading tests: a tested Python engine with ledger, latency and queue-aware fills, stale-feed guard, crash-safe storage and replay, plus analysis of feed health, live-versus-backtest, and when a result counts. Use whenever the user wants to paper trade, forward test, build a bot or recorder, check why live differs from the backtest, or decide whether a strategy is ready for real money."
---

# Live paper testing

A paper test answers three questions: does the code do what the backtest did, are the fills real, is the edge still there. Usually only the first two can be answered in weeks. Say this at the start.

## Stages

1. **Record** the raw feed to disk with receive time. Everything later depends on it.
2. **Replay** the strategy on the recording with the same engine.
3. **Paper** live. `reconcile` against replay daily.
4. **Real money** only when the user says so in plain words. This skill has no keys, signing or order sending, and must not gain any.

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

## Build

Copy `scripts/paper_core.py` (standard library only) into the project and start from `assets/example_bot.py`. Read its docstrings for the event format.

```python
from paper_core import Engine, Ledger, SimVenue, Store
en = Engine(strategy, Ledger(10_000, {"BTC": "USDC"}), SimVenue(latency=0.2, maker_bp=1.5, taker_bp=4.5),
            max_age=10, store=Store("paper.db"), needs=["BTC"], max_gross=20_000)
en.run(feed())
```

What it already takes care of, so do not rewrite it:

- fills after latency, behind the displayed queue; orders arriving on a stale quote are rejected; cancels can lose the race
- a silent feed: orders are pulled `max_age` after the last quote, in replay exactly as live
- P&L split into edge, price, fees, funding and currency, recomputed two ways at every event; a mismatch stops the bot
- state, fills and orders saved in one transaction; a restart continues exactly. This works only if the strategy keeps **everything** it remembers in `self.state`
- replay and live run the same code

You still write: the feed adapter with reconnect (send a `tick` event every second or so while it is quiet, so the live process also reacts and saves), funding events at the venue's real interval, USD rates for USDC/USDT, and the strategy.

Latency: measure it first and pass the list of delays, `SimVenue(latency=[0.12, 0.15, 0.9])`; a single average hides the slow moments. State these choices, because they move the result: latency is one way and counts for the order and again for the cancel; requote by cancel-wait-place (one order per side) or replace at once (can fill twice); react to quotes only, or also right after a trade (re-quoting at once after being hit puts you in front of the jump: in one trial it doubled the loss); `max_age` from `feed_health` on the quote times, not from a habit.

Before starting, write down in the project: rules, parameters, start date, how long, what counts as pass and fail. Later changes start a new test.

Hosting: put the database on a persistent disk, cap or rotate the recording, alert on free space. A full disk ends a recording silently.

## "I have a recording. Is it worth going on?"

1. `pa.check_events(events)`: holes, bad quotes, trades larger than displayed size. Take `max_age` from its `quotes[sym]["suggested_max_age"]`. If `feed_type` is "timer", stop: the recorded prices are seconds old, and a replay on them proves nothing.
2. **The market first**: size-weighted `markouts` of all trades (quant-microstructure). Makers negative at every horizon = no quoting rule of this kind will work.
3. **Replay**: `en.closeout()` for the total with inventory closed, `en.ledger.pnl` for the parts, P&L per dollar traded.
4. **Your fills**: `markouts` with `-side`, split by `why`. "quote crossed" means run over by a jump.
5. **Luck**: P&L per block from `en.curve` with `mean_test(blocks, serial=True)` (quant-stat-tests). Blocks much longer than a holding period, 50 or more of them.
6. **Fragile?** Repeat at zero and double latency. If zero latency loses too, speed is not the problem.
7. One session is one market mood, and a rule changed after seeing the recording needs a new recording.

## Every day, in this order

Feed, market, bot, fills. P&L last. `references/daily-report.md` has the metrics.

```python
import os, sys, numpy as np
np.set_printoptions(legacy="1.25")                    # plain numbers when printing results
sys.path.insert(0, os.path.expanduser("~/.claude/skills/quant-paper-trading/scripts"))
import paper_analysis as pa
pa.feed_health(recv, exchange_ts=exch, seq=seq)
pa.reconcile(live_fills, replay_fills)                  # match_rate near 1, or find the bug first
pa.triage(history, today, layer_of)["look_first_at"]    # the first broken layer
```

Different quote currencies: `pa.cross_venue_gap_bp(price_a, price_b, quote_a_usd, quote_b_usd)`. A gap between a USDT and a USDC market is often just USDT/USDC.

After a restart `en.fills` holds only the new fills: use `en.store.fills()` for reports.

## Is it working?

```python
pa.live_vs_backtest(live_returns, backtest_returns)     # worse than bad luck explains?
pa.confidence_sequence(daily_pnl, plan_n=60)["now"]     # may be checked every day
```

Looking at an ordinary t-test daily and stopping when it is significant gives over 30% false alarms. The confidence sequence allows looking. If its interval contains zero, the answer is "not known yet", whatever the P&L curve looks like. How long is needed: `years_needed` in quant-stat-tests.

Paper is optimistic: no own impact, no rejected orders, no outages at the worst moment. Before money, state the expected gap.

## Limits: warn about these

End every answer that gives a result with **Limits**: the one to three rows below that matter most for this data, in plain words, saying which way the result would be wrong. When the data clearly breaks a row, say so before the result, not after it. Leave out rows that do not apply.

| Method | Assumes or ignores | So the result |
|---|---|---|
| Any paper result | your orders do not move the market | too good, more so with size and in thin books |
| `SimVenue` | displayed size is the queue; latency as given, not worse in busy moments; no rejects by rate limit | hidden orders, slow moments and outages are missing: real fills are worse |
| `Engine`, `Store` | the strategy keeps all it remembers in `state` | otherwise a restart changes behaviour unseen |
| `Ledger` | mid is the fair value; your USD rates and funding are right | the edge part is flattered by a stale mid; no margin or liquidation |
| `check_events`, `feed_health` | a look at one recording | a clean feed today says nothing about the next busy hour |
| `cross_venue_gap_bp` | both prices from the same moment | a delay looks like a gap |
| `reconcile` | the same engine on both sides | a match proves the code, not that fills are real |
| `confidence_sequence` | enough observations, stable mean | wide: "not known yet" is the usual answer for weeks |
| `live_vs_backtest` | the backtest itself was right | with few days nearly everything looks consistent |
| `triage` | at least 10 normal past days | slow decay becomes the new normal and is not flagged |
| One test period | one market mood | a quiet month says nothing about a crash |
