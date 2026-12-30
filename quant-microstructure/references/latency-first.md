# Latency first

A fast edge is gone when you arrive late, and a slow maker is the one who gets picked off. Ask, measure, then turn the milliseconds into basis points.

## Does it matter here?

| Strategy | What to do |
|---|---|
| Quoting, arbitrage, lead-lag, news, liquidations, anything held under about 10 minutes | measure it before any verdict |
| Held for minutes to hours | get the answer, run `delay_cost` once, one line in the report |
| Daily or slower | one line: a second does not matter. What does: can the order really go out at the price the backtest uses (the close)? `delay_curve` in quant-backtest-validation |

Still ask in the slow cases, as part of the same message as the costs, but do not measure for the sake of it.

## What to ask

1. Which exchange, broker or data feed?
2. Where will the bot run: this computer, a server, which provider and region?
3. Median and p99 delay from signal to the exchange's confirmation, if known? Is there a log with times?
4. REST or websocket orders? Is the connection kept open?
5. May I test the delay from that machine (a few minutes, public data, no key, no orders)?

## Where the numbers come from, best first

1. **The bot's own log**, with the time of each stage: `order_latency`. The only source that includes the exchange's processing and queue. Ask for an export; never ask for or read a key, never place a test order yourself.
2. **`measure_latency.py` on the machine that will trade**, for the source the user named. Request time, new-connection time, age of the live feed, gaps.
3. **The same script on another machine**: only shows the difference between places. Say so.
4. **What the source publishes**: server region, speed bumps, order limits, status page. Check the current documentation. Nobody publishes the user's own delay.

Nothing is built in: fill the parts `PING`, `server_time`, `feed` and `quote` of `assets/source_template.py` from the source's documentation, then `check_source.py`, then:

```bash
python ~/.claude/skills/quant-microstructure/scripts/measure_latency.py --source my_source.py --symbol SYMBOL --requests 1000 --feed-seconds 120 --out latency.json
python ~/.claude/skills/quant-microstructure/scripts/record_quotes.py --source my_source.py --symbol SYMBOL --every 0 --minutes MINUTES --out quotes.csv
```

- For the cost of delay the quotes must change faster than the delay itself, so only every change (`--every 0`) can show it; slower recordings make a delay look free. Say that when asking, and let the user choose.
- Some sources give a clock in whole seconds or a late one. Then pass `--clock other_source.py` with a precise clock.
- Repeat at the hours traded and in a busy market: delays grow when it matters most. Plan with p99, not the median.
- The feed age needs both clocks. The script measures the difference, right to about half a request time. It reports a clock that is wrong: tell the user, but do not change system settings unasked.
- Do not measure while other heavy programs run on that machine, unless they also run in production.
- A long recording needs a yes: say where the file goes, how long it runs and that the computer must stay on.

## From milliseconds to money

```python
import pandas as pd, latency as la
q = pd.read_csv("quotes.csv")
c = la.delay_cost(q.ts, (q.bid + q.ask) / 2, decided, side, delays=(0.1, 0.3, 1), conf=0.95)   # taker: price lost per order
la.delay_budget(c, edge_bp=2.0)                                  # longest delay the edge survives
la.stale_quote_risk(q.ts, q.bid, q.ask, delays=(0.1, 0.3, 1))    # maker: how often the price jumps past the quote
la.order_latency(decided=d, sent=s, acknowledged=a, filled=f)    # the bot's log, per step
```

- **Total delay = age of the data + thinking + sending + exchange.** A signal computed on quotes stamped with arrival time already contains the first part; with exchange time stamps add it.
- One way is about half a request, plus the exchange's processing. If only the request time is known, using all of it is the cautious choice.
- Cost per order = fee + slippage + `cost_bp` at that delay. Do not count it twice: `cost_from_fills` against the mid at decision time already contains it.
- `cost_bp` around zero means the signal is not urgent, a good result. Clearly below zero: the price comes back, so waiting helps; check for a clock error before believing it.
- Lead-lag: if the leader is ahead by less than your total delay, it cannot be traded by you.
- Paper bot: `SimVenue(latency=[0.12, 0.15, 0.9])` with the measured delays, not one friendly number. Repeat at double.

## No answer, or no permission

Go on, but do not hide it: show the result at three delays labelled ASSUMED (for a home connection 0.1, 0.3 and 1 s), say at which delay the edge is gone, and for fast strategies the verdict stays "not cleared: latency unknown".

## In the report

One line: median and p99, which machine, which hours, measured or assumed, and what that delay costs in bp.
