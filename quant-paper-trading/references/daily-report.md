# Daily report

Read top to bottom and stop at the first broken layer. By the time P&L looks bad, the cause sits further up.

## 1. Feed: can today's data be trusted?

Messages per second; gap median, p99, max; latency median, p99, worst per minute; sequence gaps; reconnects; share of time stale. All from `feed_health`, per feed, including the reference venue. If broken: mark the period, exclude it from every number below, fix the feed.

## 2. Market: was today worth trading?

Spread median and p90; depth at the levels you use; volume; volatility; realised spread of ALL trades (`markouts`); does the reference still lead, by how much (`lead_lag`); funding and USDC/USDT. If this changed and nothing else did, the bot is fine and the market is not.

## 3. Bot: did it do what it should?

Orders, cancels and modifies per hour **by reason** (price moved, inventory, stale, risk); share of API quota used; time at best price, distance from best against competitors; signals without an order, orders without a fill; rejects by reason; restarts; `reconcile` match rate against replay. Log the reason with every action from day one, it cannot be recovered later.

## 4. Fills: only now, the result

Number of fills and of independent events; spread captured; markout at 1, 5, 15, 60 s; P&L by part: edge, price, fees, funding, currency; busts or reversed trades; inventory, worst drawdown. Then `confidence_sequence` over days.

Reading the parts:

| Pattern | Meaning |
|---|---|
| edge > 0, price very negative | adverse selection: price drifts away after the fill |
| edge < 0 as a maker | run over: price jumped through the quote. The ledger marks these fills at the NEW mid, while `markouts` measures from the mid before, so its effective spread stays positive |
| edge > 0, markout fine, total < 0 | fees or hedging |
| nearly all from price | a directional bet, not market making |
| P&L in few fills | luck or an error in the data: open those fills |
| currency part large | unhedged USDC/USDT |

## Template

```
Day N of M. Verdict so far: working / broken / not known yet
First thing to look at: <layer> (or: nothing unusual)
Feed    ...
Market  ...
Bot     ...
Fills   ...  net $x = edge a + price b + fees c + funding d + currency e
Mean per day x, always-valid 95% interval [l, h]
Changed since yesterday: ...
```

`triage(history, today, layer_of)` finds the first unusual layer from at least 10 past days.
