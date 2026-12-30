# New venue checklist (perp DEX or CEX)

Fill in every row before quoting. "Measured" means tested on the venue with recorded data, because docs are often out of date. An empty row is a risk: write "unknown".

## Matching and maker protection

- [ ] Matching: off-chain, on-chain, or hybrid? Can an off-chain match later fail to settle (trade bust)?
- [ ] Price-time or pro-rata? Pro-rata rewards size, price-time rewards speed.
- [ ] Do cancels go before takers inside a block or batch?
- [ ] Taker speed bump: how long, and are any takers exempt?
- [ ] Cancel-on-disconnect: does it exist, and after how many seconds?
- [ ] Self-trade prevention: which side is cancelled?

## Orders

- [ ] Post-only: rejected or re-priced when it would cross?
- [ ] Reduce-only that can rest passively?
- [ ] Batch place / cancel / modify: maximum size, and is it all-or-nothing?
- [ ] Dead man's switch: shortest timer, limit on uses per day?
- [ ] Does modify keep queue position: never, on size decrease only, always?
- [ ] Tick and lot size against the usual spread. Spread pinned at one tick = a queue game, not a pricing game.

## Quota

- [ ] Actions per minute, or tied to traded volume?
- [ ] Does a batch count as one or as each order inside? Do cancels count?
- [ ] What happens at the limit: slowed, rejected, banned? Can you still cancel?
- [ ] Your need: quotes x sides x markets x updates per minute. Fits within half the quota?

## Fees and programs

- [ ] Maker, taker, tier rules, builder or referral fees, gas, withdrawal cost.
- [ ] Maker program: uptime, maximum spread, minimum size. These force quoting when flow is most toxic: subtract that cost from the rebate.
- [ ] Points or rewards: valued at zero in the base case.

## Price, funding, settlement

- [ ] Oracle: sources, update interval, cap on deviation, behaviour outside market hours for stocks and commodities.
- [ ] Mark price formula: can a thin book move it and trigger liquidations?
- [ ] Funding: interval (hourly or 8-hourly), formula, cap, exact timestamp.
- [ ] Quote and collateral currency: USDC, USDT, USD. Who bears a depeg?
- [ ] Liquidation, insurance fund, auto-deleveraging: a hedged leg can be closed for you.

## Data and location

- [ ] Real update rate of book, best bid/offer, trades. Measured median and p99 gap.
- [ ] Sequence numbers? Snapshot after reconnect?
- [ ] Server region, your round trip median and p99 (`measure_latency.py` in quant-microstructure, on the machine that will trade).
- [ ] Is the reference venue ahead, and by how long? (`lead_lag` in quant-microstructure.) If your round trip is longer than the lead, your quotes are the ones picked off.

## The market itself

- [ ] Real volume, or farmed? Trade sizes, round numbers, both sides at one timestamp.
- [ ] Number of competing makers at the top, their size and reaction time.
- [ ] Markout of all trades at 1, 5, 15, 60 s. Negative for makers at every horizon = do not start.

## Result

One line: go, go small to measure, or no. With the two rows that decide it.
