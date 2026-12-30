# Volume farming checks

The goal is volume at the lowest net cost, so the measure is **cost per million traded**, not P&L. The points below come from a practitioner's notes. They are claims to test on your venue, not facts.

| Claim | Test |
|---|---|
| USDT-USDC-USD moves matter | Record both rates against USD. Split each gap with `cross_venue_gap_bp` (quant-paper-trading). Report currency P&L on its own line (`Ledger` does). |
| Volume is limited because nobody takes the other side | Fill rate by distance and hour: `fit_fill_intensity`. Taker volume per minute at your price is the ceiling; more quotes do not raise it. |
| Funding is the best factor | Funding earned per day against cost of holding: basis risk, two sets of fees, margin on both legs. Test on history with actual settled rates, not predicted ones. |
| Trading outside the leading exchange differs from trading on it | Run `lead_lag` and `price_discovery` (quant-microstructure). Outside, you mostly react to the leader; the key number is lead time against your latency. |
| Statistical strategies are worse than fast pricing, but easy to start | Compare on the same capital: cost per million, volume per dollar of margin, worst day, and the volume at which each stops scaling. |

## Accounting

net cost per $1M = (fees - rebates + adverse selection + hedge cost - funding earned + currency loss) / volume in millions

- Reward value is a separate line, with a zero, low and expected case. Tokens are paid later, at a price nobody knows, by rules that can change.
- Report the break-even reward per $1M. That single number decides whether to go on.
- Trading against yourself, or with accounts working together, to create volume is wash trading: forbidden by venues, illegal in many places. Do not build it.
