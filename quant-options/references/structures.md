# Common structures

What it bets on compared with what the market already prices, and how it loses. Always confirm with `strategy` and `scenarios` on real bids and asks.

| Structure | Legs | Earns when | Dies when |
|---|---|---|---|
| Long call / put | buy one | a move larger and sooner than priced | nothing happens; vol falls after news even if the direction was right |
| Covered call | own it, sell a call | flat to slightly up | a fall (nearly the full loss stays), or a rally you no longer own |
| Cash-secured put | sell a put | flat or up; the same payoff as a covered call at that strike | a crash |
| Protective put | own it, buy a put | a crash | a slow year: the cost adds up |
| Collar | own it, buy a put, sell a call | you want to hold through a risk | a rally above the call |
| Vertical spread | buy and sell, same expiry | direction, with a limited loss | the move is late, or stops between the strikes |
| Straddle / strangle, long | buy call and put | moves larger than implied vol | calm, or an event smaller than priced |
| Straddle / strangle, short | sell both | moves smaller than implied vol | one gap: the loss has no limit upward |
| Iron condor / butterfly | short strangle or straddle plus wings | calm, limited loss | a trend; four legs of bid-ask often cost more than the edge |
| Calendar | sell near, buy far | near-term calm, far vol holds | a big move either way, or far vol falls. Use `scenarios`, not `strategy` |
| Ratio spread | buy one, sell two further out | a move that stops at the short strike | a move that does not stop: naked beyond it |
| Risk reversal | sell put, buy call (or reverse) | direction, and skew returning to normal | a crash with vol rising, both against you |
| Delta-hedged long / short | option plus hedge | realised against implied vol | long: calm. Short: gaps between hedges |

## Checks that catch most mistakes

- **Expiry and settlement**: cash or delivery, average or last price, time of day, coin or dollar. Two contracts with the same date can settle hours apart.
- **Early assignment**: short American calls just before a dividend, short puts deep in the money. `om.american` shows `exercise_now`.
- **Pin risk**: near a short strike at expiry you do not know your position until later.
- **Costs**: count every leg at bid or ask, plus fees that are often a share of the premium.
- **Same bet twice**: several short puts on assets that fall together are one position. Use `scenarios` on the whole book.
- **Event inside the expiry**: compare `event_move` with past moves on such events, before calling an option dear or cheap.
