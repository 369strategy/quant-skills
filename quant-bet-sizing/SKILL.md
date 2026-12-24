---
name: quant-bet-sizing
description: "Position and bet sizing: Kelly criterion and its safer versions (half, uncertain-probability, multi-outcome, portfolio, drawdown-limited), bankroll growth, drawdown distributions and volatility targeting. Use whenever the user asks how much to bet or allocate, about Kelly, stake size, leverage, risk of ruin, expected drawdown, or sizing prediction-market and trading positions."
---

# How much to bet

```python
import os, sys, numpy as np
np.set_printoptions(legacy="1.25")                    # plain numbers when printing results
sys.path.insert(0, os.path.expanduser("~/.claude/skills/quant-bet-sizing/scripts"))
import sizing as sz
```

## Pick

| Situation | Call |
|---|---|
| Contract paying 0 or 1 (Polymarket, Kalshi) | `sz.kelly_binary(p, price, fee)`; add `no_price` (the real NO ask) to consider the other side |
| Your model against a market price, with past forecasts | `sz.stake_against_market(p_model, p_mid, ask, weight, weight_se)` |
| Win a, lose b | `sz.kelly_odds(p, win, loss)` |
| Probability is an estimate (nearly always) | `sz.kelly_uncertain(p, p_se, price)`, after correcting p for bias |
| One event, many outcomes | `sz.kelly_outcomes(probs, prices)` |
| Several bets at once, possibly correlated | `sz.kelly_portfolio(scenarios, max_gross=1.0)` |
| Only a history of returns per unit staked | `sz.kelly_empirical(r, clusters=ids)`: use `cautious` |
| "I never want to be down 30%" | `sz.drawdown_limited(r, max_drawdown=0.3, probability=0.1)` |
| What drawdown should I expect? | `sz.drawdown_distribution(r)`: plan for `p95`, not `realised` |
| Constant risk through time | `sz.vol_target(returns, target_ann=0.2, periods_per_year=365)` |

## Steps

1. **Is there an edge after costs?** Use the price you can really get (the ask) and fees. No proven edge means stake 0, not a small stake. Proven = the interval, counting independent events, excludes zero. This rule comes before every formula below; a positive number from a formula does not override it. Show the "if you are right" size next to it so the user can decide.
2. **Correct the probability first, size second.** With history: `w = market_weight(...)` from quant-forecasting, then `stake_against_market(..., w["weight"], w["se"])`. Without history there is no evidence the model beats the price: say so, and show `sz.shrunk_probability(p_model, p_market, weight)` for a few weights. `kelly_uncertain` handles noise in p, not overconfidence.
3. **Size**, then take the smallest of: the result, liquidity in the book, position cap, and what the drawdown limit allows.
4. **Tell the user the pain**: full Kelly loses 50% of the bankroll at some point with probability about 50%, and 30% with probability about 70%. Half Kelly keeps about 3/4 of the growth for half the swings.

## Why full Kelly is too much

Betting twice Kelly gives zero growth, more than that loses money. Since p is estimated, and picked because it looked good, the true edge is smaller than it seems and "full Kelly" is really over-betting. Quarter to half is normal.

- Bankroll means money you would truly refill from, not the balance on one venue.
- Correlated bets are one bet. Ten markets on one election: `kelly_portfolio` with joint scenarios, or `kelly_outcomes`.
- Losses larger than any in the history are not in `kelly_empirical`. Add a gap or liquidation scenario by hand before levering.

This is arithmetic on the user's inputs, not advice on what to trade.
