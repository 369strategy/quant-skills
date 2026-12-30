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

**Certainty: always ask.** Before any test, range or verdict, ask the user how sure it must be: one level or several (90%, 95%, 99%, any number). Pass their levels on and report each: `~/.claude/skills/quant-review/references/certainty.md`.

## Pick

| Situation | Call |
|---|---|
| Contract paying 0 or 1 (prediction markets) | `sz.kelly_binary(p, price, fee)`; add `no_price` (the real NO ask) to consider the other side |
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

**Costs and latency first.** Before calling anything tradable, ask the user which exchange, broker or data feed they use, their fees, median and average spread, order size and latency (where it runs, median and p99 delay). Offer to pull the history, or to build a recorder if there is none, at the frequency they want: `costs-first.md` and `latency-first.md` in `~/.claude/skills/quant-microstructure/references/`.

## Why full Kelly is too much

Betting twice Kelly gives zero growth, more than that loses money. Since p is estimated, and picked because it looked good, the true edge is smaller than it seems and "full Kelly" is really over-betting. Quarter to half is normal.

- Bankroll means money you would truly refill from, not the balance on one venue.
- Correlated bets are one bet. Ten markets on one election: `kelly_portfolio` with joint scenarios, or `kelly_outcomes`.
- Losses larger than any in the history are not in `kelly_empirical`. Before levering, run `liquidation_chance` and `crash_cases` in quant-scenarios.

This is arithmetic on the user's inputs, not advice on what to trade.

## Limits: warn about these

End every answer that gives a result with **Limits**: the one to three rows below that matter most for this data, in plain words, saying which way the result would be wrong. When the data clearly breaks a row, say so before the result, not after it. Leave out rows that do not apply.

| Method | Assumes or ignores | So the result |
|---|---|---|
| `kelly_binary`, `kelly_odds` | the true probability is known | over-bets: the estimate is usually too high because the bet looked good |
| `kelly_uncertain` | the error is random, not a bias | does nothing against overconfidence |
| `shrunk_probability`, `stake_against_market` | the past weight still holds, the price is fresh | too large when the history is short or from another market |
| `kelly_outcomes` | a complete list, probabilities that sum to 1 | over-bets when an outcome is missing |
| `kelly_portfolio` | your scenarios contain the joint crash | over-bets when correlation is taken from calm times |
| `kelly_empirical` | history shows every size of loss | a ceiling: the worst loss is not in the data |
| `drawdown_limited` | independent bets, same distribution | the limit is broken more often than stated when losses come in runs |
| `drawdown_distribution` | the same returns in another order | too mild: a worse market is not in it |
| `vol_target` | recent volatility predicts the next | largest just before a calm market breaks; adds turnover |
| Any Kelly size | money can be split freely, no liquidation, reinvesting | with leverage, margin calls end the game before the formula does |
