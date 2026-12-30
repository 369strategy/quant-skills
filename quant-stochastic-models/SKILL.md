---
name: quant-stochastic-models
description: "Stochastic processes for trading: Brownian motion, GBM and jumps, Ornstein-Uhlenbeck, Poisson, Hawkes and other point processes, Markov chains, barrier and first-hit probabilities, leveraged-ETF decay, stochastic calculus and control (HJB, dynamic programming). Use when simulating price paths, computing the chance of touching a level or hitting target before stop, modelling arrivals or regimes, or deriving an optimal policy."
---

# Stochastic models

```python
import os, sys, numpy as np
np.set_printoptions(legacy="1.25")                    # plain numbers when printing results
sys.path.insert(0, os.path.expanduser("~/.claude/skills/quant-stochastic-models/scripts"))
import stoch as sm
```

For Ito's lemma, drift correction, Girsanov and HJB with worked trading examples, read `references/stochastic-calculus.md`.

**Certainty: always ask.** Before any test, range or verdict, ask the user how sure it must be: one level or several (90%, 95%, 99%, any number). Pass their levels on and report each: `~/.claude/skills/quant-review/references/certainty.md`.

## Pick by question

| Question | Call |
|---|---|
| Simulate prices | `sm.simulate_gbm(s0, mu, sigma, T, steps, paths)`; add `jump_rate, jump_mean, jump_sd` |
| Will it TOUCH a level before T? | `sm.touch_probability(s, barrier, sigma, T)`; checked only sometimes: `monitor_dt=` |
| Target or stop first? | `sm.exit_probabilities(take_profit, stop_loss, mu, sigma)` |
| Did it touch between two samples? | `sm.bridge_touch_probability(x0, x1, barrier, sigma, dt)` |
| Mean-reverting spread | `sm.fit_ou(x, dt)`, `sm.simulate_ou(x0, kappa, theta, sigma, T, steps, paths)` |
| Best entry for that spread after cost | `sm.ou_bands(kappa, sigma, cost)` |
| 2x / 3x product against the underlying | `sm.leveraged_return(3, underlying_return, realised_variance)` |
| Event rate, are two rates different | `sm.poisson_rate(n, exposure)`, `sm.compare_rates(n1, t1, n2, t2)` |
| Do events trigger events? | `sm.dispersion(counts)`, then `sm.fit_hawkes(times)` |
| Regime transitions, expected time to a state | `sm.markov_chain(states)`, `sm.hitting(P, targets)` |
| Best action in each state | `sm.solve_mdp(P, R, discount)` |

## Things people get wrong

- **Touching is not finishing.** For a level away from spot, the chance of touching is about twice the chance of ending beyond it.
- **A 90% win rate can be arithmetic.** With no drift, P(target first) = stop / (stop + target) for any market. Compare a win rate with that number before calling it skill.
- **Drift cannot be learned from finer data.** Its error is sigma / sqrt(years). One year at 60% vol: a standard error of 60 percentage points. Volatility can.
- **The median path is below the mean** by sigma squared / 2. It is why leverage decays.
- **Hawkes needs the daily rhythm removed.** Busy and quiet hours alone fake a branching ratio near 1: pass `baseline_bins=24` for a day of data. Check `gof_p`.
- **OU speed is overestimated** in short samples. Get its interval from `half_life` in quant-timeseries-pairs, then try `ou_bands` with both ends.
- **GBM has thin tails.** For risk use quant-distributions-tails.

## Control problems

Write down state, action, reward and transition, put costs and risk penalties into the reward, discretise, and use `solve_mdp`. Then check that the policy hardly changes on a grid twice as fine. Closed forms exist for quoting and execution (quant-market-making) and betting (quant-bet-sizing); use those first.

## Limits: warn about these

End every answer that gives a result with **Limits**: the one to three rows below that matter most for this data, in plain words, saying which way the result would be wrong. When the data clearly breaks a row, say so before the result, not after it. Leave out rows that do not apply.

| Method | Assumes or ignores | So the result |
|---|---|---|
| `simulate_gbm`, `fit_gbm` (Brownian motion) | constant volatility, no jumps unless added, independent steps | too few extreme days; the drift estimate is mostly noise |
| `simulate_ou`, `fit_ou` | constant mean and pull, normal shocks | reversion looks too quick; no room for a permanent break |
| `ou_bands` | the fitted OU is true, cost constant | profit too high; never run without a stop for a broken spread |
| `touch_probability`, `bridge_touch_probability`, `exit_probabilities` | constant volatility, no gaps | in jumpy markets too low for far levels and somewhat too high for near ones (1-2 daily moves away); too low for all if volatility rises; a stop can fill far beyond its level |
| `leveraged_return` | continuous rebalancing, no fees or financing | real products lag it, most of all on gap days |
| `poisson_rate`, `compare_rates` | independent events, constant rate | intervals too narrow: trades and liquidations cluster |
| `dispersion` | equal bins; one bin length | daily rhythm alone gives a value above 1 |
| `simulate_hawkes`, `fit_hawkes` | one event type, exponential fading, no inhibition | busy hours or a common cause look like self-excitation; buys triggering sells is not modelled |
| `markov_chain`, `hitting` | only the current state matters, constant transition odds | wrong when time spent in a state matters; rare transitions are guesses |
| `solve_mdp` (stochastic control) | your states, rewards and odds are right | optimal for the model, and it exploits every error in it: test the policy on real data |
| Ito, Girsanov, HJB (stochastic calculus) | continuous paths and trading, no costs | a guide to intuition; hedges and formulas fail across jumps |
