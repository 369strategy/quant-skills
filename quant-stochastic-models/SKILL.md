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
