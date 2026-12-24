---
name: quant-distributions-tails
description: "Distribution fitting and extreme-value analysis: choosing among normal, Student-t, skewed and other families, goodness of fit, mixtures, sums and copulas of distributions, generalized Pareto and GEV tails, VaR and expected shortfall beyond the data, tail dependence. Use for fat tails, crash risk, 99.9% losses, 'what distribution is this', combining risks, or liquidation and gap risk."
---

# Distributions and tails

```python
import os, sys, numpy as np
np.set_printoptions(legacy="1.25")                    # plain numbers when printing results
sys.path.insert(0, os.path.expanduser("~/.claude/skills/quant-distributions-tails/scripts"))
import dists as dt
```

## Fit a distribution

```python
f = dt.fit_distributions(x, gof_reps=200)      # table by AIC, plus a valid goodness-of-fit p for the winner
```

"Best of the list" can still be bad: look at `gof_reps` output and a QQ plot. The ordinary KS p-value after fitting is wrong (far too generous); the bootstrap one here is right. Returns with volatility clustering: fit standardised residuals (return / forecast vol), not raw returns.

## Mix or add?

These get confused constantly:

- **Mixture**: each observation comes from ONE of several regimes. `dt.Mixture([0.9, 0.1], [calm, crash])`, or `dt.fit_mixture(x)` to find them.
- **Sum**: exposures added together. Independent: `dt.sum_independent([a, b], weights=[1, -1])`. Dependent: `dt.copula_sample([a, b], corr, n=100000, df=4)`, then add the columns.

A two-part mixture fitted to returns usually only says "fat tails", not "two regimes". The Gaussian copula has no joint crashes; check with `dt.tail_dependence(x, y)` before using it.

## Tail risk

1. Losses positive. Clustered extremes: `d = dt.decluster(losses, threshold)`, and use `d["peaks"]`.
2. `dt.threshold_table(losses)`: take the largest tail share where the shape has settled.
3. `dt.tail_risk(losses, levels=(0.99, 0.999), tail=0.1)`: read `var_ci`. At 99.9% a factor of two is normal. `beyond_data` marks pure extrapolation.
4. Cross-check: `dt.hill(losses)`, and the worst loss per month: `dt.block_maxima(losses, block=21)`.

Reading the shape: 0 = thin tail; 0.2-0.4 = typical for returns; 0.5 or more = variance may not exist; 1 or more = expected shortfall does not exist.

EVT knows only the regime it was fitted on. Exchange failure, a halted stock or an oracle error is not in the sample: add those as scenarios by hand.
