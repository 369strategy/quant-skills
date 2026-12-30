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

**Certainty: always ask.** Before any test, range or verdict, ask the user how sure it must be: one level or several (90%, 95%, 99%, any number). Pass their levels on and report each: `~/.claude/skills/quant-review/references/certainty.md`.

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

EVT knows only the regime it was fitted on. Exchange failure, a halted stock or an oracle error is not in the sample: add those as scenarios with quant-scenarios.

## Limits: warn about these

End every answer that gives a result with **Limits**: the one to three rows below that matter most for this data, in plain words, saying which way the result would be wrong. When the data clearly breaks a row, say so before the result, not after it. Leave out rows that do not apply.

| Method | Assumes or ignores | So the result |
|---|---|---|
| `fit_distributions`, `gof_bootstrap` | independent draws, one regime | clustered volatility looks like fat tails; best of the list can still be bad |
| `Mixture`, `fit_mixture` | parts of a chosen shape, random switching | parts may be fat tails and not regimes; tiny parts are unstable |
| `sum_independent` | independence | far too small a tail when things fall together |
| `copula_sample` | one dependence pattern, the same up and down | joint crashes too rare with the Gaussian kind; `df` is a guess |
| `tail_dependence` | few points in the corner | very noisy: give it as a range |
| `threshold_table`, `decluster` | threshold and run length are choices | the answer moves with them: show two |
| `tail_risk` (generalized Pareto) | a stable tail; the future resembles the sample | beyond the data it is extrapolation; often wrong by a factor of two at 99.9% |
| `block_maxima` (GEV) | enough blocks of equal length | wide intervals: 5 years of months are only 60 points |
| `hill` | a power-law tail; depends on `k` | too heavy a tail for thin-tailed data |
| All of them | only risks that are in the data | exchange failure, halts, depegs and oracle errors must be added by hand |
