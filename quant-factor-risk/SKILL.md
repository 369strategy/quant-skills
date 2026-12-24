---
name: quant-factor-risk
description: "Factor analysis and portfolio risk: signal ranking tests (IC, quantiles, Fama-MacBeth), alpha and beta, Barra/Axioma-style factor models, risk attribution, covariance shrinkage, beta-neutral and risk-parity books, VaR and expected shortfall. Use when testing a cross-sectional signal, building or weighting a long/short basket, asking what drives P&L or risk, or whether returns are alpha or just beta."
---

# Factors and portfolio risk

```python
import os, sys, numpy as np
np.set_printoptions(legacy="1.25")                    # plain numbers when printing results
sys.path.insert(0, os.path.expanduser("~/.claude/skills/quant-factor-risk/scripts"))
import factor_risk as fr
```

Panels are dates x assets. Signals are dated when known; `forward_returns` skips a bar by default so the signal's own close is not traded.

## Does a signal rank assets?

```python
fwd = fr.forward_returns(prices, horizon=5)
fr.information_coefficient(signal, fwd, horizon=5)     # horizon corrects for overlap
fr.quantile_returns(signal, fwd, q=5, horizon=5)       # monotonic, or one bucket doing it all?
fr.information_coefficient(fr.neutralize(signal, beta, log_size), fwd, horizon=5)
fr.fama_macbeth(fwd, {"mom": mom, "carry": carry}, horizon=5)
```

Mean IC of 0.02-0.05 is good. Above 0.15 look for look-ahead first. Ignoring overlap turns 5% false positives into about 50%.

## Alpha or beta?

`fr.alpha_beta(r, factors, periods_per_year=365)`. When closes do not line up: `fr.lagged_beta(r, market)`.

## Build a book

1. Volatility and correlation: `cov = fr.covariance(returns, periods_per_year=365)`.
2. Weights: `fr.inverse_vol_weights(vol, sides=sides)` or `fr.risk_parity_weights(cov)`.
3. Dollar-neutral is not beta-neutral. Low-vol longs against high-vol shorts are net short: `fr.beta_neutral(weights, fr.shrunk_betas(returns, market)["shrunk"])`.
4. Look at what was built: `fr.book_risk(weights, cov, betas)`. `effective_bets` of 2 on 20 positions means two bets.

Size of the whole book: quant-bet-sizing.

## Barra / Axioma-style model

Use with roughly 50+ assets; below that use `covariance` and a few hand-picked factors.

```python
styles = {"value": fr.standardize_exposure(raw_value, cap), "mom": fr.standardize_exposure(raw_mom, cap)}
m = fr.fit_factor_model(returns, styles, groups, cap)                    # exposures at t-1 explain returns at t
F = fr.factor_covariance(m["factor_returns"], periods_per_year=365)
D = fr.specific_variance(m["specific_returns"], periods_per_year=365)
X = fr.exposure_matrix(m, styles, date)
fr.factor_risk(weights, X, F, D)                                         # where the risk sits
fr.attribute_return(weights, X, m["factor_returns"].loc[day], m["specific_returns"].loc[day])   # why it made money; adds up exactly
```

Check the model before trusting it: `fr.bias_statistic(portfolio_returns, forecast_vol)`, about 1. Above 1.2 it understates risk. Test it on the optimised portfolio too, because an optimiser loads up on whatever the model misses.

## Tail risk

`fr.var_es(r, level=0.99)` and, for a daily VaR forecast, `fr.var_backtest(breaches, level=0.99)`. Beyond 99%, or with clustering, use quant-distributions-tails.
