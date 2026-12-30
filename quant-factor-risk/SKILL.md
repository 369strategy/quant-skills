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

**Certainty: always ask.** Before any test, range or verdict, ask the user how sure it must be: one level or several (90%, 95%, 99%, any number). Pass their levels on and report each: `~/.claude/skills/quant-review/references/certainty.md`.

## Does a signal rank assets?

```python
fwd = fr.forward_returns(prices, horizon=5)
fr.information_coefficient(signal, fwd, horizon=5)     # horizon corrects for overlap
fr.quantile_returns(signal, fwd, q=5, horizon=5)       # monotonic, or one bucket doing it all?
fr.information_coefficient(fr.neutralize(signal, beta, log_size), fwd, horizon=5)
fr.fama_macbeth(fwd, {"mom": mom, "carry": carry}, horizon=5)
```

Mean IC of 0.02-0.05 is good. Above 0.15 look for look-ahead first. Ignoring overlap turns 5% false positives into about 50%.

**Costs and latency first.** Before calling anything tradable, ask the user which exchange, broker or data feed they use, their fees, median and average spread, order size and latency (where it runs, median and p99 delay). Offer to pull the history, or to build a recorder if there is none, at the frequency they want: `costs-first.md` and `latency-first.md` in `~/.claude/skills/quant-microstructure/references/`.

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

## Limits: warn about these

End every answer that gives a result with **Limits**: the one to three rows below that matter most for this data, in plain words, saying which way the result would be wrong. When the data clearly breaks a row, say so before the result, not after it. Leave out rows that do not apply.

| Method | Assumes or ignores | So the result |
|---|---|---|
| `forward_returns` | a trade at the close, any size | too good for illiquid names |
| `information_coefficient`, `quantile_returns` | equal weight per asset, no costs | a good IC can lose after costs, or sit in names you cannot trade or short |
| `neutralize` | linear exposure, right factor data | hidden exposure remains |
| `fama_macbeth` | linear effects, exposures measured without error | noisy exposures pull the slope toward zero |
| `alpha_beta` | constant beta, and your list of factors | alpha is only what THESE factors miss |
| `lagged_beta` | delays shorter than the lags given | still too small for very stale prices; noisier than plain beta |
| `shrunk_betas`, `beta_neutral` | betas stay as estimated | neutral books lose neutrality in a crash, when betas rise together |
| `covariance` | the past correlation holds | risk too low in a crash; complete rows only, so new assets drop out |
| `inverse_vol_weights`, `risk_parity_weights` | volatility is the risk | heavy in calm assets that can gap; says nothing about return |
| `book_risk` | normal days | not the loss on a bad day: use quant-distributions-tails |
| `var_es`, `var_backtest` | the sample contains the bad days; losses not clustered | too low after calm periods; the test has little power with under about 1,000 days at 99% |
| `standardize_exposure`, `fit_factor_model`, `exposure_matrix` | your factors, sectors and market caps as known then; 50+ assets | this is the Barra/Axioma method, not their data; missing factors land in specific risk |
| `factor_covariance`, `specific_variance`, `factor_risk` | slowly changing risk, specific returns unrelated across assets | too low for crowded trades and for portfolios built by an optimiser |
| `attribute_return` | the model's factors | adds up exactly, also when the factors are the wrong ones |
| `bias_statistic` | enough periods, stable portfolio | 1.0 on average can hide too low in stress and too high in calm |
