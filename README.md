# quant-skills

15 skills for [Claude Code](https://claude.com/claude-code) covering statistical inference, backtest validation, market microstructure, derivatives, risk and execution research.

Each skill pairs a written protocol with tested Python implementations. Claude selects the estimator that matches the dependence structure of the data, runs it from audited code instead of rederiving it, and reports effect size, interval, effective sample size and model limitations.

The library contains no trading signals, reads no credentials and submits no orders.

**Contents:** [Installation](#installation) · [Usage](#usage) · [Required inputs](#required-inputs) · [Review framework](#review-framework) · [Skill reference](#skill-reference) · [Market data capture](#market-data-capture) · [Glossary](#glossary) · [Limitations](#limitations) · [Repository and tests](#repository-and-tests)

## Installation

Requirements: Claude Code, Git, Python 3. Developed and tested on Python 3.14 under Windows; macOS and Linux are untested.

```
git clone https://github.com/369strategy/quant-skills.git
cd quant-skills
python -m pip install -r requirements.txt
python tests/install.py
```

The installer copies the skills to `~/.claude/skills`, replacing only the `quant-*` folders of the same names. Skills load at session start, so open a new session after installing or updating (`git pull`, then `python tests/install.py`).

## Usage

Skills are invoked automatically when a request matches. `/quant-review` forces the full validation battery.

**Validation and inference**

- "Run the full review on this weight matrix with 6 bp one-way costs. I tested 140 parameter sets; use the full trial matrix for PBO, SPA and the deflated Sharpe, and report verdicts at 95% and 99%."
- "These 1,800 trades cluster around liquidation cascades. Estimate the design effect, test mean P&L with event-clustered errors, and give the minimum detectable effect at 80% power."
- "Truncation-test my signal function for look-ahead, then show Sharpe decay for execution lags of 0 to 5 bars."
- "Is the Sharpe difference between these two overlapping strategies significant under HAC errors?"

**Time series, factors and causality**

- "Scan these 60 perps for cointegrated pairs with FDR control, then give half-life intervals and Bertram-optimal entry bands for the survivors."
- "Neutralise this signal to beta, size and volatility. Does the rank IC at a 5-day horizon survive overlap correction?"
- "Fit a cross-sectional factor model, decompose the book's risk into factor and specific, and check the bias statistic."
- "Estimate abnormal returns around token unlocks with a market model and event-clustered inference."

**Microstructure and execution**

- "Record L2 depth, then decompose effective spread into realised spread and adverse selection at 1, 5, 15 and 60 seconds."
- "Estimate Hayashi-Yoshida lead-lag between these two venues. Does the lead exceed my p99 order latency after costs?"
- "Calibrate fill intensity from my quote log and derive GLFT quotes with an inventory penalty. What is net maker edge after markout?"
- "Compare Almgren-Chriss and Obizhaeva-Wang schedules for unwinding $2M over four hours."

**Derivatives, tails and sizing**

- "Fit an SVI smile to this expiry, test it for butterfly and calendar arbitrage, and extract the risk-neutral probability above 120k."
- "Is the 30-day variance risk premium significant on non-overlapping windows, and what does the left tail of the short-vol P&L look like?"
- "Fit a GPD to declustered losses and give 99.9% expected shortfall with bootstrap intervals and a threshold-stability check."
- "Size this book with joint Kelly under estimation error, capping the probability of a 25% drawdown at 5%."
- "Run a reverse stress for a $50k loss on the current cross-margin book, and estimate 30-day liquidation probability at 3x and 5x."

## Required inputs

Before evaluating anything tradable, Claude asks for the parameters below. None is assumed silently: missing costs or latency block a clean verdict or are labelled as assumptions.

| Input | Role |
|---|---|
| Venue, broker or data feed | No venue is hardcoded; connectivity is written per source |
| Maker and taker fees, order type | Net edge, break-even turnover |
| Median and time-weighted average spread | The mean, not the median, enters the backtest, because wide-spread states are traded too |
| Order notional | Depth consumption and slippage |
| Deployment location, median and p99 latency | Signal decay between decision and arrival; stale-quote exposure |
| Historical data access or a recording mandate, with frequency and duration | Quote and depth history is rarely available for free |
| Confidence level or levels | Fixed before results are seen; several levels give one verdict each |

## Review framework

`full_review` in `quant-review` runs up to 16 checks, subject to the inputs supplied. Checks that cannot run are reported as NOT RUN.

| Check | Hypothesis or diagnostic | Input |
|---|---|---|
| bad prices | Bad ticks, stale prices, unadjusted splits, impossible jumps | prices |
| survivorship | Point-in-time universe coverage; sensitivity to removing top performers | membership history or a strategy function |
| look-ahead | Signal invariance when future data are truncated | signal function |
| same-bar trading | Returns earned on the bar that generated the signal | returns, weights |
| late execution | Performance decay with one extra bar of delay | weights |
| costs | Break-even one-way cost against the cost supplied | weights, costs |
| against holding | Alpha over an equal-weight hold of the same assets | asset returns |
| luck | Mean return or P&L, HAC or event-clustered | returns or trades |
| number of tries | SPA test and PBO, or the deflated Sharpe ratio | trial matrix or trial count |
| timing | Circular-shift placebo at constant exposure and turnover | weights |
| stable over time | Equality of annual means after market exposure | two years of returns |
| few big winners | P&L concentration by event or month | trades, or 24 months |
| parameters | Joint perturbation of up to ±20% | strategy function |
| after tuning | Sharpe degradation after the calibration date | calibration date |
| groups | Welch ANOVA across labels | labelled trades |
| stress test | Beta, correlation-one, hedge-failure and squeeze scenarios | weights |

**The verdict**

| Verdict | Condition |
|---|---|
| DOES NOT HOLD | At least one check fails outright |
| NOT PROVEN | The null of luck, passive exposure or selection is not rejected. Absence of evidence, not evidence of absence |
| NOT CLEARED | No flaw found, but an essential check did not run: bad prices, survivorship, look-ahead, costs, against holding, luck or number of tries |
| HOLDS | All essential checks passed, or were declared not applicable. Conditional on the data; silent on fills, capacity and future regimes |

In simulation, about 1% of zero-edge strategies reach HOLDS at the 95% level.

Programmatic use:

```python
import os, sys, pandas as pd
sys.path.insert(0, os.path.expanduser("~/.claude/skills/quant-review/scripts"))
import review as rv

trades = pd.read_csv("trades.csv")                     # pnl, entry, exit, optional labels
r = rv.full_review(365, trades=trades, by=["coin"], n_trials=20, conf=[0.90, 0.95, 0.99])
rv.show(r)
```

The first argument is the number of periods per year (365 for daily crypto, 252 for daily equities). Abridged output for a synthetic trade list:

```
CERTAINTY: 90%, 95%, 99%
VERDICT: at 90%: NOT PROVEN: number of tries | at 95%: NOT PROVEN: luck, number of tries | ...
  NOT PROVEN luck               260 trades = 230 independent events; mean +0.093 per trade, p = 0.063
  NOT PROVEN number of tries    best of 20 tries, by event: chance it is real 49%
  NOT RUN    look-ahead         needs signal_fn and its data
  NOT RUN    costs              the edge is gone when entry and exit together cost 0.093 per trade
  OK         groups             coin: p = 0.681. No proven difference, so do not pick the best one
```

A trade list alone cannot reach HOLDS: look-ahead, survivorship and turnover require prices and weights.

## Skill reference

Tables list the principal functions. Every `SKILL.md` closes with the assumptions of each method and the direction of the resulting bias.

### Inference and validation

#### [quant-review](quant-review/)

Orchestrates the review framework and routes to the other skills. Includes a bias checklist (data, timing, execution, selection, reasoning) and a test-selection guide.

#### [quant-stat-tests](quant-stat-tests/)

Inference under clustering, serial dependence and non-normality. The number of independent events is established before a test is chosen.

| Function | Method | Application |
|---|---|---|
| `mean_test` | t-test with cluster-robust or Newey-West errors; sign-flip test for few clusters | Mean P&L, including overlapping holding periods |
| `diff_test` | Welch t-test; clustered difference in means | Comparing strategies or subsamples |
| `group_test` | Welch ANOVA with Holm-adjusted pairwise contrasts | Heterogeneity across assets, weekdays or regimes |
| `volatility_test` | Brown-Forsythe | Equality of dispersion under fat tails |
| `rate_test` | Score test with Newcombe interval; clustered variant | Difference in hit rates |
| `table_test` | Pearson chi-square, permutation fallback for sparse cells | Association between categorical variables |
| `permutation_test` | Permutation of labels, by cluster where applicable | Small-sample two-group comparison |
| `correlation_test` | Spearman or Pearson with dependence-robust errors | Association between autocorrelated series |
| `bootstrap_ci` | Cluster and stationary block bootstrap | Intervals for arbitrary statistics |
| `sharpe_test`, `sharpe_diff_test` | Sharpe inference under skew, kurtosis and autocorrelation; delta method (Ledoit-Wolf) | Significance and comparison of Sharpe ratios |
| `adjust_pvalues` | Holm, Benjamini-Hochberg, Benjamini-Yekutieli | FWER and FDR control |
| `years_needed`, `trades_needed`, `min_detectable_mean` | Power analysis | Sample-size planning; interpreting null results |
| `false_positive_rate` | Empirical size by dependence-preserving resampling | Checking that a test is valid for the data at hand |

#### [quant-backtest-validation](quant-backtest-validation/)

| Function | Method | Application |
|---|---|---|
| `lookahead_test` | Truncation invariance | Detecting future information in signals |
| `audit_universe`, `winners_removed`, `survivor_placebo` | Point-in-time coverage, top-performer exclusion, simulated survivors | Survivorship bias |
| `audit_prices` | Rule-based data audit | Bad ticks, stale prices, splits, duplicate bars |
| `delay_curve` | Sharpe as a function of execution lag | Alpha decay and timestamp errors |
| `breakeven_cost_bps` | Cost at zero mean net return, on drifted-weight turnover | Cost capacity of the edge |
| `versus_holding` | Regression on an equal-weight hold | Separating alpha from passive exposure |
| `deflated_sharpe` | Deflated Sharpe ratio (Bailey and López de Prado) | Selection bias from the number of trials |
| `pbo` | Combinatorially symmetric cross-validation | Probability of backtest overfitting |
| `reality_check` | Hansen's SPA with StepM | Data-snooping control over the trial set |
| `walk_forward_select`, `purged_kfold` | Walk-forward selection; purged K-fold with embargo | Out-of-sample evaluation under label overlap |
| `shift_placebo` | Circular shift of the weight matrix | Timing skill at constant exposure |
| `sensitivity`, `concentration` | Marginal and joint parameter perturbation; contribution analysis | Parameter fragility, dependence on few events |

#### [quant-scenarios](quant-scenarios/)

| Function | Method | Application |
|---|---|---|
| `crash_cases` | Beta, correlation-one, hedge-failure and squeeze scenarios | Stress loss under alternative dependence |
| `replay` | Historical worst windows applied to current positions | Historical stress testing |
| `reverse_stress` | Most plausible joint move for a target loss, given the covariance | Reverse stress testing |
| `liquidation_price`, `liquidation_move`, `margin_stress` | Isolated and cross-margin mechanics, including funding | Perpetual futures margin risk |
| `liquidation_chance` | Detrended block resampling with intrabar extremes | Liquidation probability by leverage and horizon |
| `tornado`, `two_way`, `break_even`, `cases` | One-way, two-way and joint sensitivity | Ranking the assumptions that drive the result |

Measured crash and squeeze magnitudes: [crash-library.md](quant-scenarios/references/crash-library.md).

### Alpha research

#### [quant-timeseries-pairs](quant-timeseries-pairs/)

| Function | Method | Application |
|---|---|---|
| `stationarity` | ADF and KPSS, read jointly | Unit-root diagnosis of spreads, basis and funding |
| `variance_ratio` | Lo-MacKinlay, heteroskedasticity-robust | Mean reversion against trend |
| `cointegration`, `johansen` | Engle-Granger with MacKinnon critical values; Johansen trace test | Long-run equilibrium between prices |
| `pairs_scan` | Exhaustive Engle-Granger with FDR correction | Pair selection |
| `half_life` | Median-unbiased AR(1) (Andrews 1993) with intervals valid near a unit root | Speed of mean reversion |
| `garch`, `garch_forecasts` | GARCH(1,1), GJR-GARCH; walk-forward refitting | Conditional volatility without look-ahead |
| `ewma_vol`, `ohlc_vol` | EWMA; range-based estimators including Yang-Zhang and Rogers-Satchell | Efficient volatility estimation |
| `compare_vol_forecasts` | Diebold-Mariano on QLIKE loss | Ranking forecasts against a noisy proxy |
| `level_shift` | Shao-Zhang self-normalised test | Structural break at an unknown date |
| `regime_probabilities` | Markov-switching model, filtered probabilities | Real-time volatility regime |

#### [quant-factor-risk](quant-factor-risk/)

| Function | Method | Application |
|---|---|---|
| `information_coefficient`, `quantile_returns` | Cross-sectional rank IC and quantile spreads, overlap-corrected | Signal evaluation |
| `neutralize`, `fama_macbeth` | Cross-sectional residualisation; Fama-MacBeth regressions | Incremental signal content |
| `alpha_beta`, `lagged_beta` | Factor regression with HAC errors; Dimson beta | Attribution, asynchronous pricing |
| `covariance`, `shrunk_betas` | Ledoit-Wolf and EWMA covariance; Vasicek shrinkage | Stable second moments |
| `inverse_vol_weights`, `risk_parity_weights`, `beta_neutral` | Risk-based allocation | Portfolio construction |
| `fit_factor_model`, `factor_risk`, `attribute_return` | Barra/Axioma-style cross-sectional factor model | Risk decomposition and P&L attribution (exposures supplied by the user) |
| `bias_statistic` | Standardised realised-to-forecast volatility | Risk-model calibration |
| `var_es`, `var_backtest` | Historical, normal and GPD VaR/ES; Kupiec and Christoffersen tests | Tail risk and its backtest |

#### [quant-regression-causal](quant-regression-causal/)

| Function | Method | Application |
|---|---|---|
| `diagnose` | White or Breusch-Pagan, Breusch-Godfrey, RESET | Heteroskedasticity, serial correlation, misspecification |
| `regress`, `joint_test` | OLS with HC3, HAC or clustered errors; robust F-test | Multifactor regression, joint significance |
| `iv_2sls` | Two-stage least squares with first-stage diagnostics | Endogenous regressors |
| `diff_in_diff` | Two-way fixed effects, clustered, with a pre-trend test | Policy and venue changes |
| `event_study` | Market-model abnormal returns | Listings, unlocks, earnings |
| `granger` | Robust Granger test | Predictive precedence, not causation |

#### [quant-forecasting](quant-forecasting/)

| Function | Method | Application |
|---|---|---|
| `sarimax`, `select_sarimax` | SARIMAX, order selection by AICc | Conditional mean with exogenous regressors |
| `rolling_origin`, `compare_forecasts` | Rolling-origin evaluation; Diebold-Mariano and Clark-West | Out-of-sample skill against naive benchmarks |
| `brier`, `calibration_test` | Murphy decomposition; logistic recalibration | Reliability and resolution of probabilities |
| `market_weight`, `compare_probabilities` | Log-odds encompassing regression; paired Brier test | Information beyond market-implied odds |
| `crps`, `pit_test` | CRPS; probability integral transform | Density forecast evaluation |

### Risk, distributions and pricing

#### [quant-bet-sizing](quant-bet-sizing/)

| Function | Method | Application |
|---|---|---|
| `kelly_binary`, `kelly_odds`, `kelly_outcomes`, `kelly_portfolio` | Kelly criterion: binary, mutually exclusive and joint | Growth-optimal sizing with correlated bets |
| `kelly_uncertain`, `kelly_empirical` | Baker-McHale shrinkage; resampled empirical Kelly | Sizing under estimation error; zero when the edge is not significant |
| `stake_against_market` | Log-odds shrinkage toward the market price | Prediction-market sizing |
| `drawdown_limited`, `drawdown_distribution` | Risk-constrained Kelly; block-resampled drawdowns | Drawdown probability control |
| `vol_target` | Ex-ante volatility targeting | Leverage scaling |

#### [quant-distributions-tails](quant-distributions-tails/)

| Function | Method | Application |
|---|---|---|
| `fit_distributions`, `gof_bootstrap` | Maximum likelihood ranked by AIC; parametric-bootstrap KS | Distribution selection and adequacy |
| `fit_mixture`, `sum_independent` | Gaussian mixtures by BIC; FFT convolution | Regime mixtures, aggregate P&L |
| `threshold_table`, `decluster`, `tail_risk` | Peaks over threshold: stability, extremal index, GPD VaR/ES | Extreme quantiles with intervals |
| `block_maxima`, `hill` | GEV return levels; Hill estimator | Return periods, tail index |
| `tail_dependence`, `copula_sample` | Empirical tail dependence; Gaussian and t copulas | Joint extremes |

#### [quant-stochastic-models](quant-stochastic-models/)

| Function | Method | Application |
|---|---|---|
| `simulate_gbm`, `simulate_ou`, `fit_ou` | GBM with Merton jumps; exact Ornstein-Uhlenbeck | Path simulation and calibration |
| `touch_probability`, `exit_probabilities` | First-passage results, with discrete monitoring | Barrier hits; target against stop |
| `ou_bands` | Bertram optimal bands | Entry thresholds for mean-reverting spreads |
| `leveraged_return` | Continuously rebalanced leverage | Volatility drag |
| `poisson_rate`, `compare_rates`, `dispersion` | Exact Poisson inference; index of dispersion | Arrival rates, overdispersion |
| `fit_hawkes` | Exponential Hawkes process by maximum likelihood | Self-excitation, branching ratio |
| `markov_chain`, `hitting` | Transition matrix, expected hitting times | Regime dynamics |
| `solve_mdp` | Dynamic programming (discretised HJB) | Optimal control |

Itô calculus, Girsanov and jump processes: [stochastic-calculus.md](quant-stochastic-models/references/stochastic-calculus.md).

#### [quant-options](quant-options/)

| Function | Method | Application |
|---|---|---|
| `black_scholes`, `implied_vol`, `implied_forward` | Black-Scholes, Greeks, parity-implied forward | Pricing and inversion |
| `fit_smile`, `prob_above`, `density` | Raw SVI; Breeden-Litzenberger | Implied distribution |
| `check_arbitrage`, `calendar_check` | Static no-arbitrage conditions | Quote and surface validation |
| `american`, `digital`, `touch`, `stay_inside`, `barrier` | Early exercise with discrete dividends; first-passage and Reiner-Rubinstein formulas | American and exotic payoffs |
| `model_price`, `calibrate_model` | Merton, Heston and Bates by Fourier inversion | Jump and stochastic-volatility models |
| `coin_settled` | Inverse options | Premium and payoff settled in the underlying coin |
| `strategy`, `scenarios`, `explain_pnl` | Payoff analysis, spot-vol grid, Greek attribution including vanna and volga | Multi-leg positions |
| `vol_premium`, `event_move`, `delta_hedge` | Implied against realised on separate windows; event variance; hedging simulation | Volatility risk premium |

Common structures and their failure modes: [structures.md](quant-options/references/structures.md).

### Microstructure and execution

#### [quant-microstructure](quant-microstructure/)

| Function | Method | Application |
|---|---|---|
| `spread_stats`, `slippage_table`, `cost_per_side`, `cost_range` | Time-weighted spread; book-walk slippage; block-clustered intervals | Transaction cost estimation by order size |
| `cost_from_fills` | Cost against the decision mid | Realised transaction costs |
| `measure`, `order_latency` | Round-trip time and feed age, clock-offset corrected; stage breakdown | Latency measurement |
| `delay_cost`, `delay_budget`, `stale_quote_risk` | Post-signal drift; mid moves through resting quotes | Latency cost for takers and makers |
| `markouts` | Effective and realised spread by horizon | Adverse selection |
| `kyle_lambda`, `kyle_equilibrium`, `hasbrouck_impact` | Kyle (1985); Hasbrouck (1991) VAR | Price impact, permanent component |
| `glosten_milgrom`, `max_informed_share` | Glosten-Milgrom zero-profit quotes | Spread required under informed flow |
| `roll_spread` | Roll (1984) | Implied spread from trade prices |
| `lead_lag`, `price_discovery` | Hayashi-Yoshida; Hasbrouck information shares | Cross-venue leadership |
| `order_flow_imbalance` | Cont-Kukanov-Stoikov | Short-horizon book pressure |

#### [quant-market-making](quant-market-making/)

| Function | Method | Application |
|---|---|---|
| `avellaneda_stoikov`, `glft_quotes` | Finite-horizon and steady-state optimal quoting | Reservation price, inventory skew |
| `fit_fill_intensity` | Poisson likelihood for λ(δ) = A·exp(-kδ) | Fill-rate calibration |
| `maker_edge_bp` | Spread capture net of fees and adverse selection | Maker viability |
| `almgren_chriss` | Mean-variance execution, linear impact | Liquidation schedule |
| `obizhaeva_wang`, `transient_cost` | Transient impact with book resilience | Block and steady-rate schedule |
| `sqrt_impact_bp` | Square-root law | Order-of-magnitude impact |
| `implementation_shortfall` | Perold | Execution quality including unfilled quantity |

Also: [venue due-diligence checklist](quant-market-making/references/venue-checklist.md) and [volume-farming analysis](quant-market-making/references/volume-farming.md).

#### [quant-paper-trading](quant-paper-trading/)

| Function | Method | Application |
|---|---|---|
| `Engine`, `SimVenue`, `Ledger`, `Store` | Event-driven simulation with latency and queue position; reconciled P&L; transactional state | Forward testing and deterministic replay |
| `check_events`, `feed_health` | Gap, staleness, crossed-quote and latency diagnostics | Feed quality |
| `reconcile` | Fill matching between live and replay | Implementation parity |
| `live_vs_backtest` | Resampled backtest distribution | Live degradation beyond sampling error |
| `confidence_sequence` | Anytime-valid asymptotic confidence sequence | Continuous monitoring without inflated error |
| `triage` | Ordered diagnosis: feed, market, bot, fills | Daily P&L review |

## Market data capture

Where a source offers no quote or depth history, Claude can build a recorder for it. Source, frequency and duration are specified by the user; the scripts have no defaults for them.

1. **Adapter.** [source_template.py](quant-microstructure/assets/source_template.py) is completed from the source's current documentation. Unauthenticated market data only; for gated sources, use an export or the broker's local gateway.
2. **Validation.** `check_source.py` detects crossed or swapped sides and timestamp-unit errors, and prints price and size for comparison with the source.
3. **Capture.** `record_book.py` stores L2 depth and `record_quotes.py` stores top of book, by polling interval or on every update.
4. **Estimation.** Spread, slippage and latency cost, with intervals at the selected confidence levels.

| Resolution | Supports | Constraint |
|---|---|---|
| Every update | Latency cost, markouts, sub-minute signals, quoting simulation | Storage: full depth on an active market can reach several GB per day |
| Seconds | Spread and slippage estimation | Too coarse for latency analysis or queue modelling |
| Minutes | Average spread level | Misses intraminute liquidity gaps |

Cost intervals are clustered in hourly blocks and require at least six. A full day covers the intraday cycle; a week adds the weekend.

## Glossary

| Term | Definition |
|---|---|
| Adverse selection | Expected loss of a passive order to better-informed flow |
| Branching ratio | Expected number of events directly triggered by one event in a Hawkes process; below 1 for stationarity |
| Cointegration | A stationary linear combination of integrated series |
| Deflated Sharpe ratio | Probability that the true Sharpe exceeds the expected maximum under the null, given the number of trials |
| Design effect | Variance inflation from dependence; nominal divided by effective sample size |
| Embargo | Observations dropped after a test fold to prevent leakage |
| Endogeneity | Correlation between a regressor and the error term |
| Expected shortfall | Mean loss conditional on exceeding VaR |
| Extremal index | Inverse of the mean cluster size of threshold exceedances |
| HAC | Heteroskedasticity- and autocorrelation-consistent covariance |
| Information coefficient | Cross-sectional rank correlation between signal and forward return |
| Information share | A venue's contribution to the variance of the common efficient price |
| Markout | Mid-price move over a fixed horizon after a fill |
| MDE | Minimum detectable effect at a stated size and power |
| PBO | Probability that the in-sample optimum ranks below the median out of sample |
| QLIKE | Volatility loss function robust to noise in the realised proxy |
| Realised spread | Effective spread less the post-trade price move |
| Reservation price | Inventory-adjusted indifference price of a market maker |
| SPA | Hansen's test of superior predictive ability over a set of models |
| SVI | Stochastic-volatility-inspired parametrisation of total implied variance |
| Variance risk premium | Implied less subsequently realised variance |

## Limitations

- **Validation status.** Verified mainly against published results and simulations with known ground truth. Several skills have not been exercised on production data; defects remain possible.
- **Scope of a pass.** HOLDS is conditional on the sample and inputs. It does not cover fills, capacity, hidden liquidity or regime change. Forward-test before allocating capital.
- **Conservatism.** Dependence-robust inference has lower power. Small genuine edges in short samples will be reported as NOT PROVEN.
- **Input integrity.** Fees, timestamps, universe history and the declared number of trials are taken as given.
- **Fixed thresholds.** The chosen level governs the main tests; secondary warnings use a fixed 5%.
- **Model oversight.** Claude may misconfigure an analysis or omit a caveat. Review the NOT RUN list and the stated limits.

Security: no credential handling, signing or order submission. Network access is confined to the recorder and latency scripts, and to the configured source.

For research purposes only. Not investment advice.

## Repository and tests

```
quant-<name>/SKILL.md        protocol, function index, limitations
quant-<name>/scripts/        implementations
quant-<name>/references/     extended guidance, loaded on demand
quant-<name>/assets/         templates to copy into a project
tests/                       test suite and installer (not installed)
```

Edit the source here and reinstall; changes made in `~/.claude/skills` are overwritten.

```
python -m pip install pytest pyyaml
python tests/run_all.py
```

The suite covers published reference values, empirical size and power on simulated data, interval coverage, and consistency between documentation and code: function signatures, documented limitations and the tables in this file.
