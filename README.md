# quant-skills

15 skills for [Claude Code](https://claude.com/claude-code) that make it run proper statistical tests and bias checks on trading strategies, backtests and market data.

A skill is a folder with instructions Claude reads when a task fits, plus tested Python code it runs instead of writing the formula from scratch. The aim is simple: find out whether a result is real **before** money goes in. Most strategies that look good are luck, market exposure or a mistake in the test.

They contain no trading signals, read no keys and place no orders.

**Contents:** [Install](#install) · [Use](#use) · [What Claude asks first](#what-claude-asks-first) · [How a review works](#how-a-review-works) · [The 15 skills](#the-15-skills) · [Recording your own data](#recording-your-own-data) · [Glossary](#glossary) · [Limits](#limits) · [Files and tests](#files-and-tests)

## Install

You need Claude Code, Git and Python 3 (built and tested on 3.14, Windows; not tried on Mac or Linux).

```
git clone https://github.com/369strategy/quant-skills.git
cd quant-skills
python -m pip install -r requirements.txt
python tests/install.py
```

The last command copies the skills to `~/.claude/skills`. It replaces folders there with the same `quant-*` names and touches nothing else. Start a new Claude Code session afterwards, because open sessions keep the old version.

To update: `git pull`, then `python tests/install.py`, then a new session.

## Use

Ask in normal words. Claude picks the skill. Type `/quant-review` to be sure that the full set of checks runs.

| You ask | Skill that answers |
|---|---|
| "Check this backtest" or "is this strategy any good?" | `quant-review` |
| "Is a 58% win rate really better than 52%?" | `quant-stat-tests` |
| "Do these two coins really move together?" | `quant-timeseries-pairs` |
| "What does a $5,000 market order cost me?" | `quant-microstructure` |
| "What if the market crashes 30%?" or "when do I get liquidated?" | `quant-scenarios` |
| "How much should I bet?" | `quant-bet-sizing` |
| "Is this option spread worth it?" | `quant-options` |
| "Build a paper bot for this" | `quant-paper-trading` |

The more you give it, the more it can check: trades or returns, prices, positions, real costs, how many versions you tried, and the historical list of assets including the ones that were delisted.

## What Claude asks first

For anything that trades, Claude asks before it tests. "I don't know" is a fine answer.

| Question | Why it matters |
|---|---|
| Which exchange, broker or data feed? | None is built in. You choose. |
| Maker and taker fees | Small edges often disappear here |
| Median and average spread | The median is a normal moment; the average includes the expensive ones and belongs in the backtest |
| Order size | A large order eats through the order book and pays more |
| Where it runs, and the median and p99 delay | A fast signal can be gone before the order arrives |
| May it pull history, or build a recorder? How often, how long? | Past order books are rarely free |
| How sure must the result be? One level or several: 90%, 95%, 99%, any number | Decides what "proven" means. Choose it before seeing the result |

## How a review works

`quant-review` runs up to 16 checks in one call. Each check needs certain data; what cannot run is listed, never skipped in silence.

| Check | Question it answers | Needs |
|---|---|---|
| bad prices | Are there impossible jumps, frozen prices or missed splits? | prices |
| survivorship | Was the asset list the one known at the time, or today's winners? | list with start and end dates |
| look-ahead | Does the signal change when the future is deleted? | signal function |
| same-bar trading | Does it trade at the very price that gave the signal? | returns and positions |
| late execution | What is left when orders go out one bar later? | positions |
| costs | At which cost is the profit gone, and what do you really pay? | positions and your costs |
| against holding | Is it better than simply holding the same assets? | asset returns |
| luck | Could a strategy with no edge do this? | returns or trades |
| number of tries | Is it only the best of many attempts? | all variants, or their number |
| timing | Do the same positions at random dates do as well? | positions |
| stable over time | Does it work in most years? | two years of returns |
| few big winners | What is left without the best three events? | trades, or 24 months |
| parameters | Does a small change in the settings break it? | a function that reruns the strategy |
| after tuning | Does it still work after the date the rules were fixed? | that date |
| groups | Do coins, weekdays or sides really differ? | trades with labels |
| stress test | What does a 30% market fall do to the last positions? | positions |

**The verdict**

| Verdict | Meaning |
|---|---|
| DOES NOT HOLD | At least one check found a flaw that breaks the result |
| NOT PROVEN | It could be luck, market exposure or selection. That is "not known yet", not "bad" |
| NOT CLEARED | No flaw found, but an essential check could not run: bad prices, survivorship, look-ahead, costs, against holding, luck or number of tries |
| HOLDS | Every essential check ran and passed on this data. It says nothing about the future or real fills |

With several levels of certainty there is one verdict per level, for example "at 90%: HOLDS, at 99%: NOT PROVEN". In simulation about 1% of strategies without any edge got HOLDS at 95%.

You can also call it from Python:

```python
import os, sys, pandas as pd
sys.path.insert(0, os.path.expanduser("~/.claude/skills/quant-review/scripts"))
import review as rv

trades = pd.read_csv("trades.csv")                     # columns: pnl, entry, exit, and any labels such as coin
r = rv.full_review(365, trades=trades, by=["coin"], n_trials=20, conf=[0.90, 0.95, 0.99])
rv.show(r)                                             # verdict, every check, limits
```

Shortened output for a made-up trade list:

```
CERTAINTY: 90%, 95%, 99%
VERDICT: at 90%: NOT PROVEN: number of tries | at 95%: NOT PROVEN: luck, number of tries | ...
  NOT PROVEN luck               260 trades = 230 independent events; mean +0.093 per trade, p = 0.063
  NOT PROVEN number of tries    best of 20 tries, by event: chance it is real 49%
  NOT RUN    look-ahead         needs signal_fn and its data
  NOT RUN    costs              the edge is gone when entry and exit together cost 0.093 per trade
  OK         groups             coin: p = 0.681. No proven difference, so do not pick the best one
```

The average trade is positive, but it is not proven at 95%, and even less so as the best of 20 tries. A trade list alone can never reach HOLDS, because look-ahead, survivorship and turnover need prices and positions.

`365` is the number of periods in a year (252 for daily stock data), `n_trials` the number of versions you tried, `conf` the certainty you want.

## The 15 skills

Every skill ends with a table of limits, and Claude is told to finish each result with the ones that matter most for your data. The names in `code` are the main functions.

### Checking a result

#### [quant-review](quant-review/): start here

Runs everything above and sends the work to the other skills. It also holds a checklist of biases that cannot be automated, and a table for choosing the right statistical test.

#### [quant-stat-tests](quant-stat-tests/): real or luck?

The usual mistake is not the formula but the count: 500 overlapping trades that come from 12 crashes are about 12 observations, not 500. These tests count independent events first.

| Tool | Technical name | What it tells you |
|---|---|---|
| `mean_test` | One-sample t-test with cluster-robust or Newey-West errors | Is the average profit different from zero? |
| `diff_test` | Welch t-test, clustered | Is A better than B? |
| `group_test` | Welch ANOVA (F-test) | Do three or more groups differ, such as weekdays? |
| `volatility_test` | Brown-Forsythe test | Is one strategy or period more volatile? |
| `rate_test` | Score test for two proportions | Is one win rate really higher? |
| `table_test` | Chi-square test | Are two categories related, such as exit reason and coin? |
| `permutation_test` | Permutation test | A against B with few trades, without assuming a normal distribution |
| `correlation_test` | Spearman or Pearson, robust to autocorrelation | Is this correlation real? |
| `bootstrap_ci` | Cluster or stationary block bootstrap | A range for any statistic, such as the median or profit factor |
| `sharpe_test`, `sharpe_diff_test` | Sharpe ratio inference under fat tails and autocorrelation | Is this Sharpe real? Are two different? |
| `adjust_pvalues` | Holm, Benjamini-Hochberg, Benjamini-Yekutieli | Corrects for testing many things at once |
| `years_needed`, `trades_needed`, `min_detectable_mean` | Power analysis | How much data is needed, and what this much data could have shown |
| `false_positive_rate` | Size check by resampling | Measures how often a test gives false alarms on data shaped like yours |

#### [quant-backtest-validation](quant-backtest-validation/): is the backtest honest?

| Tool | Technical name | What it tells you |
|---|---|---|
| `lookahead_test` | Truncation test | Recomputes the signal without the future; any change is look-ahead |
| `audit_universe`, `winners_removed`, `survivor_placebo` | Survivorship checks | Is it a good strategy, or a list of today's winners? |
| `audit_prices` | Data audit | Bad ticks, frozen prices, splits, duplicates |
| `delay_curve` | Execution lag | How fast the profit fades when orders go out later |
| `breakeven_cost_bps` | Break-even cost | The one-way cost that eats the whole profit |
| `versus_holding` | Alpha against a passive benchmark | What is left after market exposure |
| `deflated_sharpe` | Deflated Sharpe ratio | The chance the result is real after N tries |
| `pbo` | Probability of backtest overfitting (CSCV) | How often the best variant in one half of the data is poor in the other |
| `reality_check` | Hansen's SPA test and StepM | Does the best variant beat the benchmark after counting all variants? |
| `walk_forward_select`, `purged_kfold` | Walk-forward, purged cross-validation | Testing on data the rule has never seen |
| `shift_placebo` | Placebo test | Is it the timing, or just what was held? |
| `sensitivity`, `concentration` | Robustness | Do small setting changes or three lost trades break it? |

#### [quant-scenarios](quant-scenarios/): what if?

| Tool | What it tells you |
|---|---|
| `crash_cases` | A market fall in four versions: as usual, all together, hedge fails, short squeeze |
| `replay` | The worst past stretches, applied to today's positions |
| `reverse_stress` | What it would take to lose a given amount |
| `liquidation_price`, `liquidation_move`, `margin_stress` | Where leverage gets you closed out, for one position or a whole account |
| `liquidation_chance` | The chance of liquidation at each leverage, from the asset's own history |
| `tornado` | Ranks your inputs by how much they move the result |
| `two_way`, `break_even`, `cases` | Two inputs at once, the value where profit is gone, best/normal/worst case |

A list of real crash and rally sizes is in [crash-library.md](quant-scenarios/references/crash-library.md).

### Finding and explaining an edge

#### [quant-timeseries-pairs](quant-timeseries-pairs/): spreads, pairs and volatility

| Tool | Technical name | What it tells you |
|---|---|---|
| `stationarity` | ADF and KPSS tests | Does the series come back to an average, or wander off? |
| `variance_ratio` | Lo-MacKinlay test | Trending, random or mean-reverting? |
| `cointegration`, `johansen` | Engle-Granger, Johansen | Are two or more prices tied together over time? |
| `pairs_scan` | Engle-Granger with multiple-testing correction | Searches many pairs without the flood of false hits |
| `half_life` | Mean-reversion half-life with a bias-aware interval | How long until half of a gap closes? |
| `garch`, `garch_forecasts` | GARCH(1,1), GJR-GARCH | Volatility forecasts; the second uses only past data |
| `ewma_vol`, `ohlc_vol` | EWMA, Yang-Zhang, Rogers-Satchell | Simpler volatility measures, often as good |
| `compare_vol_forecasts` | Diebold-Mariano on QLIKE loss | Which volatility forecast is better? |
| `level_shift`, `regime_probabilities` | Break test, Markov-switching model | Did something change? Calm or wild market now? |

#### [quant-factor-risk](quant-factor-risk/): signals, alpha, beta and portfolio risk

| Tool | Technical name | What it tells you |
|---|---|---|
| `information_coefficient`, `quantile_returns` | IC, quantile spread | Does a signal rank assets correctly? |
| `neutralize`, `fama_macbeth` | Neutralisation, Fama-MacBeth regression | Does the signal add something beyond known factors? |
| `alpha_beta`, `lagged_beta` | Factor regression, Dimson beta | Skill or market exposure? |
| `covariance`, `shrunk_betas` | Ledoit-Wolf shrinkage, Vasicek betas | Steadier risk estimates |
| `inverse_vol_weights`, `risk_parity_weights`, `beta_neutral` | Portfolio weights | Ways to spread risk |
| `fit_factor_model`, `factor_risk`, `attribute_return` | Barra/Axioma-style cross-sectional factor model | Which factors drive risk and profit? You supply the factor data |
| `var_es`, `var_backtest` | Value at risk, expected shortfall, Kupiec and Christoffersen tests | The loss on a bad day, and whether that estimate was right in the past |

#### [quant-regression-causal](quant-regression-causal/): does X cause Y?

| Tool | Technical name | What it tells you |
|---|---|---|
| `diagnose` | White, Breusch-Pagan, Breusch-Godfrey, RESET | What is wrong with a plain regression (heteroskedasticity, autocorrelation, shape) |
| `regress`, `joint_test` | OLS with HC3, HAC or clustered errors; F-test | Does a factor matter? Do several matter together? |
| `iv_2sls` | Instrumental variables | Handles endogeneity: cause and effect running both ways |
| `diff_in_diff` | Difference in differences | The effect of a change on those hit by it against those not |
| `event_study` | Abnormal returns | What happens around listings, unlocks or earnings |
| `granger` | Granger test | Does X help predict Y? Prediction, not cause |

#### [quant-forecasting](quant-forecasting/): predictions and odds

| Tool | Technical name | What it tells you |
|---|---|---|
| `sarimax`, `select_sarimax` | SARIMAX (AR, MA, seasonal, outside variables) | A forecast from a series' own past |
| `rolling_origin`, `compare_forecasts` | Rolling-origin test, Diebold-Mariano, Clark-West | Does it beat "tomorrow equals today"? |
| `brier`, `calibration_test` | Brier score, calibration | When you say 70%, does it happen 70% of the time? |
| `market_weight`, `compare_probabilities` | Log-odds regression, paired Brier test | Does your model know something the market price does not? |
| `crps`, `pit_test` | CRPS, probability integral transform | Are the forecast ranges the right width? |

### Risk, distributions and models

#### [quant-bet-sizing](quant-bet-sizing/): how much?

| Tool | Technical name | What it tells you |
|---|---|---|
| `kelly_binary`, `kelly_odds`, `kelly_outcomes`, `kelly_portfolio` | Kelly criterion | The stake that grows fastest, for one bet or several together |
| `kelly_uncertain`, `kelly_empirical` | Kelly under uncertainty | A smaller stake because your edge is an estimate; the cautious stake is 0 if it is not proven |
| `stake_against_market` | Shrinkage toward the market | A stake that respects the market's own odds |
| `drawdown_limited`, `drawdown_distribution` | Drawdown control | How deep losses can get, and the stake that limits them |
| `vol_target` | Volatility targeting | Smaller positions when markets are wild |

#### [quant-distributions-tails](quant-distributions-tails/): how bad can it get?

| Tool | Technical name | What it tells you |
|---|---|---|
| `fit_distributions`, `gof_bootstrap` | Maximum likelihood, goodness of fit | Which distribution fits, and whether it fits at all |
| `fit_mixture`, `sum_independent` | Gaussian mixtures, convolution | Calm-and-crash mixtures; the distribution of a sum |
| `tail_risk`, `threshold_table` | Generalized Pareto, peaks over threshold | Losses beyond what you have often seen, with a range |
| `block_maxima`, `hill` | GEV, Hill estimator | The worst month in N months; how fat the tail is |
| `tail_dependence`, `copula_sample` | Tail dependence, t copula | Do assets crash together? |

#### [quant-stochastic-models](quant-stochastic-models/): price paths and events

| Tool | Technical name | What it tells you |
|---|---|---|
| `simulate_gbm`, `simulate_ou`, `fit_ou` | Geometric Brownian motion with jumps, Ornstein-Uhlenbeck | Simulated prices and spreads |
| `touch_probability`, `exit_probabilities` | First-passage probabilities | The chance of touching a level; target or stop first? |
| `ou_bands` | Optimal entry bands | Where to enter a mean-reverting spread |
| `leveraged_return` | Volatility decay | What daily rebalancing costs a leveraged fund |
| `poisson_rate`, `compare_rates`, `dispersion` | Poisson process | How often something happens; are two rates different? |
| `fit_hawkes` | Hawkes process (self-exciting) | Do trades or liquidations trigger more of them? |
| `markov_chain`, `hitting` | Markov chain | What comes next, and how long until it does |
| `solve_mdp` | Dynamic programming, discretised HJB | The best action in every situation |

Itô's lemma, Girsanov and jumps are explained with trading examples in [stochastic-calculus.md](quant-stochastic-models/references/stochastic-calculus.md).

#### [quant-options](quant-options/): options

| Tool | Technical name | What it tells you |
|---|---|---|
| `black_scholes`, `implied_vol` | Black-Scholes, Greeks | Price, sensitivities and the volatility in a price |
| `fit_smile`, `prob_above`, `density` | SVI smile, Breeden-Litzenberger | The odds the option market implies |
| `check_arbitrage`, `calendar_check` | No-arbitrage checks | Are the quotes usable? |
| `american`, `touch`, `stay_inside`, `barrier`, `digital` | American and exotic options | Early exercise, dividends, touch and range bets, knock-outs |
| `model_price`, `calibrate_model` | Merton, Heston, Bates | Jumps and changing volatility |
| `coin_settled` | Inverse options | Options paid in the coin itself |
| `strategy`, `scenarios`, `explain_pnl` | Payoff, stress grid, P&L explanation | Is a spread worth it, and why did it lose? |
| `vol_premium`, `event_move`, `delta_hedge` | Volatility risk premium, event volatility | Is selling volatility paid? What move is priced in? |

13 common structures, and how each one loses money: [structures.md](quant-options/references/structures.md).

### Trading and execution

#### [quant-microstructure](quant-microstructure/): order books, costs and delay

| Tool | Technical name | What it tells you |
|---|---|---|
| `spread_stats`, `slippage_table`, `cost_per_side`, `cost_range` | Time-weighted spread, book-walk slippage | What an order of your size costs, and how sure that is |
| `cost_from_fills` | Implementation cost of real fills | What your own trades really cost: the best evidence |
| `measure`, `order_latency` | Round-trip time, feed age | How far you are from the exchange |
| `delay_cost`, `delay_budget`, `stale_quote_risk` | Alpha decay in time, stale-quote risk | What being late costs, and the longest delay the edge survives |
| `markouts` | Effective and realised spread, adverse selection | Do market makers earn here, or get picked off? |
| `kyle_lambda`, `kyle_equilibrium`, `hasbrouck_impact` | Kyle model, Hasbrouck VAR | How far does order flow move the price? |
| `glosten_milgrom`, `max_informed_share` | Glosten-Milgrom model | How wide must a quote be when some traders know more? |
| `roll_spread` | Roll model | The spread, from trade prices alone |
| `lead_lag`, `price_discovery` | Hayashi-Yoshida, information shares | Which market moves first? |
| `order_flow_imbalance` | Cont-Kukanov-Stoikov OFI | Does the book predict the next move? |

#### [quant-market-making](quant-market-making/): quoting and large orders

| Tool | Technical name | What it tells you |
|---|---|---|
| `avellaneda_stoikov`, `glft_quotes` | Avellaneda-Stoikov, Guéant-Lehalle-Fernandez-Tapia | Where to place bid and ask, given your inventory |
| `fit_fill_intensity` | Fill intensity A·exp(-k·d) | How quickly quotes fill at each distance |
| `maker_edge_bp` | Net maker edge | What is left after fees and informed traders |
| `almgren_chriss` | Almgren-Chriss | How fast to sell a large position: cost against risk |
| `obizhaeva_wang`, `transient_cost` | Obizhaeva-Wang | How to split an order when the book refills |
| `sqrt_impact_bp` | Square-root impact law | A rough price impact by order size |
| `implementation_shortfall` | Perold | The full cost against the price at the decision |

Also a [checklist for a new exchange](quant-market-making/references/venue-checklist.md) and [checks for volume farming](quant-market-making/references/volume-farming.md).

#### [quant-paper-trading](quant-paper-trading/): live tests without money

| Tool | What it does |
|---|---|
| `Engine`, `SimVenue`, `Ledger`, `Store` | A paper bot: careful fills behind the queue and after a delay, a P&L that must add up, safe restart after a crash |
| `check_events`, `feed_health` | Is the data feed good enough to believe the rest? |
| `reconcile` | Does the live bot do the same as a replay of the recorded data? |
| `live_vs_backtest` | Is live worse than bad luck explains? |
| `confidence_sequence` | A range you may look at every day without fooling yourself |
| `triage` | Reads a bad day in order: feed, market, bot, fills |

## Recording your own data

Most exchanges only show the order book of this moment. When there is no history, Claude can build a recorder for the source you choose. It asks how often and for how long; the scripts have no default.

1. **Connection file.** Claude fills in [source_template.py](quant-microstructure/assets/source_template.py) from the documentation of your exchange, broker or feed. Public data only. For a source behind a login it asks you for an export, or uses the broker's own program on your computer.
2. **Check.** `check_source.py` finds swapped sides and wrong clocks in seconds, and shows prices and sizes to compare with the source's website.
3. **Record.** `record_book.py` saves the order book, `record_quotes.py` only the best prices.
4. **Measure.** Spread, slippage and the cost of delay, with a range at each certainty you chose.

| How often | Good for | Not good for |
|---|---|---|
| Every change | delay, market making, signals that live for seconds | disk space: the whole book of a busy market can take several GB a day |
| Every few seconds | spread and slippage | anything about delay |
| Every minute | the rough level of the spread | short spikes |

At least 6 different hours are needed before there is any range at all. A full day covers every hour, a week adds the weekend. The computer must stay on.

## Glossary

**Reading a result**

| Term | Meaning |
|---|---|
| Edge, alpha | Return that is not explained by the market or luck |
| Beta | How much something moves when the market moves 1% |
| bp (basis point) | 0.01%. 100 bp = 1% |
| Sharpe ratio | Average return divided by its volatility, per year. Above 4 usually means a bug |
| Drawdown | The fall from the highest point so far |
| p-value | How often pure luck gives a result at least this extreme. It is not the chance that the strategy is bad |
| Certainty, confidence level | 95% means that with nothing there, about 1 test in 20 still looks real |
| Confidence interval | The range of true values that fit the data |
| Statistical power | The chance that a test notices an edge that is really there |
| Independent events | Observations that do not share a cause. Trades open at the same time are not independent |

**Biases**

| Term | Meaning |
|---|---|
| Look-ahead | The test uses information that was not known yet |
| Survivorship | The losers are missing because they were delisted |
| Overfitting | Rules tuned to the past until they describe its noise |
| Multiple testing | With 20 useless ideas tested at 95%, on average one looks good |
| Out of sample | Data the rules never saw. Looking twice makes it in sample |
| Placebo test | The same strategy with the meaningful part made random |

**Statistics**

| Term | Meaning |
|---|---|
| Autocorrelation | A value depends on the ones before it |
| Heteroskedasticity | The size of the noise changes over time |
| Endogeneity | Cause runs both ways, or something hidden drives both |
| Stationary | The average and volatility do not drift |
| Cointegration | Prices wander, but the gap between them does not |
| Half-life | Time until half of a gap has closed |
| Bootstrap | Resampling the data itself to see how much a result could vary |
| Fat tails | Extreme days come far more often than a normal distribution says |
| VaR, expected shortfall | The loss exceeded on 1 day in 100 (at 99%), and the average loss on those days |

**Trading and execution**

| Term | Meaning |
|---|---|
| Maker, taker | Waiting in the book with a limit order, or trading at once against it |
| Spread | The gap between the best bid and the best ask |
| Mid | The middle between them |
| Slippage | How much worse the fill is than the mid. It already contains half the spread |
| Market impact | How far your own order moves the price |
| Adverse selection | Your limit order fills just before the price moves against you |
| Markout | Where the price is some seconds after a fill |
| Latency, p99 | Delay from signal to order; 99% of the delays are shorter than the p99 |
| Funding | The regular payment between longs and shorts on a perpetual future |
| Greeks | How an option's price reacts to price (delta, gamma), time (theta) and volatility (vega) |
| Implied volatility | The volatility that explains an option's price |

## Limits

- **Tested mostly on simulated data and published examples.** Some skills have not been used on real data yet, and there may be bugs.
- **HOLDS is not a promise.** It means no flaw was found in the data given. Paper trade first, then start small.
- **Expect more "not proven".** A real but small edge with little data gets that answer too.
- **Bad input gives bad output.** Wrong prices, fees or time stamps can still pass. So can answers that are not true, such as the number of versions tried.
- **Claude can still make mistakes**, such as choosing the wrong inputs or leaving out a warning. Ask "what are the limits of this?" or "which checks did not run?".
- Research tools, not financial advice.

**Safety:** the code reads no keys, signs nothing and sends no orders. Network access happens only in the recorder and latency scripts, to the source in your connection file.

## Files and tests

```
quant-<name>/SKILL.md        what Claude reads: when to use it, steps, limits
quant-<name>/scripts/        the tested Python code
quant-<name>/references/     longer guides, read only when needed
quant-<name>/assets/         files to copy into a project
tests/                       tests and the installer (not installed)
```

Edit the skills here and run `python tests/install.py` again; changes in `~/.claude/skills` are overwritten.

```
python -m pip install pytest pyyaml
python tests/run_all.py
```

The full run takes a few minutes. The tests compare the code with published values and with simulated data where the right answer is known: pure noise should be called real about as often as the chosen level allows, and a planted edge should be found. They also check that every function named in this file and in the skills exists, and that every method has its limits listed.
