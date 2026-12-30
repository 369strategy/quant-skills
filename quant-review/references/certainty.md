# How sure? Always ask

The level of certainty belongs to the user, like the order size. It decides what "proven" means, so ask before running a test, every time, unless this conversation already holds the answer for this question.

## The question

> How sure should the result be? You can pick one or several:
> - 90%: quicker to say yes; with nothing there, about 1 test in 10 still looks real
> - 95%: the usual level; about 1 in 20
> - 99%: strict; about 1 in 100, and it needs about 50% more data than 95% to see the same edge
> - any other number

Let them choose several (multi-select in the question tool). Do not mark one as recommended unless they ask. If they ask: the more money or the more variants tried, the higher.

Together with a recording, ask the same about the measured cost: how sure, and how precise.

## Rules

- **Before the results.** A level picked after seeing the p-value is worth nothing. If the user changes it afterwards, do it, but show both.
- **Several levels: report all of them**, also the ones that fail. "Holds at 90%, not proven at 99%" is a full answer. Never lead with the kindest.
- **No answer or nobody to ask**: run 90%, 95% and 99%, show all three, and say that nobody chose them.
- It is not the chance that the strategy is good. 95% means: with no edge, a result this far from zero, up or down, comes up about 5% of the time, for one honest try. Bad prices, look-ahead or a changed market are not in it at any level.
- Higher certainty means more "not proven" on real but small edges. Say what would have been visible: `min_detectable_mean`, `years_needed`.

## Where it goes

| Tool | How to pass it |
|---|---|
| `full_review` | `conf=0.95` or `conf=[0.90, 0.95, 0.99]`: one verdict per level in `verdicts` |
| `mean_test`, `diff_test`, `sharpe_test`, `bootstrap_ci`, `correlation_test` | `conf=0.99` for the range; compare `p` with 1 - level |
| `group_test`, `volatility_test`, `rate_test`, `table_test`, `permutation_test`, regressions, stationarity and cointegration | compare `p` with 1 - level |
| `adjust_pvalues`, `years_needed`, `trades_needed`, `min_detectable_mean`, `false_positive_rate`, `stationarity`, `pairs_scan`, `confidence_sequence` | `alpha` = 1 - level |
| `deflated_sharpe` | compare `dsr` with the level |
| `brier`, `market_weight`, `calibration_test`, `compare_probabilities` | `conf` |
| `kelly_empirical`, `stake_against_market` | `conf`: below it the stake is 0 |
| `cost_range`, `delay_cost` | `conf` |
| `tail_risk`, `half_life`, `poisson_rate` | `conf` for the range around the estimate |
| `var_es`, `var_backtest` | `level` is how extreme the loss is (99% day), NOT the certainty: ask separately |

With several levels call the function once per level, unless it takes a list (`full_review`, `cost_range`).

A test on few independent events cannot reach high levels at all: with 6 events the sign-flip test stops at about 97%, with 8 at about 99%. Say so instead of using a test that pretends otherwise.
