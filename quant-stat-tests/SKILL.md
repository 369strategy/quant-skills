---
name: quant-stat-tests
description: "Statistical significance for trading and research results, done with tests that survive clustered, overlapping, autocorrelated and fat-tailed data. Use whenever the question is whether an edge, win rate, Sharpe or difference is real or luck, how many trades or years are needed, how to correct for many tests, for any t-test, F-test, ANOVA, chi-square, variance, win-rate, correlation or permutation test, whether a p-value or t-test can be trusted, or for bootstrap and confidence intervals, even if the user just asks 'is this significant?'."
---

# Is it real, or luck?

The usual mistake is not the formula. It is counting 500 overlapping trades from 12 crashes as 500 observations. Find the number of independent events first; the test follows from that. For a whole strategy or trade list use `full_review` in quant-review, which adds the bias checks.

```python
import os, sys, numpy as np
np.set_printoptions(legacy="1.25")                    # plain numbers when printing results
sys.path.insert(0, os.path.expanduser("~/.claude/skills/quant-stat-tests/scripts"))
import stat_tests as st
```

**Certainty: always ask.** Before any test, range or verdict, ask the user how sure it must be: one level or several (90%, 95%, 99%, any number). Pass their levels on and report each: `~/.claude/skills/quant-review/references/certainty.md`.

## Steps

1. **State the claim** in one sentence with its unit: mean P&L per trade, annual Sharpe, difference between A and B.
2. **Check the data shape**, which also names the right test:
   ```python
   a = st.audit_assumptions(pnl, times=entry_times, holding=holding_period)   # findings, recommended, naive_p, robust_p
   ```
3. **Run the matching test** (table below).
4. **If not significant, say what could have been seen**: `st.min_detectable_mean(sd, n_eff)`. "No effect" and "too little data" are different answers.
5. **Correct for everything tried**, including variants abandoned along the way: `st.adjust_pvalues(pvals, method="holm")`. For strategy variants use quant-backtest-validation instead, because their returns are correlated.

## Which test

| Data | Call |
|---|---|
| Trades that overlap or share events | `ids = st.merge_events(entry_times, gap=holding_period)` then `st.mean_test(pnl, clusters=ids)` |
| Daily or hourly P&L series | `st.mean_test(r, serial=True)` |
| Overlapping h-period returns sampled every period | `st.mean_test(r, horizon=h)` |
| Truly separate trades | `st.mean_test(pnl)` |
| A against B, different trades | `st.diff_test(a, b, clusters_a=ids_a, clusters_b=ids_b)` |
| A against B, same dates | `st.mean_test(a - b, serial=True)` |
| 3 or more groups: weekdays, coins, regimes (ANOVA) | `st.group_test(pnl, groups, clusters=ids)`; one series in time order: `serial=True` |
| Is one more volatile (instead of the variance F-test) | `st.volatility_test(x, groups, clusters=blocks)` |
| Two win rates | `st.rate_test(wins_a, wins_b, clusters_a=ids_a, clusters_b=ids_b)`, or totals: `st.rate_test((58, 100), (52, 100))` |
| Two categories, such as exit reason by coin (chi-square) | `st.table_test(rows, cols, clusters=ids)` |
| A against B, few or odd-shaped observations | `st.permutation_test(a, b, clusters_a=ids_a, clusters_b=ids_b)` |
| Correlation | `st.correlation_test(x, y, serial=True)` |
| Several regression factors together (joint F-test) | `ec.joint_test(y, X, names)` in quant-regression-causal |
| Sharpe ratio | `st.sharpe_test(r, periods_per_year=365)` |
| Two Sharpes, same dates | `st.sharpe_diff_test(r1, r2, periods_per_year=365)` |
| Median, profit factor, any other statistic | `st.bootstrap_ci(x, stat=fn, clusters=ids)` |
| Actual against random entries | `st.placebo_pvalue(actual, placebo_results)` |
| Probabilities and forecasts | quant-forecasting |

- With fewer than about 30 clusters read `p_signflip`, not the t-test. With fewer than 6 it cannot reach 5% two-sided at all, and any test that does is leaning on an assumed normal distribution: say so.
- `group_test`: read `pairs` only when the overall `p` is small, and only its `p_holm`. Picking the best weekday and t-testing it alone is the classic false discovery.
- `volatility_test` between two periods of one series: blocks of about 100 observations, `np.arange(n) // 100`. Short blocks give false alarms, because volatility comes in spells.
- A higher win rate is not a better strategy. Test the mean P&L too.
- `periods_per_year`: 365 for daily crypto, 252 for stocks, 8760 for hourly crypto.

## Was the right test used?

Do not argue about it, measure it. Remove the effect from the user's own data, keep the dependence, and count false alarms:

```python
f = st.false_positive_rate(lambda x, ids: my_test(x, ids), pnl, clusters=ids)
f["false_positive_rate"], f["fit_for_purpose"]        # should be near 0.05, or pass alpha=1 - the certainty chosen
```

A plain t-test on clustered trades often gives 25-30% false alarms instead of 5%.

## Planning

`st.years_needed(sharpe_ann=1.0)` is about 8 years. `st.trades_needed(mean, sd, design_effect=st.effective_n(pnl, clusters=ids)["design_effect"])`. Say these numbers before anyone starts a 3-week live test meant to "prove" a Sharpe of 1.

## Report

Effect with its interval at each certainty the user chose, number of independent events (not just trades), test used and why, number of things tried. p = 0.04 after 20 variants is nothing.

## Limits: warn about these

End every answer that gives a result with **Limits**: the one to three rows below that matter most for this data, in plain words, saying which way the result would be wrong. When the data clearly breaks a row, say so before the result, not after it. Leave out rows that do not apply.

| Method | Assumes or ignores | So the result |
|---|---|---|
| Every p-value here | the data come from one stable process | says nothing about a market that changes; past luck and future edge are different questions |
| `mean_test`, `diff_test` with clusters | clusters are independent of each other | p too small if clusters share a regime; unreliable under about 30 clusters |
| `mean_test` with `serial=True`, `sharpe_test`, `sharpe_diff_test` | dependence fades within the sample; finite variance | too confident for very slow strategies and for rare huge losses not yet seen |
| `merge_events` | the gap you choose defines an event | too small a gap makes p too small: show it for two gaps |
| `group_test`, `volatility_test` | enough independent events in each group | weak with few events; volatility needs blocks of about 100 |
| `rate_test` | counts wins, not their size | a better win rate can lose more money |
| `table_test` | finds that two things go together | not which cell, not why |
| `permutation_test` | the two groups are exchangeable if nothing differs | can also react to different spread or shape, not only to the mean |
| `correlation_test` | one stable relation | misses curved links; breaks in crashes, when it matters most |
| `bootstrap_ci` | the sample already contains the bad cases | too narrow for tails, maxima and under about 30 events |
| `effective_n` | estimated from the same data | noisy itself: a rough guide |
| `adjust_pvalues` | you list every test that was run | too kind when some are left out; Holm is strict for correlated tests |
| `years_needed`, `trades_needed`, `min_detectable_mean` | the effect and spread you typed in are true | too short a plan when they come from a lucky backtest |
| `placebo_pvalue` | the placebo differs only in the thing tested | as good as the placebo, no better |
| `audit_assumptions`, `false_positive_rate` | a check on this sample | passing does not prove independence |
