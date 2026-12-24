# Was the right test used?

Three questions decide it: what is the unit of independent evidence, how was the hypothesis chosen, what does the null really say.

## Common wrong choices

| Seen | Problem | Use instead |
|---|---|---|
| t-test on overlapping trades | counts one event many times | `mean_test(clusters=...)` |
| t-test on daily P&L of slow positions | autocorrelation | `mean_test(serial=True)` |
| OLS on h-day returns sampled daily | overlap | `horizon=h`, or HAC errors |
| Two separate t-tests to compare A and B | not a test of the difference | paired test on A minus B |
| Unpaired test on the same dates | throws away the pairing, weak | paired |
| t-test on every pair of weekdays or coins | many tries, one will "win" | `group_test`, then its `p_holm` |
| Classic ANOVA, unequal groups or shared events | false alarms (25% and more in simulation) | `group_test(clusters=...)` |
| F-test for two variances, Bartlett | rejects on fat tails alone | `volatility_test` |
| Several small t-values, "none of the factors matter" | collinear: together they may | `joint_test` |
| Textbook or Newey-West F on time series | too many false alarms | `joint_test(se="hac")` |
| Chi-square with expected counts under 5, or clustered trades | table does not apply | `table_test` |
| Textbook p-value of a correlation, time series | autocorrelation and shared volatility | `correlation_test(serial=True)` |
| Binomial test on win rate | ignores size of wins; needs right null | mean P&L; null = stop/(stop+target) |
| Sharpe with sqrt((1+SR^2/2)/T) | ignores skew, tails, autocorrelation | `sharpe_test` |
| ADF on estimated pair residual | wrong table | `cointegration` |
| ADF alone, "p = 0.3 so not stationary" | low power | with KPSS, and a half-life interval |
| KS after fitting parameters | p-value far too large | `gof_bootstrap` |
| Shapiro or Jarque-Bera on 5,000 returns | always rejects, says nothing useful | look at the tail shape |
| Pearson correlation on fat tails | one point decides | rank correlation |
| Correlation of two price levels | spurious | returns, or cointegration |
| Bonferroni on 500 near-identical variants | far too strict | `reality_check` |
| Chow test at a date seen on the chart | date was picked | `level_shift` |
| Chi-square LR for number of mixture parts | table does not apply | `fit_mixture(test_reps=...)` |
| Diebold-Mariano on nested models | biased against the larger | `compare_forecasts(nested=True)` |
| Bootstrap of single rows in a time series | destroys dependence | blocks or clusters |
| Bootstrap for a maximum, or 20 observations | does not work | EVT; or say too few |
| Poisson test on trade counts | trades cluster | `dispersion` first; count events |
| Granger called "causes" | common driver | a causal design |
| Mann-Whitney or Kruskal-Wallis to compare means | tests something else | `permutation_test`, `group_test` |
| Fixed-n p-value checked daily | peeking | `confidence_sequence` |

## Small samples

| Independent events | What can be said |
|---|---|
| under 6 | nothing at 5% two-sided. Describe, do not test |
| 6 to 30 | `p_signflip`, `permutation_test`; only large effects are visible |
| 30 to 100 | cluster t-test is fine |
| over 100 | fine, if they really are independent |

## Settle an argument by measuring

`false_positive_rate(test_fn, x, clusters=...)` in quant-stat-tests removes the effect from the actual data and counts false alarms. Near 5%: valid. 25%: the p-value means nothing, however standard the test.
