# Bias checklist

Each row: how it sneaks in, the sign it leaves, how to check. Functions are in quant-backtest-validation unless noted. `full_review` runs those that need no judgement; the rest are yours.

## Data

| Bias | How it gets in | Check |
|---|---|---|
| Survivorship | today's index or listing used for the past | `audit_universe`: no leavers = fatal |
| Delisting | the last return, often -30% to -100%, is missing | `missing_return_bounds` |
| Backfill | funds or coins added with their good history | drop data from before the date of inclusion |
| Point-in-time | revised fundamentals, restated figures | use filing date plus a delay |
| Ticker reuse, splits | vendor stitches two companies; unadjusted split | `audit_prices` |
| Frozen or indicative prices | halted, illiquid, stale feed | `audit_prices`, volume filter |
| Failed download read as "no data" | cached empty result | count failures separately from empties |

## Timing

| Bias | How it gets in | Check |
|---|---|---|
| Look-ahead in code | full-sample mean, `bfill`, centred window, resample labels | `lookahead_test` |
| Look-ahead in the file | vendor stamps bar by start time | shift one bar and compare: `delay_curve` |
| Same-bar trading | signal and fill at the same close | delay of at least 1 |
| Universe chosen by outcome | "top 20 coins" by today's size | rank with data known then |
| Clock mismatch | two venues' timestamps | one receive clock |

## Execution

| Bias | How it gets in | Check |
|---|---|---|
| Touch counted as fill | limit at the low of the bar | `limit_fill` with `trade_through` |
| Stop and target in one bar | order assumed favourable | assume the stop, or finer data |
| Bid-ask bounce | reversal signal on last prices | redo on mid or on executable prices |
| Free liquidity | trade larger than the book | size against depth, square-root impact |
| Funding, borrow, fees | wrong interval, borrow ignored | recompute one trade by hand |

## Selection

| Bias | How it gets in | Check |
|---|---|---|
| Many tries, one report | variants dropped quietly | list all: `deflated_sharpe`, `reality_check`, `pbo` |
| Test set looked at repeatedly | tuning on "out of sample" | it is in sample now; only new data counts |
| Stopping when it looks good | peeking | `confidence_sequence` in quant-paper-trading |
| Period chosen | starts at the bottom, ends at the top | all start dates; per year |
| One event carries it | crash, one coin | `concentration` |
| Market exposure sold as skill | long-only in a bull market | `shift_placebo`; `alpha_beta` in quant-factor-risk |

## Reasoning

- Not significant is not "no effect": give the smallest effect that would have been seen.
- "A is significant, B is not" does not mean A is better than B: test the difference.
- Significant is not large: compare with costs.
- Average of ratios is not ratio of averages; mean of annual returns is not compound growth.
- Simpson: check that the result holds within groups, not only pooled.
- Regression to the mean: the worst or best performers were partly unlucky or lucky.
