---
name: quant-review
description: "Runs the statistical tests and bias checks (survivorship, look-ahead, overfitting, costs, market exposure, luck) on any strategy, backtest, trade list, paper test or performance claim, and picks which quant-* skill to use. Use whenever trading results or market data are analysed, compared or reported, even if the user does not ask for tests, and when they ask to check, audit or sanity-check a result, 'is this legit?', 'is this strategy good?' or 'what am I missing?'."
---

# Review quantitative work

Find what would change the decision. Ten small remarks around one fatal flaw hide the flaw.

## Order

1. **Restate the claim** with numbers: what, on which data, over what period, after which costs, out of how many tries. Missing pieces are the first findings.
2. **Reproduce** the headline number from the raw inputs when code and data are there. A surprising share of reviews ends here. A trade list with asset and times can be checked without the code: recompute each return from the prices of the source the user names, and look at the correlation and the average gap. No match means a bug in the backtest, or the wrong time zone, side or asset.
3. **Compare with the lazy alternative**: holding the same assets, the market's own price, the naive forecast. "Better than zero" is the wrong question for most claims.
4. **Walk the chain**: data, look-ahead, fills and costs, number of tries, test used, robustness, conclusion. At a break, stop trusting the number but measure how much that flaw is worth. Checklist: `references/bias-checklist.md`.
5. **Was the right test used?** `references/choose-the-test.md`. When in doubt measure it with `false_positive_rate` in quant-stat-tests.
6. **Is the conclusion larger than the evidence?** One coin, one regime, in sample, gross of costs.

## Ask first

Before testing, judging, sizing or recording anything that trades, ask the user in ONE message, with the question tool if there is one (in rounds if it limits the number). Skip what this conversation or the project already answers, and repeat those values back. Offer options and say what each means, but the user decides: never pick an exchange, a recording frequency or a certainty for them. Ask as well for any rule of the strategy that is not defined in numbers ("thin", "a few seconds").

1. **Source**: which exchange, broker or data feed?
2. **Fees**: maker and taker, which tier? Market or limit orders?
3. **Spread**: median and average, for these assets at the hours traded?
4. **Order size** in dollars?
5. **Latency**: where will it run (this computer, a server, which region), and what are the median and p99 delay from decision to order at the source?
6. **Data**: may I pull the price, spread and slippage history that source offers? If it has none: do you want a recorder, for that source or another one you name? May I test the delay from the machine that will trade?
7. **Recording**, only when one is wanted: how often (every change, every second, every minute, any number) and for how long?
8. **Certainty**: how sure must the result be, one level or several (90%, 95%, 99%, any number)? Ask this every time, also when everything else is known.

Then follow `~/.claude/skills/quant-microstructure/references/costs-first.md`, `~/.claude/skills/quant-microstructure/references/latency-first.md` and `references/certainty.md`: how to get the data, how to build the recorder, and what to do without an answer. Never assume zero cost or zero delay, and never present a guess as measured.

## Run every test and bias check in one call

This is the default for any strategy, backtest or trade list, asked for or not. Pass everything there is; each input unlocks checks. Work on a copy, and read someone else's script before running it.

```python
import os, sys, numpy as np
np.set_printoptions(legacy="1.25")                    # plain numbers when printing results
sys.path.insert(0, os.path.expanduser("~/.claude/skills/quant-review/scripts"))
import review as rv                                   # also finds backtest_checks and stat_tests
r = rv.full_review(365, net=net, weights=weights, prices=prices, cost_bps=5, signal_fn=signal_fn, membership=membership, trial_returns=trial_returns, conf=[0.90, 0.99])   # conf: the level or levels the user chose
rv.show(r)                                            # verdict, every check (problems first), then limits
```

With only a list of trades: `rv.full_review(365, trades=trades, by=["coin", "weekday"], n_trials=20)`, where trades has `pnl`, `entry`, `exit`. Overlapping trades are grouped into events for you (`rv.trade_events`). A trade list alone can never reach HOLDS: look-ahead, survivorship and turnover need prices and positions. `cost_bps` works with `weights` only; for trades subtract the costs from `pnl` first.

| Status | Meaning |
|---|---|
| FAIL | a flaw that breaks the result |
| NOT PROVEN | could be luck, market exposure or selection |
| WARN | look at it and say what you found |
| NOT RUN | the input is missing. Get it if it can be got, otherwise report it. Never leave it out |
| STATED | does not apply, on someone's word: `stated={"survivorship": "BTC and ETH only, fixed before the test"}`. Only for facts the user gave or you checked |

- HOLDS appears only when all essential checks ran. In simulation about 1% of strategies with no edge got it at 95%.
- Several levels of certainty give one verdict each. Report all of them.
- Never choose inputs to get a better verdict: `n_trials` counts every variant tried, also the abandoned ones. If nobody knows, ask, or show the result for 10 and for 100.
- It does not cover fills and order size, revised data, or a wrong timestamp in the file. Go through `references/bias-checklist.md` for those.

Analysis that is not a strategy (do weekdays differ, does funding predict returns, is A better than B): pick the test in quant-stat-tests, give effect, interval, independent events and number of things tried, then read the Data, Timing and Selection tables of the checklist against the data.

## Which skill

Using several skills: take the limits from the tables of all of them, and still name at most three.

| Topic | Skill |
|---|---|
| Real or luck, sample size, p-values | quant-stat-tests |
| Backtest bias, overfitting, robustness | quant-backtest-validation |
| Spreads, pairs, half-life, GARCH, regimes | quant-timeseries-pairs |
| Signals across assets, alpha/beta, Barra-style risk, book building | quant-factor-risk |
| Order book, markouts, impact, lead-lag | quant-microstructure |
| Quoting, execution, new venue, volume farming | quant-market-making |
| Paths, barriers, Hawkes, Markov, control | quant-stochastic-models |
| Distributions, crash risk, VaR | quant-distributions-tails |
| Options: prices, smile, strategies, touch and range bets, selling volatility | quant-options |
| Predicting, SARIMAX, Brier, beating the market's odds | quant-forecasting |
| Kelly, stake, leverage, drawdown | quant-bet-sizing |
| What if: crash, stress test, liquidation, which input matters | quant-scenarios |
| Regression, does X cause Y, event study | quant-regression-causal |
| Live paper test, recorder, live against backtest | quant-paper-trading |

Common chains: new strategy = backtest-validation, stat-tests, scenarios, paper-trading, bet-sizing. Prediction market = forecasting, bet-sizing. Market-making bot = microstructure, market-making, paper-trading.

## How to work

- Tests and bias checks need no asking, but the certainty does: a number reported without them is unfinished. Changing the strategy, its rules or its settings does.
- Keep the user's rules exactly as given. Where a rule was silent and you had to choose, list the choice.
- Use the tested functions rather than writing the formula again. Known traps: a deflated Sharpe without the standard error, ordinary ADF tables on pair residuals, R/S Hurst on price levels.
- Before trusting a new check, run it on data where you know the answer: pure noise should pass 5% of the time, a planted edge should be found.
- Too good is a finding. Sharpe above 3 on daily bars, IC above 0.15, win rate above 80%: look for the bug first.

## Verdict

```
Verdict: holds / does not hold / not proven / not cleared (what was not checked), at each certainty the user chose
Why: the one or two findings that decide it, with numbers
Also found: smaller issues, one line each
Not checked: ...
Limits: what these methods assume that may not hold here, and which way that would push the result
Next: the single most useful step
```

A clean result gets said plainly too. Do not invent objections.

## Limits: warn about these

End every answer that gives a result with **Limits**: the one to three rows below that matter most for this data, in plain words, saying which way the result would be wrong. When the data clearly breaks a row, say so before the result, not after it. Leave out rows that do not apply.

| Method | Assumes or ignores | So the result |
|---|---|---|
| `full_review`, `show` | sees only the inputs it was given; not real fills, order size, restated data or wrong timestamps | "holds" means no flaw was found, not that it will make money |
| Verdict NOT PROVEN | with little data a real edge often fails too | means "not known yet", never "no edge" |
| Check "against holding" | compares with an equal-weight hold of the assets passed in | momentum, size or carry exposure can still pass as skill: test with `alpha_beta` in quant-factor-risk |
| `trade_events` | trades that do not overlap in time count as independent | p too small when many trades share one market mood |
| Check "number of tries" | the count somebody states | too kind whenever abandoned variants are forgotten |
| Not covered at all | bull, bear, calm and wild markets apart, other rebalance days, other markets, a crash with everything falling together, fading edge | say these were not tested |
| Cut-offs (the certainty chosen, twice the cost) | a line drawn by people | p = 0.049 and p = 0.051 are the same evidence |
