---
name: quant-scenarios
description: "Scenario, stress and sensitivity analysis: what a crash does to a portfolio, replay of past crashes on today's positions, reverse stress tests, liquidation price and liquidation risk of leveraged perps, funding spikes, margin, best/normal/worst cases, tornado ranking of the inputs that matter, two-way tables and break-even values. Use for 'what if', 'worst case', 'how much can I lose', 'will I get liquidated', 'what leverage is safe', stress tests, or how much a result depends on its assumptions."
---

# What if?

A backtest shows what happened once. This shows what the same positions do when something else happens, and which assumption the result hangs on.

```python
import os, sys, numpy as np
np.set_printoptions(legacy="1.25")                    # plain numbers when printing results
sys.path.insert(0, os.path.expanduser("~/.claude/skills/quant-scenarios/scripts"))
import scenarios as sc
```

**Certainty: always ask.** Before any test, range or verdict, ask the user how sure it must be: one level or several (90%, 95%, 99%, any number). Pass their levels on and report each: `~/.claude/skills/quant-review/references/certainty.md`.

## Ask first

In ONE message, only what is not known yet: positions in dollars (shorts negative), account equity, and for perps leverage, cross or isolated margin, the exchange (its maintenance margin table) and how long positions are held. Ask what loss would be unbearable: that is the number for the reverse test. Never read keys or log in to look positions up; ask for an export.

## Which tool

| Question | Call |
|---|---|
| What does a crash do to my book? | `sc.crash_cases(positions, returns, move=-0.3, equity=equity)` |
| Past crashes on today's positions | `sc.replay(positions, returns, days=(1, 5, 20), equity=equity)` |
| A scenario of my own | `sc.stress(positions, {"alts halve": {"BTC": -0.25, "SOL": -0.5}}, equity=equity)` |
| What would it take to lose this much? | `sc.reverse_stress(positions, loss, returns, days=5)` |
| Where am I liquidated? | `sc.liquidation_price(entry, side, leverage=5, maintenance=0.005)`, whole account: `sc.liquidation_move(positions, equity)` |
| Perp account in a crash, with funding | `sc.margin_stress(positions, equity, moves, maintenance=0.01, funding=0.003)` |
| Which leverage survives? | `sc.liquidation_chance(returns, side, leverages=[2, 3, 5, 10], periods=720, worst=lows)` |
| Which input matters most? | `sc.tornado(run_fn, base, ranges)` |
| Two inputs together | `sc.two_way(run_fn, base, cost_bps=[2, 5, 10], delay=[1, 2, 3])` |
| When is the profit gone? | `sc.break_even(run_fn, base, "cost_bps", 0, 50)` |
| Best, normal, worst | `sc.cases(run_fn, base, {"worst": {"cost_bps": 12, "delay": 2}, "best": {"cost_bps": 3}})` |
| Options book | `scenarios` in quant-options |

`run_fn` takes a dict of inputs and returns one number, higher is better: the same function `sensitivity` in quant-backtest-validation uses for strategy settings.

## Stress test, in order

1. `replay`: the worst that is in the data. Then look at which crashes are NOT in it: history from 2023 on has no covid, LUNA or FTX. Take those sizes from `references/crash-library.md`.
2. `crash_cases`: all four rows. A long/short book looks safe in "all together", so its real test is "hedge fails" and "squeeze". A short in a small or meme coin also needs the rally sizes from `references/crash-library.md`: DOGE has doubled in a day since 2022.
3. `reverse_stress` with the unbearable loss. Has something like it been seen? Then it is a plan, not a theory.
4. Perps: `liquidation_move`, then `margin_stress` with the crash rows. A position liquidated at the low does not take part in the rebound, so an average return hides this.
5. Say what the user could change, with numbers: size, leverage, margin put aside. Changing it is their decision.

```python
base_moves = {"market -30%": -0.3, "10 Oct 2025, one day": {"BTC": -0.16, "ETH": -0.22, "DOGE": -0.62}}
sc.margin_stress({"BTC": 20000, "ETH": 10000, "DOGE": -5000}, 10000, base_moves, maintenance=0.01, funding=0.001)
```

## Liquidation risk

- Feed hourly bars or finer with `worst` = low divided by the previous close, minus 1 (long), or high divided by the previous close, minus 1 (short). With daily closes the chance comes out far too low.
- Checked on real hourly BTC and ETH, 2020 to 2026: over 30 days the tool gives a long BTC position a 1% chance at 2x, 6% at 3x, 21% at 5x and 49% at 10x; counted in the history it was 1%, 6%, 19% and 45%.
- Use years of history. A few months hold only a few separate stretches, whatever the number of bars.
- The history decides. A calm year says nothing about a crash: add `jumps`, and show the result with and without.
- Maintenance margin rises with size and differs per coin. Read it from the exchange's table; say so if it is assumed.
- Forced closing costs extra: a liquidation fee, a bad price, sometimes auto-deleveraging of the winning leg of a hedge.

## Sensitivity

- Give each input the range it can realistically have: costs from typical to bad (quant-microstructure), delay from median to p99, edge from the lower to the upper end of its confidence interval. Equal percentages for everything give a meaningless ranking.
- The edge itself belongs in the table. It is nearly always the most uncertain input.
- `all_bad` is the number to show next to the headline. If it is negative, say which one or two inputs do it.
- Ends only: if the result could peak in the middle, use `two_way` with several values.
- Do not use these tables to pick better settings. That is tuning, and counts as more tries.

## In the report

One small table: the worst replayed crash, a 30% market fall, hedge failing, the liquidation level, and the two inputs that matter most. State which numbers come from data and which were chosen.

## Limits: warn about these

End every answer that gives a result with **Limits**: the one to three rows below that matter most for this data, in plain words, saying which way the result would be wrong. When the data clearly breaks a row, say so before the result, not after it. Leave out rows that do not apply.

| Method | Assumes or ignores | So the result |
|---|---|---|
| `stress` | the moves you typed in; positions cannot be changed on the way down; no costs of getting out | a what-if, not a forecast; too kind when the exit is expensive |
| `crash_cases` | links measured in normal times, one common shock; default market is the average of the assets given | single coins can move far more than their volatility suggests, up as well as down |
| `replay` | only crashes inside the data; size unchanged throughout; new assets filled in by beta | misses the next kind of crash; young assets look safer than they are |
| `reverse_stress` | returns behave like a normal distribution around stable links | the most plausible path in calm times; "sigmas" makes crashes look far rarer than they are |
| `liquidation_price`, `liquidation_move` | one maintenance rate, mark price equals the price used, no funding, no fee | the real level is reached sooner: funding, fees and higher tiers eat margin |
| `margin_stress` | everything moves at once and is valued at the mark price; one shared margin | a thin book or a wrong oracle price can liquidate earlier; isolated positions behave differently |
| `liquidation_chance` | the future is a reshuffle of this history without trend; fixed size, no margin added, funding constant | too low when the history is calm or bars are coarse. Chances under 5% can be off by 2-3 times even with years of data; `sim_error` covers only the simulation |
| `tornado` | one input at a time, only the two ends you chose | the ranking is as good as the ranges; misses inputs that matter only together |
| `two_way` | the other inputs stay at base | picking the best cell is tuning |
| `break_even` | smooth between the steps, others at base | the margin of safety looks larger than it is when several inputs worsen together |
| `cases` | the cases and their chances are opinions | the expected value is no better than those chances |
