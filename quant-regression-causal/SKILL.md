---
name: quant-regression-causal
description: "Regression and causal inference: multifactor regression with correct standard errors, joint F-tests, tests for heteroskedasticity, autocorrelation, collinearity and spurious regression, endogeneity and instrumental variables, difference-in-differences, event studies, Granger tests. Use when regressing returns or any outcome on variables, asking whether X causes Y, or measuring the effect of a listing, unlock, fee change or announcement."
---

# Regression and cause

```python
import os, sys, numpy as np
np.set_printoptions(legacy="1.25")                    # plain numbers when printing results
sys.path.insert(0, os.path.expanduser("~/.claude/skills/quant-regression-causal/scripts"))
import econ as ec
```

**Certainty: always ask.** Before any test, range or verdict, ask the user how sure it must be: one level or several (90%, 95%, 99%, any number). Pass their levels on and report each: `~/.claude/skills/quant-review/references/certainty.md`.

## Regression

```python
ec.diagnose(y, X, ordered=True)["notes"]       # says what is wrong and what to do
ec.regress(y, X, se="hac")                     # time series; "hc3" separate rows; "cluster" with clusters=
ec.joint_test(y, X, ["momentum", "carry"], se="hac")   # F-test: do these matter together? omit names for all
```

| Problem | Harm | Fix |
|---|---|---|
| Heteroskedasticity | wrong errors, fine coefficients | `se="hc3"` |
| Autocorrelation | wrong errors, usually far too small | `se="hac"` |
| Rows sharing a date or asset | errors far too small | `se="cluster"` |
| Two trending levels | spurious: large t from nothing | use changes, or test cointegration |
| Collinear X | coefficients swing, fit is fine | `joint_test` on the group; do not read them singly |
| Omitted cause, reverse cause, noisy X | **coefficient itself wrong** | no error type fixes it: see below |

In-sample R-squared is not predictive power: test that in quant-forecasting.

## Does X cause Y?

Say in one sentence why X varies. If the answer is "because of things that also move Y", plain regression does not answer the question.

| What you have | Call | Rests on |
|---|---|---|
| Change hits some, not others, on ONE date | `ec.diff_in_diff(df, "y", "unit", "time", "treated", event_time)` | same trend without the change |
| Many dated events | `ec.event_study(returns, market, events, window=(0, 5))` | date not chosen because of the price |
| Something that shifts X and touches Y only through X | `ec.iv_2sls(y, x, instruments)` | an argument, never a test |
| Only past values | `ec.granger(y, x)` | nothing causal: it is prediction |

- IV: `first_stage_f` under 10 means use `ar_ci` and ignore the point estimate.
- Difference-in-differences: small `pretrend_p` kills it; a large one does not prove it.
- Units treated at different dates: do not use the two-way version here. Compare each cohort with units not yet treated.
- Event studies: include events that were announced and then cancelled, and assets later delisted. Look at `car_path` before day 0: a run-up means it leaked, or that the date was picked because of the move. For a tradable claim start the window after the news was public.
- Never control for something X itself causes: it removes the effect you want, or invents one.

## Report

Estimate, interval, the one assumption it hangs on, and what would break it. Write "is associated with" unless the design earns "causes".

## Limits: warn about these

End every answer that gives a result with **Limits**: the one to three rows below that matter most for this data, in plain words, saying which way the result would be wrong. When the data clearly breaks a row, say so before the result, not after it. Leave out rows that do not apply.

| Method | Assumes or ignores | So the result |
|---|---|---|
| `regress`, `diagnose` | linear effect, no missing cause, X measured well | robust errors fix the interval, never a wrong coefficient |
| `joint_test` | the same | says the group matters, not which one, nor that it predicts |
| `iv_2sls` | the instrument moves Y only through X | cannot be tested; if false, worse than plain regression |
| `diff_in_diff` | both groups would have moved in parallel; no spill-over | crypto and stocks spill over easily; few units give unreliable errors |
| `event_study` | date not chosen because of the price; market model still valid | too strong when dates leaked or events cluster; not tradable if the window starts before the news |
| `granger` | both series respond to nothing else first; stationary | prediction, not cause; a faster data feed looks like a leader |
