# quant-skills

15 skills for [Claude Code](https://claude.com/claude-code) that make it run proper statistical tests and bias checks on trading strategies, backtests and market data.

They contain no trading signals, read no keys and place no orders.

## Install

You need Claude Code and Python 3 (built and tested on 3.14, Windows).

```
git clone https://github.com/369strategy/quant-skills.git
cd quant-skills
python -m pip install -r requirements.txt
python tests/install.py
```

The last command copies the skills to `~/.claude/skills`. It replaces folders there with the same `quant-*` names and touches nothing else. Start a new Claude Code session afterwards.

## Use

Ask normally ("analyse this backtest", "is this edge real or luck?"), or type `/quant-review` to be sure the checks run.

It asks first: which exchange, broker or data feed you use, your fees, median and average spread, order size and latency, and how sure the result should be (one level or several, such as 90% and 99%). If the source has no history, it offers to build a recorder for it, at the frequency you want. No exchange is built in, and no keys are needed.

It can check more if you give it: trades or returns, prices and positions, real trading costs, how many versions you tried, and the historical list of assets including delisted ones. Whatever it could not check is listed as NOT RUN.

## Skills

| Skill | What it does |
|---|---|
| `quant-review` | Start here. Runs every test and bias check the data allows, and picks the other skills |
| `quant-stat-tests` | Real or luck: t-tests, ANOVA, F, chi-square, permutation, Sharpe, bootstrap, many tests at once |
| `quant-backtest-validation` | Look-ahead, survivorship, costs, overfitting, robustness |
| `quant-timeseries-pairs` | Stationarity, cointegration, half-life, GARCH forecasts, breaks and regimes |
| `quant-factor-risk` | Signal tests, alpha and beta, Barra-style risk, portfolio weights |
| `quant-regression-causal` | Multifactor regression, endogeneity, event studies |
| `quant-forecasting` | SARIMAX, Brier score, calibration, model against market odds |
| `quant-distributions-tails` | Distribution fitting, mixtures, extreme values |
| `quant-stochastic-models` | Brownian motion, Poisson, Hawkes, Markov, stochastic control |
| `quant-options` | Black-Scholes, American, touch and barrier options, smiles, Heston and jumps, strategies, stress grids, volatility premium |
| `quant-scenarios` | What if: crashes, past-crash replay, liquidation risk, best/normal/worst cases, which input matters most |
| `quant-bet-sizing` | Kelly and safer versions, drawdown |
| `quant-microstructure` | Spreads, markouts, order flow, Kyle, Glosten-Milgrom, Roll |
| `quant-market-making` | Avellaneda-Stoikov, Almgren-Chriss, Obizhaeva-Wang, new-venue checklist |
| `quant-paper-trading` | Paper-trading engine, replay, daily report |

## Limits

- Tested mostly on simulated data and published examples. Several skills have not been used on real data yet. There may be bugs.
- "Holds" means no flaw was found in the data given. It says nothing about the future, or whether orders would really have filled.
- Research tools, not financial advice.

## Tests

```
python -m pip install pytest pyyaml
python tests/run_all.py
```
