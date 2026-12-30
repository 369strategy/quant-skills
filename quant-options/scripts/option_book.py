"""Positions in options: payoff, odds, Greeks, stress grid, why the P&L moved, and whether implied
volatility was worth its price.

A position is a list of legs, each a dict: kind 'call', 'put' or 'spot'; qty (minus = short, contract
size included); price paid or received per unit; for options K, T in years and vol."""
import numpy as np
import pandas as pd
from scipy import stats

from options import black_scholes


def _payoff(legs, x):
    x = np.asarray(x, float)
    f = {"call": lambda l: np.maximum(x - l["K"], 0), "put": lambda l: np.maximum(l["K"] - x, 0), "spot": lambda l: x}
    return sum(l["qty"] * (f[l["kind"]](l) - l["price"]) for l in legs)


def strategy(legs, S=None, sigma=None, mu=0.0, fees=0.0, p_above=None):
    """Held to expiry: cost, worst and best case, breakevens. With S and sigma (YOUR volatility
    forecast for the period, not the implied one) also the odds of a profit and the expected P&L;
    p_above=lambda K: prob_above(sm, K) uses the market's smile for the odds instead. Interest on
    the premium is ignored. One expiry only: for calendars use scenarios()."""
    T = {l["T"] for l in legs if l["kind"] != "spot"}
    if len(T) != 1:
        raise ValueError("legs must share one expiry: use scenarios() for calendars and diagonals")
    T = T.pop()
    knots = np.array(sorted({0.0} | {float(l["K"]) for l in legs if l["kind"] != "spot"}))
    pnl = lambda x: _payoff(legs, x) - fees
    v, slope = pnl(knots), sum(l["qty"] for l in legs if l["kind"] != "put")
    be = [a - y0 * (b - a) / (y1 - y0) for a, b, y0, y1 in zip(knots, knots[1:], v, v[1:]) if y0 * y1 < 0] + list(knots[v == 0])
    if abs(slope) > 1e-12 and v[-1] * slope < 0:
        be.append(knots[-1] - v[-1] / slope)
    be = sorted({round(float(x), 10) for x in be if x > 0})
    out = {"cost": float(sum(l["qty"] * l["price"] for l in legs) + fees), "max_profit": np.inf if slope > 1e-12 else float(v.max()),
           "max_loss": -np.inf if slope < -1e-12 else float(v.min()), "breakevens": be}
    if sigma is not None:
        F, sT = S * np.exp(mu * T), sigma * np.sqrt(T)
        p_above = p_above or (lambda K: stats.norm.cdf((np.log(F / K) - sT ** 2 / 2) / sT))
        out["expected_pnl"] = float(sum(l["qty"] * ((F if l["kind"] == "spot" else black_scholes(F, l["K"], T, sigma, kind=l["kind"])["price"]) - l["price"]) for l in legs) - fees)
    if p_above is not None:
        e = [0.0] + be + [np.inf]
        P = [1.0] + [float(p_above(x)) for x in be] + [0.0]
        mid = [(a + b) / 2 if np.isfinite(b) else 2 * a + 2 * knots[-1] + 1 for a, b in zip(e, e[1:])]
        out["prob_profit"] = float(sum(p - q for p, q, m in zip(P, P[1:], mid) if pnl(m) > 0))
    return out


def _value(legs, S, dvol=0.0, days=0.0, r=0.0, q=0.0):
    tot = 0.0
    for l in legs:
        if l["kind"] == "spot":
            tot = tot + l["qty"] * S
        else:
            tot = tot + l["qty"] * black_scholes(S, l["K"], max(l["T"] - days / 365, 0.0), np.maximum(l["vol"] + dvol, 0.01), r, q, l["kind"])["price"]
    return tot


def book_greeks(legs, S, r=0.0, q=0.0):
    """Per leg and in total: delta in units, gamma as delta change for a 1% move, vega per vol
    point, theta per day. gamma_1pct_pnl: P&L from gamma alone in a 1% move."""
    rows = []
    for l in legs:
        if l["kind"] == "spot":
            rows.append(("spot", np.nan, np.nan, l["qty"], 0.0, 0.0, 0.0, 0.0))
            continue
        g = black_scholes(S, l["K"], l["T"], l["vol"], r, q, l["kind"])
        rows.append((l["kind"], l["K"], l["T"], *(float(l["qty"] * x) for x in (g["delta"], g["gamma"] * S / 100, g["gamma"] * (S / 100) ** 2 / 2, g["vega"] / 100, g["theta"] / 365))))
    d = pd.DataFrame(rows, columns=["kind", "K", "T", "delta", "gamma_1pct", "gamma_1pct_pnl", "vega_point", "theta_day"])
    return {"legs": d, "total": d.iloc[:, 3:].sum().to_dict()}


def scenarios(legs, S, moves=(-.3, -.2, -.1, -.05, 0, .05, .1, .2, .3), vol_moves=(-.1, 0, .1, .3), days=0.0, r=0.0, q=0.0):
    """P&L from today's model value when the price jumps AND vol changes (rows: price move, columns:
    vol change in absolute terms, .1 = 10 points) after `days`. Look at the corner that hurts: price
    down with vol up for short puts. All strikes and expiries get the same vol change."""
    base = _value(legs, S, 0.0, 0.0, r, q)
    g = pd.DataFrame({v: [float(_value(legs, S * (1 + m), v, days, r, q) - base) for m in moves] for v in vol_moves}, index=list(moves))
    g.index.name, g.columns.name = "price", "vol"
    return g


def explain_pnl(leg, S0, S1, vol0, vol1, days, r=0.0, q=0.0):
    """Why did an option's value change? Splits it into delta, gamma, theta, vega, vanna and volga;
    parts plus unexplained add up exactly. A large unexplained part means a jump or too long a step:
    split the period."""
    k, K, T, h = leg["kind"], leg["K"], leg["T"], days / 365
    a, b = black_scholes(S0, K, T, vol0, r, q, k), black_scholes(S1, K, max(T - h, 0.0), vol1, r, q, k)
    ds, dv = S1 - S0, vol1 - vol0
    p = {"delta": a["delta"] * ds, "gamma": a["gamma"] * ds ** 2 / 2, "theta": a["theta"] * h, "vega": a["vega"] * dv, "vanna": a["vanna"] * ds * dv, "volga": a["volga"] * dv ** 2 / 2}
    tot = b["price"] - a["price"]
    p["unexplained"] = tot - sum(p.values())
    return {x: float(l * leg["qty"]) for x, l in {**p, "total": tot}.items()}


def vol_cone(returns, periods_per_year, windows=(5, 10, 21, 63, 126)):
    """Range of realised vol seen for each window length, and where it is now. Compare an implied vol
    with the row of the SAME length. Windows overlap, so the extremes rest on few separate periods."""
    r2, rows = pd.Series(returns).dropna() ** 2, []
    for w in windows:
        v = np.sqrt(r2.rolling(w).mean() * periods_per_year).dropna()
        if len(v):
            rows.append((w, *v.quantile([0, .1, .5, .9, 1]), v.iloc[-1], (v < v.iloc[-1]).mean(), len(r2) // w))
    return pd.DataFrame(rows, columns=["window", "min", "p10", "median", "p90", "max", "now", "now_rank", "separate_periods"]).set_index("window")


def vol_premium(implied, returns, horizon, periods_per_year):
    """Was implied vol dearer than what followed? implied: at-the-money vol quoted at the END of each
    date for `horizon` periods; returns: same dates. Compares implied variance with realised variance
    over the next `horizon` periods; test on non-overlapping periods. A positive average with a few
    huge losses is the normal shape: read `worst` next to `mean_premium`. p is a bootstrap-t; with fat
    tails it still gives 6-10% false alarms at 5%, so ask for 0.01. Before costs."""
    r = pd.Series(returns)
    rv = (r ** 2).rolling(horizon).mean().shift(-horizon) * periods_per_year
    d = pd.DataFrame({"iv": pd.Series(implied), "rv": rv}).reindex(r.index).dropna()
    x = d["iv"] ** 2 - d["rv"]
    s = x.iloc[::horizon]
    if len(s) < 3:
        raise ValueError("fewer than 3 separate periods: nothing can be said")
    s, rng = s.to_numpy(float), np.random.default_rng(0)
    tstat = lambda v: v.mean(-1) / (v.std(-1, ddof=1) / np.sqrt(v.shape[-1]))
    tb = tstat(s[rng.integers(0, len(s), (4999, len(s)))] - s.mean())
    p = min(1.0, 2 * min(1 + (tb <= tstat(s)).sum(), 1 + (tb >= tstat(s)).sum()) / 5000)
    return {"mean_implied": float(d["iv"].mean()), "mean_realised": float(np.sqrt(d["rv"]).mean()), "mean_premium": float(x.mean()), "worst": float(x.min()),
            "share_positive": float((x > 0).mean()), "p": float(p), "separate_periods": len(s), "enough_data": len(s) >= 30}
