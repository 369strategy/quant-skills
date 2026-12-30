"""What does being late cost? Times in seconds, results in basis points (0.01%) or milliseconds.

Needs quotes that change faster than the delay: record_quotes.py, not snapshots."""
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from micro import _sec, asof


def _fresh(t, delays):
    gap = float(np.median(np.diff(np.unique(t))))
    if gap > min(d for d in delays if d > 0):
        warnings.warn(f"quotes change every {gap:.2g} s (median), slower than the shortest delay: if the feed is that slow, its cost comes out too low. Use record_quotes.py", stacklevel=3)


def delay_cost(quote_time, mid, decided, side, delays=(0.05, 0.1, 0.25, 0.5, 1, 2, 5), max_age=60, block=300, conf=0.95):
    """How far the price runs away between decision and arrival, per order. decided: time of each
    signal; side +1 buy, -1 sell. cost_bp > 0: being late costs that much, ON TOP of fee and slippage;
    around 0: the signal is not urgent. low/high: range at the certainty `conf`, orders within `block` seconds count as
    one event. blocks under 20: too few to say."""
    t, m, d, s = _sec(quote_time), np.asarray(mid, float), _sec(decided), np.asarray(side, float)
    _fresh(t, delays)
    start, last, rows = asof(t, m, d, max_age=max_age), t.max(), []
    for h in delays:
        end = np.where(d + h <= last, asof(t, m, d + h, max_age=max_age), np.nan)
        x = s * (end - start) / start * 1e4
        ok = np.isfinite(x)
        g = pd.DataFrame({"x": x[ok], "b": np.floor(d[ok] / block)}).groupby("b").x.agg(["sum", "size"])
        n, k = int(ok.sum()), len(g)
        c = g["sum"].sum() / n if n else np.nan
        se = np.sqrt(k / (k - 1) * ((g["sum"] - c * g["size"]) ** 2).sum()) / n if k > 1 else np.nan
        q = stats.t.ppf(.5 + conf / 2, k - 1) * se if k > 1 else np.nan
        rows.append((h, c, c - q, c + q, np.median(x[ok]) if n else np.nan, np.quantile(x[ok], .9) if n else np.nan, n, k))
    return pd.DataFrame(rows, columns=["delay", "cost_bp", "low", "high", "median", "p90", "orders", "blocks"]).set_index("delay")


def delay_budget(cost_table, edge_bp):
    """Longest delay in seconds at which the edge survives, after fees and slippage. inf: it survives
    every delay measured. 0: gone at once. Straight lines between the measured delays."""
    d, c = np.append(0, cost_table.index.to_numpy(float)), np.append(0, cost_table.cost_bp.to_numpy(float))
    if edge_bp <= 0:
        return 0.0
    over = np.flatnonzero(c >= edge_bp)
    if not len(over):
        return np.inf
    i = over[0]
    return float(d[i - 1] + (edge_bp - c[i - 1]) / (c[i] - c[i - 1]) * (d[i] - d[i - 1]))


def stale_quote_risk(quote_time, bid, ask, delays=(0.05, 0.1, 0.25, 0.5, 1), max_age=60, samples=20000):
    """For a maker resting at the best price: how often does the mid jump past your quote before a
    cancel could arrive? share: of moments; loss_bp: average loss on those, before fees, if hit;
    move_bp / move_p99: how far the price moves in that time at all. Average over both sides."""
    t, b, a = _sec(quote_time), np.asarray(bid, float), np.asarray(ask, float)
    _fresh(t, delays)
    at, rows = np.linspace(t[0], t[-1] - max(delays), samples), []
    b0, a0 = asof(t, b, at, max_age=max_age), asof(t, a, at, max_age=max_age)
    m0 = (a0 + b0) / 2
    for h in delays:
        m = asof(t, (a + b) / 2, at + h, max_age=max_age)
        ok = np.isfinite(m) & np.isfinite(m0)
        loss = np.concatenate([(b0 - m)[ok], (m - a0)[ok]]) / np.tile(m0[ok], 2) * 1e4
        move = np.abs(m - m0)[ok] / m0[ok] * 1e4
        hit = loss > 1e-9
        rows.append((h, hit.mean(), loss[hit].mean() if hit.any() else 0.0, move.mean(), np.quantile(move, .99)))
    return pd.DataFrame(rows, columns=["delay", "share", "loss_bp", "move_bp", "move_p99"]).set_index("delay")


def order_latency(**stages):
    """From the bot's own log: the times each order passed each stage, in order, for example
    order_latency(quote=q, decided=d, sent=s, acknowledged=a, filled=f). Milliseconds per step and in
    total. NaN where an order never got there. Negative values: two clocks were mixed."""
    x = pd.DataFrame({k: _sec(v) for k, v in stages.items()})
    if x.shape[1] < 2:
        raise ValueError("give at least two stages")
    c = list(x)
    steps = {f"{p} to {q}": (x[q] - x[p]) * 1e3 for p, q in zip(c, c[1:])}
    if len(c) > 2:
        steps[f"total: {c[0]} to {c[-1]}"] = (x[c[-1]] - x[c[0]]) * 1e3
    rows = {k: (v.notna().sum(), v.median(), v.mean(), v.quantile(.9), v.quantile(.99), v.max(), (v < 0).mean()) for k, v in steps.items()}
    return pd.DataFrame(rows, index=["orders", "median", "average", "p90", "p99", "max", "negative"]).T
