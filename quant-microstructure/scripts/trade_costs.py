"""What does trading really cost? Spread and slippage from recorded order books, quotes or own fills.

All costs are in basis points (0.01%) of the mid price, ONE WAY. Slippage is measured from the mid, so
it already contains half the spread: never add the spread on top."""
import json

import warnings

import numpy as np
import pandas as pd
from scipy import stats


def load_books(path, sym=None):
    """Snapshots written by record_book.py. Broken last lines (recorder killed) are skipped."""
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                b = json.loads(line)
            except ValueError:
                continue
            if sym is None or b["sym"] == sym:
                out.append(b)
    return out


def quotes(books):
    """Best bid and ask per snapshot. One market at a time; empty sides are dropped."""
    if len({(b.get("source"), b.get("sym")) for b in books}) > 1:
        raise ValueError("several markets in one list: pass sym= to load_books")
    return pd.DataFrame([(b["ts"], b["bids"][0][0], b["asks"][0][0]) for b in books if b["bids"] and b["asks"]], columns=["ts", "bid", "ask"])


def _wq(x, w, q):
    o = np.argsort(x)
    return float(np.interp(q, (np.cumsum(w[o]) - w[o] / 2) / w.sum(), x[o]))


def spread_stats(ts, bid, ask, max_gap=60.0):
    """Quoted spread, FULL width in bp, weighted by how long each quote stood (at most max_gap
    seconds). ts in seconds. median: a normal moment; average: what a strategy pays over time, higher
    because of the wide moments; p90: a bad one. by_hour in UTC. covered_hours counts recorded time;
    hours_of_day under 24 or no weekend means the sample misses the times that are usually worst."""
    d = pd.DataFrame({"ts": np.asarray(ts, float), "b": np.asarray(bid, float), "a": np.asarray(ask, float)}).sort_values("ts")
    crossed = float((d.a < d.b).mean())
    d = d[(d.b > 0) & (d.a >= d.b)]
    if len(d) < 2:
        raise ValueError("need at least two usable quotes")
    gap = np.diff(d.ts.to_numpy())
    w = np.clip(np.append(gap, np.median(gap)), 0, max_gap)
    w = w if w.sum() > 0 else np.ones(len(d))
    s = ((d.a - d.b) / ((d.a + d.b) / 2) * 1e4).to_numpy()
    when = pd.to_datetime(d.ts.to_numpy(), unit="s", utc=True)
    h = pd.DataFrame({"h": when.hour, "sw": s * w, "w": w}).groupby("h").sum()
    q = lambda p: _wq(s, w, p)
    return {"median": q(.5), "average": float((s * w).sum() / w.sum()), "p90": q(.9), "p99": q(.99), "samples": len(d), "covered_hours": float(w.sum() / 3600),
            "hours_of_day": int(when.hour.nunique()), "weekend": bool((when.dayofweek >= 5).any()), "crossed_share": crossed, "by_hour": (h.sw / h.w).rename("average_bp")}


def book_slippage(bids, asks, side, size):
    """Cost in bp against the mid of a market order for `size` in quote currency (dollars), eating
    the visible levels. side +1 buy, -1 sell. NaN: the visible book is too thin for it."""
    lv = np.asarray(asks if side > 0 else bids, float)
    mid = (bids[0][0] + asks[0][0]) / 2
    units = size / mid
    if lv[:, 1].sum() < units:
        return np.nan
    take = np.minimum(lv[:, 1], np.maximum(units - np.append(0, np.cumsum(lv[:, 1])[:-1]), 0))
    return float(side * ((take * lv[:, 0]).sum() / units - mid) / mid * 1e4)


def slippage_table(books, sizes):
    """Median, average and p90 cost per order size over all snapshots, buys and sells together.
    too_thin: share of the time the visible book could not fill it. When that is above 0 the averages
    leave out the worst moments and are too low."""
    ok = [b for b in books if b["bids"] and b["asks"] and b["asks"][0][0] >= b["bids"][0][0]]
    rows = []
    for z in sizes:
        x = np.array([book_slippage(b["bids"], b["asks"], s, z) for b in ok for s in (1, -1)])
        g = x[np.isfinite(x)]
        rows.append((z, *((np.median(g), g.mean(), np.quantile(g, .9)) if len(g) else (np.nan,) * 3), 1 - len(g) / max(len(x), 1)))
    return pd.DataFrame(rows, columns=["size", "median", "average", "p90", "too_thin"]).set_index("size")


def cost_per_side(books, size, fee_bp):
    """All-in one-way cost of a market order: fee plus slippage. Use `average` as cost_bps in a
    backtest and `bad` as the stress case; `typical` (median) is too kind. notes: what the recording
    does not cover. No market impact beyond the visible book, no delay."""
    s, q = slippage_table(books, [size]).iloc[0], quotes(books)
    sp, notes = spread_stats(q.ts, q.bid, q.ask), []
    if s.too_thin > 0:
        notes.append(f"recorded levels too thin for this size {s.too_thin:.0%} of the time, so real cost is higher: record with more --depth if the venue has it, or split the order")
    if sp["hours_of_day"] < 24:
        notes.append(f"only {sp['hours_of_day']} of 24 hours of the day recorded")
    if not sp["weekend"]:
        notes.append("no weekend recorded")
    if sp["covered_hours"] < 24:
        notes.append(f"{sp['covered_hours']:.1f} hours recorded: a first estimate, not a measurement")
    return {"typical": float(s["median"] + fee_bp), "average": float(s["average"] + fee_bp), "bad": float(s["p90"] + fee_bp), "fee": fee_bp,
            "spread_median": sp["median"], "spread_average": sp["average"], "notes": notes}


def cost_range(books, size, fee_bp, conf=(0.95,), block=3600.0):
    """How sure is the AVERAGE cost? One row per level of certainty the user asked for. Snapshots within
    `block` seconds count as one observation, because wide and narrow spells last. low/high are nan with
    fewer than 6 blocks: record longer, more snapshots per minute do not help. hours_for_10pct: recording
    time after which the range would be about +-10% of the slippage."""
    ok = [b for b in books if b["bids"] and b["asks"] and b["asks"][0][0] >= b["bids"][0][0]]
    x = np.array([np.mean([book_slippage(b["bids"], b["asks"], s, size) for s in (1, -1)]) for b in ok])
    d = pd.DataFrame({"x": x, "b": [b["ts"] // block for b in ok]}).dropna()
    if d.empty:
        raise ValueError("no snapshot is deep enough for this size")
    g = d.groupby("b").x.agg(["sum", "size"])
    k, m = len(g), float(d.x.mean())
    se = float(np.sqrt(k / (k - 1) * ((g["sum"] - m * g["size"]) ** 2).sum()) / len(d)) if k > 1 else np.nan
    if k < 6:
        warnings.warn(f"only {k} separate {block / 3600:g}-hour blocks recorded: no range at any certainty before 6. Record in at least 6 different hours, better a full day", stacklevel=2)
    rows = []
    for c in np.atleast_1d(conf):
        h = stats.t.ppf(.5 + c / 2, k - 1) * se if k >= 6 else np.nan
        rows.append((c, m + fee_bp, m + fee_bp - h, m + fee_bp + h, k, k * block / 3600 * (h / (.1 * m)) ** 2 if m > 0 else np.nan))
    return pd.DataFrame(rows, columns=["certainty", "average", "low", "high", "blocks", "hours_for_10pct"]).set_index("certainty")


def cost_from_fills(price, side, mid, size, fee=0.0):
    """What the user's OWN fills cost, the best evidence there is. mid: the mid when the order was
    DECIDED, not when it filled. side +1 buy, -1 sell; size in units; fee in money per fill. Weighted by
    dollars. Negative slippage: better than mid, as maker fills are; it leaves out orders that missed."""
    p, s, m, z = (np.asarray(v, float) for v in (price, side, mid, size))
    usd, fee = np.abs(z) * m, np.broadcast_to(np.asarray(fee, float), p.shape)
    sl = s * (p - m) / m * 1e4
    avg = float((sl * usd).sum() / usd.sum())
    f = float(fee.sum() / usd.sum() * 1e4)
    return {"slippage_average": avg, "slippage_median": _wq(sl, usd, .5), "slippage_p90": _wq(sl, usd, .9), "fee": f, "all_in_average": avg + f, "fills": len(p)}
