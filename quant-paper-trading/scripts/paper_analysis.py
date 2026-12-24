"""Judge a running paper test: feed health, live vs replay, live vs backtest, and when a result
may be called a result."""
import numpy as np
import pandas as pd
from scipy import stats


def check_events(events):
    """Look at a recording before replaying it: order, crossed quotes, empty trades, and trades
    bigger than the displayed size. Many of the last (over ~10%) = hidden size or missing book
    updates, so real queues are longer than any simulation from this feed assumes."""
    c, book, last = {"events": 0, "out_of_order": 0, "crossed_quotes": 0, "empty_trades": 0, "trades": 0, "larger_than_displayed": 0}, {}, -np.inf
    times = {}
    for e in events:
        c["events"] += 1
        c["out_of_order"] += e["ts"] < last
        last = max(last, e["ts"])
        if e["type"] == "quote":
            c["crossed_quotes"] += not 0 < e["bid"] < e["ask"]
            book[e["sym"]] = e
            times.setdefault(e["sym"], []).append(e["ts"])
        elif e["type"] == "trade":
            c["trades"] += 1
            c["empty_trades"] += e["qty"] <= 0
            b = book.get(e["sym"])
            c["larger_than_displayed"] += bool(b and e["qty"] > (b["asz"] if e["side"] > 0 else b["bsz"]))
    c["share_larger_than_displayed"] = c["larger_than_displayed"] / max(c["trades"], 1)
    c["quotes"] = {s: feed_health(t) for s, t in times.items() if len(t) > 1 and (np.diff(t) >= 0).all()}
    return c


def feed_health(recv, exchange_ts=None, seq=None, stale_after=None):
    """First thing to look at. recv: receive times in seconds. exchange_ts gives latency (a negative
    minimum = clocks disagree, only changes are meaningful). seq: gaps = missed messages.
    stale_after: default suggested_max_age = 3 x the 99% gap, because a feed that publishes only on
    change is normally silent for a while. longest_gaps: (start, seconds).
    feed_type 'timer': messages come at a fixed pace of seconds, so the price is up to one gap old
    however quiet the feed looks. Do not quote, fill or measure spreads on it: use the best
    bid/offer channel."""
    r = np.asarray(recv, float)
    g = np.diff(r)
    if len(r) < 2 or (g < 0).any():
        raise ValueError("need 2+ receive times in order")
    span = r[-1] - r[0]
    q10, q50, q90, q99 = np.quantile(g, [.1, .5, .9, .99])
    timer = bool(len(g) >= 30 and q50 > 1 and q10 > .6 * q50 and q90 < 1.5 * q50)
    sug = float((1.5 if timer else 3) * q99)
    stale_after = sug if stale_after is None else stale_after
    big = np.argsort(-g)[:5]
    out = {"messages": len(r), "per_second": len(r) / span, "gap_p50": np.median(g), "gap_p99": np.quantile(g, .99), "gap_max": g.max(),
           "stale_share_of_time": np.maximum(g - stale_after, 0).sum() / span, "stale_episodes": int((g > stale_after).sum()), "suggested_max_age": sug, "feed_type": "timer" if timer else "on change",
           "longest_gaps": [(float(r[i]), float(g[i])) for i in big]}
    if exchange_ts is not None:
        d = r - np.asarray(exchange_ts, float)
        per_min = pd.Series(d).groupby(((r - r[0]) // 60).astype(int)).max()
        out.update(latency_p50=np.median(d), latency_p99=np.quantile(d, .99), latency_min=d.min(), latency_worst_minute=per_min.max(),
                   latency_median_of_minute_max=per_min.median())
    if seq is not None:
        s = np.diff(np.asarray(seq, float))
        out.update(missed_messages=int(np.clip(s - 1, 0, None).sum()), out_of_order=int((s <= 0).sum()))
    return out


def cross_venue_gap_bp(price_a, price_b, quote_a_usd=1.0, quote_b_usd=1.0):
    """Gap between venues quoting in different dollars, split into the real gap and the stablecoin
    gap. A 'spread' between a USDT and a USDC market is often only USDT/USDC."""
    raw = np.log(np.asarray(price_a, float) / np.asarray(price_b, float)) * 1e4
    ccy = np.log(np.asarray(quote_a_usd, float) / np.asarray(quote_b_usd, float)) * 1e4
    return {"raw_bp": raw, "currency_bp": -ccy, "real_bp": raw + ccy}


def reconcile(live, replay, tolerance=2.0):
    """Match live-paper fills to a replay of the recorded feed (columns ts, sym, side, px, qty).
    Same engine + same data must give the same fills; anything left over is a feed, timing or
    state bug. Fix it before reading P&L."""
    a, b = (d.sort_values("ts").reset_index(drop=True) for d in (pd.DataFrame(live), pd.DataFrame(replay)))
    used, rows = np.zeros(len(b), bool), []
    for i, f in a.iterrows():
        c = b.index[~used & (b["sym"] == f["sym"]).to_numpy() & (b["side"] == f["side"]).to_numpy() & ((b["ts"] - f["ts"]).abs() <= tolerance).to_numpy()]
        if len(c):
            j = (b.loc[c, "ts"] - f["ts"]).abs().idxmin()
            used[j] = True
            rows.append({"live_ts": f["ts"], "dt": b.at[j, "ts"] - f["ts"], "px_diff_bp": f["side"] * (f["px"] / b.at[j, "px"] - 1) * 1e4,
                         "qty_diff": f["qty"] - b.at[j, "qty"]})
        else:
            rows.append({"live_ts": f["ts"], "dt": np.nan, "px_diff_bp": np.nan, "qty_diff": np.nan})
    m = pd.DataFrame(rows, columns=["live_ts", "dt", "px_diff_bp", "qty_diff"])
    ok = m["dt"].notna()
    return {"matched": int(ok.sum()), "only_live": int((~ok).sum()), "only_replay": int((~used).sum()),
            "match_rate": ok.sum() / max(len(a) + (~used).sum(), 1), "mean_px_diff_bp": m["px_diff_bp"].mean(), "detail": m}


def confidence_sequence(x, alpha=0.05, plan_n=100, clusters=None):
    """Interval for the mean that stays valid while you look EVERY day and stop when you like
    (asymptotic confidence sequence, Waudby-Smith et al. 2024). A daily-checked t-test on a
    worthless strategy turns 'significant' sooner or later. plan_n: number of observations where
    you want it tightest. First ~20 rows are left empty: the variance is not known yet.
    clusters: give event ids to work on event totals."""
    s = pd.Series(np.asarray(x, float)).dropna()
    if clusters is not None:
        s = s.groupby(pd.factorize(np.asarray(clusters))[0]).sum()
    v, t = s.to_numpy(), np.arange(1, len(s) + 1.0)
    m = v.cumsum() / t
    sd = np.sqrt(np.maximum((v ** 2).cumsum() / t - m ** 2, 0))
    rho2 = (-2 * np.log(alpha) + np.log(-2 * np.log(alpha) + 1)) / plan_n
    h = sd * np.sqrt(2 * (t * rho2 + 1) / (t ** 2 * rho2) * np.log(np.sqrt(t * rho2 + 1) / alpha))
    d = pd.DataFrame({"mean": m, "low": m - h, "high": m + h}, index=t.astype(int))
    d.loc[d.index < 20, ["low", "high"]] = np.nan
    sig = d.index[(d["low"] > 0) | (d["high"] < 0)]
    return {"table": d, "first_significant": int(sig[0]) if len(sig) else None, "now": d.iloc[-1].to_dict()}


def live_vs_backtest(live, backtest, block=5, reps=10000, seed=0):
    """How often would the BACKTEST's own returns give a stretch as bad as the live one? Small p =
    live is worse than bad luck explains (costs, fills, overfitting, changed market). Also shows
    how much the live sample can tell: with few days, almost anything is 'consistent'."""
    l, b = (pd.Series(v).dropna().to_numpy(float) for v in (live, backtest))
    n, rng = len(l), np.random.default_rng(seed)
    if n > len(b):
        raise ValueError("live is longer than the backtest")
    k = int(np.ceil(n / block))
    i = (rng.integers(0, len(b), (reps, k))[:, :, None] + np.arange(block)).reshape(reps, -1)[:, :n] % len(b)
    m = b[i].mean(1)
    return {"live_mean": l.mean(), "backtest_mean": b.mean(), "p_this_bad": (1 + (m <= l.mean()).sum()) / (1 + reps),
            "expected_range_90": tuple(np.quantile(m, [.05, .95])), "vol_ratio": l.std() / b.std(),
            "chance_backtest_edge_shows_loss": (m < 0).mean()}


LAYERS = ("feed", "market", "bot", "fills")


def triage(history, today, layer_of, z=4.0, min_days=10):
    """Read the day in causal order: feed -> market -> bot -> fills. history: DataFrame of past
    days x metrics; today: Series; layer_of: {metric: layer}. Flags metrics far from their own
    median (robust z) and names the FIRST broken layer; later ones may be mere consequences."""
    rows = []
    for m, L in layer_of.items():
        h, x = history[m].dropna(), today.get(m, np.nan)
        if L not in LAYERS:
            raise ValueError(f"layer must be one of {LAYERS}")
        if not np.isfinite(x):
            rows.append({"layer": L, "metric": m, "today": x, "usual": h.median(), "z": np.nan, "flag": True})
            continue
        s = max((h - h.median()).abs().median() * 1.4826, 0.02 * abs(h.median()), 1e-12)
        v = (x - h.median()) / s
        rows.append({"layer": L, "metric": m, "today": x, "usual": h.median(), "z": v, "flag": len(h) >= min_days and abs(v) > z})
    t = pd.DataFrame(rows)
    t["layer"] = pd.Categorical(t["layer"], LAYERS, ordered=True)
    t = t.sort_values("layer", kind="stable", ignore_index=True)
    bad = t[t["flag"]]
    return {"look_first_at": None if bad.empty else str(bad["layer"].iloc[0]), "flags": bad, "table": t}
