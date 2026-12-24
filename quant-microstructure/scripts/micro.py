"""Spreads, adverse selection, price impact, price discovery. Sides: +1 = buyer-initiated.

Times are numbers in seconds (or datetimes; horizons then in seconds too). Prices are raw.
"""
import warnings
import numpy as np
import pandas as pd


def _sec(t):
    t = pd.Series(np.asarray(t))
    if pd.api.types.is_numeric_dtype(t):
        return t.to_numpy(float)
    return pd.to_datetime(t, utc=True).astype("datetime64[ns, UTC]").astype("int64").to_numpy() / 1e9


def asof(times, values, at, strict=False, max_age=np.inf):
    """Last value known at each `at` time; NaN if none or older than max_age. strict=True
    excludes a quote stamped at the very same instant (it may be the trade's own effect)."""
    t, v, a = _sec(times), np.asarray(values, float), _sec(at)
    if (np.diff(t) < 0).any():
        raise ValueError("sort by time first")
    i = np.searchsorted(t, a, side="left" if strict else "right") - 1
    ok = i >= 0
    ok[ok] &= (a[ok] - t[i[ok]]) <= max_age
    return np.where(ok, v[np.maximum(i, 0)], np.nan)


def classify_trades(price, mid_before):
    """Lee-Ready: above the prevailing mid = buy, below = sell, at the mid = tick rule. Use only
    when the venue does not publish the aggressor side; about 15-25% of labels are wrong."""
    p, m = pd.Series(np.asarray(price, float)), np.asarray(mid_before, float)
    tick = np.sign(p.diff()).replace(0, np.nan).ffill().fillna(0).to_numpy()
    s = np.sign(p.to_numpy() - m)
    return np.where((s == 0) | np.isnan(s), tick, s)


def markouts(trade_time, trade_price, side, quote_time, mid, size, horizons=(1, 5, 15, 60),
             max_age=5.0, block=300):
    """Spread earned by the passive side and how it decays, in bp of mid.

    effective = half-spread the taker paid; realised(h) = what the maker still has h seconds
    later; impact(h) = effective - realised = adverse selection. Maker profitable at h only if
    realised(h) + rebate > 0. t-stats cluster by `block` seconds: trades in a burst are one bet.
    max_age drops trades whose mid is stale, before AND after: a stale mid turns informed flow
    into fake spread capture. side: the AGGRESSOR's; for your own maker fills pass minus your side.
    size weights by money, and informed trades are the big ones: equal weighting (size=None) can
    show a profit where makers lose. realised_equal_bp is there to see that difference.

    stale_mid=True (and a warning): the quotes are too slow for these trades, so effective_bp is
    mostly price movement since the last update. Get a faster quote feed (best bid/offer channel);
    a larger max_age only hides it. Judged by comparing trades with fresh and old mids: a book
    that is quiet because nothing changed passes.
    """
    t, p, s = _sec(trade_time), np.asarray(trade_price, float), np.asarray(side, float)
    m0 = asof(quote_time, mid, t, strict=True, max_age=max_age)
    w = np.ones(len(t)) if size is None else np.asarray(size, float) * p
    last = _sec(quote_time)[-1]
    eff = s * (p - m0) / m0 * 1e4
    age = t - asof(quote_time, _sec(quote_time), t, strict=True)
    seen, lost, ratio = np.isfinite(eff), float(np.mean(~np.isfinite(eff))), np.nan
    clear = False
    if seen.sum() >= 300:
        lo, hi = np.quantile(age[seen], [1 / 3, 2 / 3])
        f, o = np.abs(eff[seen & (age <= lo)]), np.abs(eff[seen & (age >= hi)])
        ratio = o.mean() / f.mean() if f.mean() > 0 else np.nan
        clear = o.mean() - f.mean() > 5 * np.sqrt(f.var() / len(f) + o.var() / len(o))      # not a few odd trades
    slow = (ratio > 1.2 and clear) or (lost > .3 and len(t) >= 300)
    if slow:
        warnings.warn(f"quotes too slow for these trades: median mid age {np.median(age[seen]) if seen.any() else np.nan:.1f}s, old mids sit {ratio:.1f}x further "
                      f"from the trade price than fresh ones, {lost:.0%} of trades have no mid within max_age. Do not use these markouts.", stacklevel=2)
    rows = {}
    for h in horizons:
        m1 = np.where(t + h <= last, asof(quote_time, mid, t + h, max_age=max_age), np.nan)
        real = s * (p - m1) / m0 * 1e4
        ok = np.isfinite(real) & np.isfinite(eff)
        if not ok.any():
            continue
        r, ww = real[ok], w[ok]
        mu = (r * ww).sum() / ww.sum()
        c = pd.factorize((t[ok] // block).astype(int))[0]
        G = c.max() + 1
        g = np.bincount(c, weights=ww * (r - mu), minlength=G)
        se = np.sqrt(G / max(G - 1, 1) * (g ** 2).sum()) / ww.sum()
        e = (eff[ok] * ww).sum() / ww.sum()
        rows[h] = {"effective_bp": e, "realised_bp": mu, "impact_bp": e - mu, "t_realised": mu / se if G > 1 else np.nan,
                   "realised_equal_bp": r.mean(),
                   "n": int(ok.sum()), "n_blocks": int(G), "dropped_stale": int(len(t) - ok.sum()), "stale_mid": float(slow)}
    return pd.DataFrame(rows).T.rename_axis("horizon_s")


def roll_spread(prices):
    """Roll (1984): full spread = 2 sqrt(-cov(dp_t, dp_t-1)) from trade prices alone. NaN when
    the covariance is positive (common), which means trending or autocorrelated order flow, NOT
    a zero spread. Order flow persistence biases it down; use quotes whenever you have them."""
    d = np.diff(np.asarray(prices, float))
    c = np.cov(d[1:], d[:-1])[0, 1]
    return {"spread": 2 * np.sqrt(-c) if c < 0 else np.nan, "autocov": c, "n": len(d),
            "efficient_vol_per_trade": np.sqrt(max(d.var() + 2 * c, 0))}


def kyle_equilibrium(sigma_v, sigma_u):
    """Kyle (1985), one auction. sigma_v: sd of value the insider knows; sigma_u: sd of noise
    order flow. Impact lambda rises with information and falls with noise volume."""
    return {"lambda": sigma_v / (2 * sigma_u), "insider_aggressiveness": sigma_u / sigma_v,
            "insider_profit": sigma_v * sigma_u / 2, "share_of_info_revealed": 0.5}


def kyle_lambda(price_change, signed_volume, lags=5):
    """Empirical impact: price change per unit of signed volume, bar by bar, with Newey-West
    errors. Lagged volume terms show whether impact persists: lambda_long_run well under lambda
    means much of it is transient. r2 uses SAME-bar flow, so it explains, it does not predict."""
    import statsmodels.api as sm
    q = pd.Series(np.asarray(signed_volume, float))
    X = pd.concat([q.shift(k).rename(f"q{k}") for k in range(lags + 1)], axis=1)
    d = pd.concat([pd.Series(np.asarray(price_change, float)).rename("y"), X], axis=1).dropna()
    one = sm.OLS(d["y"], sm.add_constant(d["q0"])).fit(cov_type="HAC", cov_kwds={"maxlags": max(lags, 1)})
    full = sm.OLS(d["y"], sm.add_constant(d.drop(columns="y"))).fit()
    return {"lambda": one.params["q0"], "t": one.tvalues["q0"], "r2": one.rsquared,
            "lambda_long_run": full.params.drop("const").sum(), "n": len(d)}


def glosten_milgrom(p_high, v_high, v_low, informed, noise_buy=0.5):
    """Zero-profit quotes when a share `informed` of takers knows the value. The spread exists
    with no fees and no inventory cost, purely because a buy is news."""
    buy_h, buy_l = informed + (1 - informed) * noise_buy, (1 - informed) * noise_buy
    pb = p_high * buy_h + (1 - p_high) * buy_l
    up = p_high * buy_h / pb
    dn = p_high * (1 - buy_h) / (1 - pb) if pb < 1 else 0.0
    val = lambda q: q * v_high + (1 - q) * v_low
    return {"ask": val(up), "bid": val(dn), "mid": val(p_high), "spread": val(up) - val(dn),
            "p_high_after_buy": up, "p_high_after_sell": dn}


def max_informed_share(half_spread, jump):
    """Largest share of informed takers a maker survives, quoting `half_spread` when informed
    flow precedes a move of +-`jump`: informed*(jump-h) = (1-informed)*h."""
    return half_spread / jump if jump > half_spread else 1.0


def order_flow_imbalance(bid, bid_size, ask, ask_size):
    """Cont-Kukanov-Stoikov OFI per quote update: net liquidity added on the bid minus the ask."""
    b, bs, a, az = (np.asarray(v, float) for v in (bid, bid_size, ask, ask_size))
    e = np.zeros(len(b))
    e[1:] = (np.where(b[1:] >= b[:-1], bs[1:], 0) - np.where(b[1:] <= b[:-1], bs[:-1], 0)
             - np.where(a[1:] <= a[:-1], az[1:], 0) + np.where(a[1:] >= a[:-1], az[:-1], 0))
    return e


def lead_lag(time_a, price_a, time_b, price_b, lags):
    """Which of two unsynchronised feeds moves first? Hayashi-Yoshida correlation at each time
    shift (seconds): no resampling, so no false lead for the busier feed. Peak at lag > 0 = A
    leads B by that much. Use timestamps from ONE clock (your receive time) for anything you
    intend to trade; exchange stamps show a lead you may be unable to use."""
    ta, tb = _sec(time_a), _sec(time_b)
    pa, pb = np.log(np.asarray(price_a, float)), np.log(np.asarray(price_b, float))
    ra = np.diff(pa)
    norm = np.sqrt((ra ** 2).sum() * (np.diff(pb) ** 2).sum())
    out = {}
    for L in lags:
        t = tb - L
        i = np.searchsorted(t, ta[:-1], side="right") - 1
        j = np.searchsorted(t, ta[1:], side="left")
        ok = (j > 0) & (i < len(t) - 1)
        i, j = np.clip(i, 0, len(t) - 1), np.clip(j, 0, len(t) - 1)
        out[L] = (ra * (pb[j] - pb[i]))[ok].sum() / norm
    c = pd.Series(out, name="corr").rename_axis("lag_s")
    best = c.abs().idxmax()
    pos, neg = (c[c.index > 0] ** 2).sum(), (c[c.index < 0] ** 2).sum()
    return {"corr": c, "best_lag": best, "best_corr": c[best], "lead_ratio_a": pos / neg if neg else np.inf}


def price_discovery(price_1, price_2, lags=10):
    """Where is the price set? Two synchronous series of the SAME asset (log-spread stationary).
    Hasbrouck information share (bounds from both orderings) and Gonzalo-Granger component share
    of market 1. Wide bounds = sampling too coarse to tell; sample faster. A quote-currency gap
    (USDT vs USD) must be removed first or it is counted as one market's 'information'."""
    import statsmodels.api as sm
    P = np.log(np.c_[np.asarray(price_1, float), np.asarray(price_2, float)])
    d = np.diff(P, axis=0)
    z = P[:, 0] - P[:, 1]
    X = np.column_stack([np.ones(len(d) - lags), z[lags:-1]] + [d[lags - k:len(d) - k] for k in range(1, lags + 1)])
    Y = d[lags:]
    B = np.linalg.lstsq(X, Y, rcond=None)[0]
    U = Y - X @ B
    O = U.T @ U / len(U)
    a1, a2 = B[1]
    psi = np.array([-a2, a1]) / (a1 - a2)        # common-factor weights = component shares

    def share(order):
        C = np.linalg.cholesky(O[np.ix_(order, order)])
        c = (psi[order] @ C) ** 2
        return (c / c.sum())[order.index(0)]
    s = sorted([share([0, 1]), share([1, 0])])
    return {"info_share_1": tuple(map(float, s)), "info_share_1_mid": float(np.mean(s)), "component_share_1": float(psi[0]),
            "adjust_speed": (float(a1), float(a2)), "resid_corr": float(O[0, 1] / np.sqrt(O[0, 0] * O[1, 1]))}


def hasbrouck_impact(returns, signed_flow, lags=10, horizon=50):
    """Long-run price move caused by a one-unit surprise in flow (Hasbrouck 1991 VAR; flow may
    move the price in the same step, not the reverse). permanent/immediate < 1 = part of the
    impact reverts, which is a maker's income."""
    r, x = np.asarray(returns, float), np.asarray(signed_flow, float)
    n = len(r)
    L = lambda v, k: v[lags - k:n - k]
    past = [L(r, k) for k in range(1, lags + 1)] + [L(x, k) for k in range(1, lags + 1)]
    Xr = np.column_stack([np.ones(n - lags), x[lags:]] + past)
    Xx = np.column_stack([np.ones(n - lags)] + past)
    br = np.linalg.lstsq(Xr, r[lags:], rcond=None)[0]
    bx = np.linalg.lstsq(Xx, x[lags:], rcond=None)[0]
    R, Q = np.zeros(horizon + 1 + lags), np.zeros(horizon + 1 + lags)
    for t in range(lags, lags + horizon + 1):
        h = np.r_[R[t - lags:t][::-1], Q[t - lags:t][::-1]]
        Q[t] = bx[1:] @ h + (1.0 if t == lags else 0.0)
        R[t] = br[1] * Q[t] + br[2:] @ h
    irf = R[lags:].cumsum()
    return {"immediate": irf[0], "permanent": irf[-1], "path": irf}
