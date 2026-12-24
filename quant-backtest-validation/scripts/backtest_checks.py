"""Checks that catch a backtest lying: look-ahead, costs, fills, overfitting, luck, fragility.

Conventions: wide DataFrames, dates x assets. weights.loc[t] uses information up to the END of
period t and is held during period t+delay (delay=1 default). returns.loc[t] is the simple
return over period t, as a fraction. Costs are one-way basis points of traded notional.
"""
import itertools
import numpy as np
import pandas as pd
from scipy import stats

EULER = 0.5772156649015329


def _no_bad_jumps(returns, allow):
    """Stop on returns that are almost surely bad data. One of them is enough to ruin an average."""
    if allow:
        return
    r = returns.to_numpy(float)
    lr = np.nan_to_num(np.log1p(np.maximum(r, -1 + 1e-9)))
    bad = (r < -1) | (r > 20)
    for t, a in zip(*np.nonzero(np.abs(lr) > np.log(4))):
        back = lr[t, a] + lr[t + 1:t + 6, a].cumsum()
        bad[t, a] |= bool((np.abs(back) < np.log(2)).any())      # x4 or more, undone within 5 periods
    if bad.any():
        k = np.flatnonzero(bad.any(0))
        t = int(bad[:, k[0]].argmax())
        raise ValueError(f"impossible-looking returns in {len(k)} assets ({', '.join(map(str, returns.columns[k][:8]))}), first: {returns.columns[k[0]]} "
                         f"{r[t, k[0]]:+.0%} at {returns.index[t]}. Look them up with audit_prices, then repair or drop the asset; allow_jumps=True only if they are real.")


def pnl_from_weights(weights, returns, cost_bps=0.0, funding=None, delay=1, allow_jumps=False):
    """Net return per period, with turnover measured from DRIFTED weights.

    funding: rate per period paid BY longs (perp funding, borrow), same shape as returns.
    A held asset with a missing return raises: silently treating it as 0 is how delistings
    and halts turn into fake survivors. Price spikes in a held asset that look like bad data
    raise too, unless allow_jumps=True.
    """
    if delay < 1:
        raise ValueError("delay < 1 trades on the return it is trying to earn")
    r = returns.reindex(columns=weights.columns)
    held = weights.reindex(r.index).fillna(0.0).shift(delay).fillna(0.0)
    bad = held.ne(0) & r.isna()
    if bad.to_numpy().any():
        t, a = next(zip(*np.nonzero(bad.to_numpy())))
        raise ValueError(f"{int(bad.to_numpy().sum())} held positions have no return, first: "
                         f"{bad.columns[a]} at {bad.index[t]}. Fill delisting/halt returns explicitly.")
    _no_bad_jumps(r.where(held.ne(0)), allow_jumps)
    H, R = held.to_numpy(float), r.fillna(0.0).to_numpy(float)
    gross = (H * R).sum(1)
    drift = np.zeros_like(H)
    drift[1:] = H[:-1] * (1 + R[:-1]) / (1 + gross[:-1])[:, None]
    turnover = np.abs(H - drift).sum(1)
    cost = turnover * cost_bps / 1e4
    fund = np.zeros(len(H))
    if funding is not None:
        F = funding.reindex(index=r.index, columns=r.columns)
        if (held.ne(0) & F.isna()).to_numpy().any():
            raise ValueError("held positions have no funding rate; fill the gaps explicitly")
        fund = -(H * F.fillna(0.0).to_numpy(float)).sum(1)
    return pd.DataFrame({"net": gross + fund - cost, "gross": gross, "funding": fund, "cost": cost,
                         "turnover": turnover, "gross_exposure": np.abs(H).sum(1),
                         "net_exposure": H.sum(1)}, index=r.index)


def breakeven_cost_bps(pnl, benchmark=None):
    """One-way cost at which the mean net return is zero. Compare with fee + half-spread + slip.
    benchmark: per-period return of simply holding. Give it for anything that is mostly long, or a
    rising market divided by low turnover looks like a huge cost cushion."""
    t = pnl["turnover"].sum()
    g = pnl["gross"] + pnl["funding"]
    if benchmark is not None:
        g = g - pd.Series(benchmark).reindex(g.index).fillna(0.0)
    return float(g.sum() / t * 1e4) if t else np.nan


def _ewc(z, horizon=1):
    """Long-run covariance of the columns of z, equal-weighted cosine estimator.

    Lazarus, Lewis, Stock & Watson (2018): B = 0.4 T^(2/3) cosine terms, then use t(B)
    critical values. Rejects far less often than Newey-West with normal critical values when
    data are autocorrelated. `horizon` = overlap length in periods (h-period returns -> h).
    """
    z = np.asarray(z, float)
    z = z[:, None] if z.ndim == 1 else z
    T = len(z)
    B = max(int(min(0.4 * T ** (2 / 3), T / (2 * max(horizon, 1)))), 1)
    c = np.sqrt(2 / T) * np.cos(np.pi * np.outer(np.arange(1, B + 1), np.arange(T) + 0.5) / T)
    lam = c @ (z - z.mean(0))
    return lam.T @ lam / B, B


def _alpha(s, h):
    """alpha of s over h per period, its autocorrelation-robust standard error and df, beta"""
    X = np.c_[np.ones(len(s)), h]
    A = np.linalg.inv(X.T @ X)
    b = A @ X.T @ s
    lrv, df = _ewc((X * (s - X @ b)[:, None]) @ A * len(s))
    return b[0], np.sqrt(lrv[0, 0] / len(s)), df, b[1]


def versus_holding(net, returns, periods_per_year, allow_jumps=False):
    """Does the strategy beat simply holding the same assets (equal weight, rebalanced, free of
    costs)? alpha: what is left after its market exposure, with autocorrelation-robust p. excess:
    strategy minus holding, per period; feed THIS to deflated_sharpe, reality_check and
    sharpe_test for a long-only strategy, because beating zero in a bull market is no achievement.
    Raises on returns that look like bad data, which would make holding look absurdly good."""
    _no_bad_jumps(returns, allow_jumps)
    d = pd.concat([pd.Series(net).rename("s"), returns.mean(axis=1).rename("h")], axis=1).dropna()
    s, h = d["s"].to_numpy(float), d["h"].to_numpy(float)
    alpha, se, df, beta = _alpha(s, h)
    sh = lambda v: float(v.mean() / v.std(ddof=1) * np.sqrt(periods_per_year))
    return {"sharpe": sh(s), "sharpe_holding": sh(h), "total": float(np.prod(1 + s) - 1), "total_holding": float(np.prod(1 + h) - 1),
            "beta": float(beta), "alpha_ann": float(alpha * periods_per_year), "alpha_p": float(2 * stats.t.sf(abs(alpha / se), df)), "excess": d["s"] - d["h"]}


def _run_vs_list(run_fn, prices):
    """per-period Sharpe of run_fn(prices), then its alpha over holding that list, se, df"""
    x = pd.Series(run_fn(prices))
    if len(x) < 10 or not x.index.isin(prices.index).all():
        raise ValueError("run_fn must return a Series of 10+ net returns, dated with dates of prices.index")
    h = prices.ffill().loc[x.index].pct_change(fill_method=None).mean(axis=1)
    x, h = x.iloc[1:].to_numpy(float), h.iloc[1:].to_numpy(float)
    return (float(x.mean() / x.std(ddof=1)),) + _alpha(x, h)[:3]


def survivor_placebo(run_fn, prices, n_listed, reps=100, seed=0):
    """Can picking TODAY's winners alone produce this Sharpe? Invents n_listed assets with zero
    expected return and the volatilities and co-movement of `prices`, keeps as many as `prices`
    has, those that ended highest, and runs the strategy on them. run_fn(prices) -> net returns.
    n_listed: every asset that could have made the list (S&P 500: about 3000). Try several.

    This check can FAIL a backtest, never pass one, and `verdict` says so. Invented assets are
    random walks; real lists fill up with themes that kept running, which flatters momentum far
    more. On a real index momentum backtest p was 0.02 here, yet most of the profit vanished on
    real membership. All Sharpes are per period."""
    r = np.log(prices).diff().iloc[1:]
    _no_bad_jumps(np.expm1(r), False)
    T, N = r.shape
    if n_listed <= N:
        raise ValueError("n_listed must exceed the number of assets kept")
    var = r.var().dropna().to_numpy()
    c = r.corr().to_numpy()
    rho = float(np.clip(np.nanmean(c[np.triu_indices(N, 1)]), 0, .99)) if N > 1 else 0.0
    f = lambda x: float(pd.Series(x).mean() / pd.Series(x).std())
    rng, out = np.random.default_rng(seed), []
    for _ in range(reps):
        v = rng.choice(var, n_listed)                 # volatile names are the ones that make or miss the list
        e = np.sqrt(v) * (np.sqrt(rho) * rng.normal(size=(T, 1)) + np.sqrt(1 - rho) * rng.normal(size=(T, n_listed))) - v / 2
        g = np.vstack([np.zeros(n_listed), e.cumsum(0)])
        out.append(f(run_fn(pd.DataFrame(100 * np.exp(g[:, np.sort(np.argsort(g[-1])[-N:])]), prices.index, prices.columns))))
    a, out = f(run_fn(prices)), np.array(out)
    p = float((1 + (out >= a).sum()) / (1 + reps))
    return {"verdict": "FAIL: picking today's list alone explains the result" if p > .05 else
            "NOT PROVEN: this check cannot clear a list of survivors. Run winners_removed, then the real membership at each date",
            "sharpe_actual": a, "sharpe_placebo_mean": float(out.mean()), "sharpe_placebo_p95": float(np.quantile(out, .95)), "p_selection_alone": p}


def winners_removed(run_fn, prices, shares=(0, .02, .05, .1)):
    """Rerun without the assets that rose most over the whole file: the ones most likely to be on
    today's list BECAUSE they rose. run_fn(prices) -> net returns, a Series dated by period end.
    alpha is per period, over holding the same reduced list. This uses hindsight against the
    strategy, so it is a pessimistic bound and not an estimate: the truth lies between the first
    row and the row that removes as many names as joined the list during the test (S&P 500: about
    4% a year). If alpha is gone after a few percent, the result hangs on names that may not have
    been there."""
    _no_bad_jumps(prices.pct_change(fill_method=None), False)
    x = prices.ffill()
    rise = (x.iloc[-1] / x.bfill().iloc[0]).sort_values(ascending=False)
    rows = []
    for s in shares:
        k = int(np.ceil(s * len(rise)))
        sr, al, se, df = _run_vs_list(run_fn, prices.drop(columns=rise.index[:k]))
        rows.append({"share": s, "removed": k, "sharpe": sr, "alpha": float(al), "alpha_p": float(2 * stats.t.sf(abs(al / se), df)),
                     "names": ", ".join(map(str, rise.index[:min(k, 8)]))})
    return pd.DataFrame(rows).set_index("share")


def performance(r, periods_per_year):
    """Standard summary of a per-period net return series (excess returns for the Sharpe)."""
    r = pd.Series(r).dropna()
    eq = np.r_[1.0, (1 + r).cumprod()]
    if (eq <= 0).any():
        return {"ruined": True, "period": int(np.argmax(eq <= 0))}
    dd = eq / np.maximum.accumulate(eq) - 1
    under = longest = 0
    for d in dd:
        under = under + 1 if d < 0 else 0
        longest = max(longest, under)
    yrs = len(r) / periods_per_year
    return {"years": yrs, "total": eq[-1] - 1, "cagr": eq[-1] ** (1 / yrs) - 1,
            "vol_ann": r.std() * np.sqrt(periods_per_year),
            "sharpe_ann": r.mean() / r.std() * np.sqrt(periods_per_year),
            "max_drawdown": dd.min(), "longest_underwater_periods": longest,
            "worst_period": r.min(), "skew": stats.skew(r), "kurtosis": stats.kurtosis(r, fisher=False)}


def lookahead_test(signal_fn, data, n_checks=20, min_history=None, tol=1e-9, seed=0):
    """Recompute the signal with the future deleted; any change at time t is look-ahead.

    signal_fn(data) -> Series/DataFrame indexed like data. Catches full-sample z-scores,
    centred windows, bfill, scalers fitted on everything. Does NOT catch look-ahead already
    baked into the data (restated fundamentals, today's index members, revised macro). A failure
    says nothing about SIZE: rerun with a causal version and report both results.
    """
    full = pd.DataFrame(signal_fn(data.copy()))
    lo = min_history or len(data) // 4
    cuts = np.unique(np.r_[np.random.default_rng(seed).integers(lo, len(data) - 1, n_checks), len(data) - 2])
    bad = []
    for c in cuts:
        at = [data.index[c]]
        a = pd.DataFrame(signal_fn(data.iloc[:c + 1].copy())).reindex(index=at, columns=full.columns)
        a, b = a.iloc[0].to_numpy(float), full.reindex(at).iloc[0].to_numpy(float)
        if not np.allclose(a, b, atol=tol, rtol=tol, equal_nan=True):
            d = np.where(np.isclose(a, b, atol=tol, rtol=tol, equal_nan=True), 0, np.nan_to_num(np.abs(a - b), nan=np.inf))
            j = int(d.argmax())
            bad.append({"time": data.index[c], "column": full.columns[j], "with_future": float(b[j]), "without_future": float(a[j]), "n_changed": int((d > 0).sum())})
    return {"clean": not bad, "checked": len(cuts), "violations": bad}


def delay_curve(weights, returns, periods_per_year, delays=(1, 2, 3, 5), **kw):
    """Sharpe as execution slips. A collapse from delay 1 to 2 means the edge needs fills at
    the very price that triggered it, or that timestamps are off by a bar."""
    return pd.Series({d: performance(pnl_from_weights(weights, returns, delay=d, **kw)["net"],
                                     periods_per_year).get("sharpe_ann", np.nan) for d in delays},
                     name="sharpe_ann").rename_axis("delay")


def limit_fill(open_, high, low, limit, side, trade_through=0.0):
    """Fill price of a resting limit on ONE bar, or None. A gap through the limit fills at the
    open (better than the limit). Otherwise price must trade THROUGH by `trade_through` (a
    fraction): touching the level does not mean your order was reached in the queue."""
    if side == "buy":
        if open_ <= limit:
            return open_
        return limit if low < limit * (1 - trade_through) else None
    if side == "sell":
        if open_ >= limit:
            return open_
        return limit if high > limit * (1 + trade_through) else None
    raise ValueError("side must be 'buy' or 'sell'")


def expected_max_sharpe(n_trials, sr_std):
    """Expected best per-period Sharpe among n_trials strategies with NO edge."""
    if n_trials < 2:
        return 0.0
    q = stats.norm.ppf
    return sr_std * ((1 - EULER) * q(1 - 1 / n_trials) + EULER * q(1 - 1 / (n_trials * np.e)))


def deflated_sharpe(r, trial_sharpes=None, n_trials=None):
    """Probability the true Sharpe beats what luck gives the best of n_trials
    (Bailey & Lopez de Prado 2014). Above 0.95 is the usual bar.

    trial_sharpes: PER-PERIOD Sharpe of every variant tried, including discarded ones (best).
    n_trials alone: spread of trial Sharpes is set to pure sampling noise, 1/sqrt(T-1).
    Correlated variants make this conservative; pbo() uses their actual correlation.
    """
    r = np.asarray(pd.Series(r).dropna(), float)
    T, sr = len(r), r.mean() / r.std(ddof=1)
    if trial_sharpes is not None:
        s = np.asarray(trial_sharpes, float)
        n, sd = len(s), s.std(ddof=1)
        if np.abs(s).max() > max(3 * abs(sr), 0.3):
            raise ValueError("trial_sharpes look annualised (or r is far from the best trial): pass per-period Sharpes, mean/std without sqrt(365)")
    elif n_trials is not None:
        n, sd = n_trials, 1 / np.sqrt(T - 1)
    else:
        raise ValueError("give trial_sharpes or n_trials: deflation needs the search size")
    return _dsr(sr, T, stats.skew(r), stats.kurtosis(r, fisher=False), n, sd)


def _dsr(sr, T, skew, kurt, n, sd):
    sr0 = expected_max_sharpe(n, sd)
    z = (sr - sr0) * np.sqrt(T - 1) / np.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr ** 2)
    return {"dsr": float(stats.norm.cdf(z)), "sharpe": sr, "luck_sharpe": sr0, "n_trials": n}


def pbo(trial_returns, blocks=16):
    """Probability of backtest overfitting (CSCV; Bailey, Borwein, Lopez de Prado & Zhu).

    trial_returns: T x N, one column per parameter set tried. Splits time every possible way
    into halves, picks the best column on one half, ranks it on the other. About 0.5 = choosing
    parameters is noise; near 0 = the choice carries over. Low PBO says the RANKING is stable,
    not that the strategy makes money: read oos_loss_prob with it.
    """
    X = np.asarray(pd.DataFrame(trial_returns).dropna(), float)
    N = X.shape[1]
    if N < 2 or blocks % 2:
        raise ValueError("need at least 2 trials and an even number of blocks")
    L = len(X) // blocks
    if L < 5:
        raise ValueError("fewer than 5 periods per block")
    B = X[len(X) - L * blocks:].reshape(blocks, L, N)
    s1, s2 = B.sum(1), (B ** 2).sum(1)
    C = np.array(list(itertools.combinations(range(blocks), blocks // 2)))
    M = np.zeros((len(C), blocks))
    np.put_along_axis(M, C, 1.0, 1)
    n = L * blocks / 2

    def sharpe(mask):
        m, q = mask @ s1 / n, mask @ s2 / n
        return m / np.sqrt(np.maximum(q - m ** 2, 1e-300))
    IS, OOS = sharpe(M), sharpe(1 - M)
    best, row = IS.argmax(1), np.arange(len(C))
    pick = OOS[row, best]
    rank = (OOS < pick[:, None]).sum(1) + 0.5 * ((OOS == pick[:, None]).sum(1) - 1) + 1
    w = rank / (N + 1)
    return {"pbo": float((w <= 0.5).mean()), "oos_loss_prob": float((pick < 0).mean()),
            "median_is_sharpe": float(np.median(IS[row, best])), "median_oos_sharpe": float(np.median(pick)),
            "n_splits": len(C), "n_trials": N}


def reality_check(trial_returns, benchmark=None, reps=2000, block=None, seed=0):
    """Does the best variant beat the benchmark after allowing for having tried them all?
    Hansen's SPA test plus StepM (which individual variants survive). Uses the trials' real
    correlation, so near-duplicate variants are not over-penalised."""
    from arch.bootstrap import SPA, StepM
    X = pd.DataFrame(trial_returns).dropna()
    X.columns = X.columns.map(str)
    b = pd.Series(0.0, index=X.index) if benchmark is None else pd.Series(benchmark).reindex(X.index)
    if b.isna().any():
        raise ValueError("benchmark is missing dates")
    kw = dict(block_size=block, reps=reps, seed=seed)
    spa = SPA(-b, -X, **kw)
    spa.compute()
    step = StepM(-b, -X, **kw)
    step.compute()
    return {"p": float(spa.pvalues["consistent"]), "survivors_5pct": list(step.superior_models)}


def walk_forward_splits(n, train, test, gap=0, expanding=False):
    """(train_idx, test_idx) pairs. gap >= label horizon - 1, or training labels overlap the test."""
    out, start = [], train + gap
    while start < n:
        lo = 0 if expanding else start - gap - train
        out.append((np.arange(lo, start - gap), np.arange(start, min(start + test, n))))
        start += test
    return out


def walk_forward_select(trial_returns, train, test, gap=0, expanding=False):
    """Pick the best-Sharpe column on each training window, hold it over the next test window.
    The stitched OOS series is what re-optimising would really have earned."""
    X = pd.DataFrame(trial_returns)
    oos, picks = [], []
    for tr, te in walk_forward_splits(len(X), train, test, gap, expanding):
        w = X.iloc[tr]
        best = (w.mean() / w.std()).idxmax()
        oos.append(X[best].iloc[te])
        picks.append({"from": X.index[te[0]], "pick": best})
    return {"oos": pd.concat(oos), "picks": pd.DataFrame(picks)}


def purged_kfold(label_start, label_end, k=5, embargo=0):
    """K folds for ML on overlapping labels. Drops training rows whose label window touches the
    test window, and `embargo` time units after it. Rows must be sorted by label_start."""
    s, e = np.asarray(label_start), np.asarray(label_end)
    if (s[1:] < s[:-1]).any():
        raise ValueError("sort rows by label_start first")
    out = []
    for te in np.array_split(np.arange(len(s)), k):
        lo, hi = s[te].min(), e[te].max()
        keep = (e < lo) | (s > hi + embargo)
        keep[te] = False
        out.append((np.flatnonzero(keep), te))
    return out


def shift_placebo(weights, returns, n=2000, delay=1, seed=0):
    """Is the TIMING any good? Slide the whole book by random offsets (wrapping round), which
    keeps exposure, holding periods, clustering and cross-asset structure, and destroys only the
    link to returns. A strategy that is merely long a rising market scores p near 0.5.
    Gross of costs (turnover is the same for every shift)."""
    r = returns.reindex(columns=weights.columns)
    H = weights.reindex(r.index).fillna(0.0).shift(delay).fillna(0.0).to_numpy(float)
    if r.isna().to_numpy().any():
        raise ValueError("needs a complete return panel: shifted books would hold assets with no data")
    R, T = r.to_numpy(float), len(r)
    # every circular shift at once: cross-correlation by FFT
    f = np.fft.rfft(H, axis=0).conj() * np.fft.rfft(R, axis=0)
    allp = np.fft.irfft(f.sum(1), n=T) / T
    shifts = np.arange(1, T)
    if n < T - 1:
        shifts = np.random.default_rng(seed).choice(shifts, n, replace=False)
    q = allp[shifts]
    return {"mean_actual": allp[0], "mean_placebo": q.mean(), "p": float((1 + (q >= allp[0] - 1e-15).sum()) / (1 + len(q))),
            "n_placebo": len(q)}


def sensitivity(run_fn, base, pct=0.2, joint=100, vary=None, seed=0):
    """+-pct on each parameter alone, then all at once (`joint` random draws).

    run_fn(params dict) -> one number. Integers stay integers (moved by at least 1).
    base_percentile near 100 = the chosen settings are a lucky peak, not a plateau.
    """
    names = list(vary or [k for k, v in base.items()
                          if isinstance(v, (int, float, np.number)) and not isinstance(v, bool)])

    def move(k, f):
        v = base[k]
        if isinstance(v, (int, np.integer)):
            new = int(round(v * f))
            return v + int(np.sign(f - 1)) if new == v and abs(f - 1) >= pct - 1e-12 else new
        return v * f
    b = float(run_fn(dict(base)))
    one = pd.DataFrame([{"param": k, "low": float(run_fn({**base, k: move(k, 1 - pct)})), "base": b,
                         "high": float(run_fn({**base, k: move(k, 1 + pct)}))} for k in names])
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(joint):
        p = {**base, **{k: move(k, rng.uniform(1 - pct, 1 + pct)) for k in names}}
        draws.append({**{k: p[k] for k in names}, "result": float(run_fn(p))})
    d = pd.DataFrame(draws)
    out = {"base": b, "one_at_a_time": one, "joint": d}
    if joint:
        out.update(joint_median=d["result"].median(), joint_p5=d["result"].quantile(0.05),
                   joint_share_positive=float((d["result"] > 0).mean()),
                   base_percentile=float((d["result"] < b).mean() * 100))
    return out


def concentration(trade_pnl, events=None, drop=(1, 3, 5)):
    """How much of the result hangs on a few trades, or on a few events (crash, week)?"""
    s = pd.Series(np.asarray(trade_pnl, float))
    if events is not None:
        s = s.groupby(np.asarray(events)).sum()
    s = s.sort_values(ascending=False)
    tot = s.sum()
    return {"unit": "event" if events is not None else "trade", "n": len(s), "total": tot,
            "top1_share": s.iloc[0] / tot if tot > 0 else np.nan,
            **{f"total_without_top{k}": s.iloc[k:].sum() for k in drop if k < len(s)}}


# ---------- data and universe ----------
def audit_prices(prices, max_stale=5, jump=0.5):
    """Defects that manufacture profits: duplicate or unsorted dates, frozen prices, spikes that
    reverse next bar, jumps the size of a split, other jumps that stay, holes, non-positive prices.
    A flag means "look it up", not "delete it": halving in a day is normal for some assets."""
    p, rows = pd.DataFrame(prices), []
    if p.index.duplicated().any() or not p.index.is_monotonic_increasing:
        rows.append({"asset": "*", "issue": "index duplicated or unsorted", "at": None, "detail": ""})
    ratios = np.array([2, 3, 4, 5, 8, 10, 15, 20])
    for a in p:
        s = p[a].loc[p[a].first_valid_index():p[a].last_valid_index()] if p[a].notna().any() else p[a]
        add = lambda issue, at, d: rows.append({"asset": a, "issue": issue, "at": at, "detail": d})
        if not len(s) or s.isna().all():
            add("no data", None, "")
            continue
        if (s <= 0).any():
            add("non-positive price", s.index[(s <= 0).argmax()], "")
        if s.isna().any():
            add("holes inside history", s.index[s.isna().argmax()], f"{int(s.isna().sum())} missing")
        x = s.dropna()
        run = x.ne(x.shift()).cumsum()
        n = x.groupby(run).size()
        if n.max() > max_stale:
            add("frozen price", x.index[(run == n.idxmax()).argmax()], f"{int(n.max())} bars unchanged")
        if (x <= 0).any():
            continue
        r = np.log(x).diff()
        tol = np.clip(3 * r.abs().median() * 1.4826, 0.03, 0.15)      # the split day also has a normal return
        big = np.flatnonzero(r.abs().to_numpy() > np.log(1 + jump))
        spike = -1
        for i in big[:20]:
            if i == spike + 1 and spike >= 0:            # the way back down, already reported
                continue
            nxt = r.iloc[i + 1] if i + 1 < len(r) else 0.0
            k = np.exp(abs(r.iloc[i]))
            if abs(r.iloc[i] + nxt) < 0.25 * abs(r.iloc[i]):
                spike = i
                add("spike and reverse", x.index[i], f"{np.expm1(r.iloc[i]):+.0%} then {np.expm1(nxt):+.0%}")
            else:
                add("split-like jump" if np.abs(ratios / k - 1).min() < tol else "large jump that stays", x.index[i], f"x{np.exp(r.iloc[i]):.3f}")
    return pd.DataFrame(rows, columns=["asset", "issue", "at", "detail"])


def audit_universe(membership, prices):
    """How much of the universe that EXISTED at the time is in the data?

    membership: rows asset, start, end (end NaT = still in), as recorded historically. The key
    number is coverage_of_leavers: data vendors lose the dead first, so 95% coverage overall can
    hide 40% coverage of the ones that failed. A membership with no leavers at all is today's
    list used backwards, the worst case."""
    m = membership.copy()
    m["start"], m["end"] = pd.to_datetime(m["start"]), pd.to_datetime(m["end"])
    end = m["end"].fillna(prices.index[-1])
    cov = []
    for a, s, e in zip(m["asset"], m["start"], end):
        w = prices[a].loc[max(s, prices.index[0]):min(e, prices.index[-1])] if a in prices else pd.Series(dtype=float)
        cov.append(w.notna().mean() if len(w) else 0.0)
    m["coverage"] = cov
    left = m["end"].notna() & (m["end"] < prices.index[-1])
    yrs = {}
    for y in range(prices.index[0].year, prices.index[-1].year + 1):
        live = (m["start"] <= f"{y}-12-31") & (end >= f"{y}-01-01")
        yrs[y] = m.loc[live, "coverage"].mean()
    out = {"coverage": m["coverage"].mean(), "coverage_of_leavers": m.loc[left, "coverage"].mean() if left.any() else np.nan,
           "n_leavers": int(left.sum()), "by_year": pd.Series(yrs), "missing": m.loc[m["coverage"] < .5, "asset"].tolist()}
    out["verdict"] = ("no leavers in the list: today's survivors, results are biased upward" if not left.any() else
                      "leavers under-covered: survivorship bias remains, bound it with missing_return_bounds()"
                      if out["coverage_of_leavers"] < .95 * m.loc[~left, "coverage"].mean() else "leavers covered about as well as the rest")
    return out


def missing_return_bounds(period_returns, n_held, n_missing, assumed=(-1.0, -0.5, -0.3, 0.0)):
    """What an equal-weight backtest would have earned had each period also held its missing names,
    under assumed returns for them. If the edge dies at a plausible value, it was never shown."""
    r, h, k = (np.asarray(v, float) for v in (period_returns, n_held, n_missing))
    return pd.Series({a: float(np.prod(1 + (r * h + a * k) / (h + k)) - 1) for a in assumed}, name="total_return").rename_axis("missing_earned")
