"""Is an edge real or noise? Inference that survives clustering, autocorrelation and many tries.

Every function returns a plain dict (or DataFrame) and works on per-period or per-trade
returns as FRACTIONS (0.01 = 1%). Sharpe ratios are per period unless a key says "ann".
"""
from itertools import combinations
from math import comb

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests


# --- shared helper: identical copy in factor_risk, tsa, econ and backtest_checks (tests enforce it) ---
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
# --- end shared helper ---


def _clean(x, *others):
    """Drop rows where any input is NaN; keeps arrays aligned."""
    df = pd.DataFrame({i: np.asarray(v) for i, v in enumerate((x,) + others)}).dropna()
    out = [df[i].to_numpy() for i in df.columns]
    out[0] = out[0].astype(float)
    return out if others else out[0]


def merge_events(times, gap):
    """Cluster ids: observations whose times are within `gap` of the previous one share an event.

    times: datetimes or numbers, any order. gap: same unit ('3D' for datetimes). Chains: a run
    of closely spaced trades is ONE event however long it gets.
    """
    t = pd.Series(np.asarray(times))
    if not pd.api.types.is_numeric_dtype(t):
        t, gap = pd.to_datetime(t), pd.Timedelta(gap)
    s = t.sort_values(kind="stable")
    ids = (s.diff() > gap).cumsum()
    return ids.sort_index().to_numpy()


def mean_test(x, clusters=None, serial=False, horizon=1, null=0.0, conf=0.95, n_flip=9999, seed=0):
    """Test mean(x) = null.

    clusters: label per observation (event, week, crash...) -> cluster-robust SE, t(G-1).
    serial=True: x is an evenly spaced time series -> autocorrelation-robust (EWC) SE.
    neither: plain t-test, only right if observations are independent.
    With clusters, also returns p_signflip: flips the sign of whole clusters; trust it over
    the t p-value when there are fewer than ~30 clusters. Its floor is 2/2^G.
    """
    if clusters is not None and serial:
        raise ValueError("choose clusters or serial, not both; cluster by time block instead")
    if clusters is not None:
        x, clusters = _clean(x, clusters)
    else:
        x = _clean(x)
    n = len(x)
    e = x - null
    m = e.mean()
    out = {"mean": x.mean(), "n": n}
    if clusters is not None:
        codes = pd.factorize(clusters)[0]
        G = codes.max() + 1
        if G < 2:
            raise ValueError("one cluster: no information about sampling error")
        s = np.bincount(codes, weights=e - m, minlength=G)
        se = np.sqrt(G / (G - 1) * (s ** 2).sum()) / n
        df = G - 1
        tot = np.bincount(codes, weights=e, minlength=G)
        rng = np.random.default_rng(seed)
        if G <= 13:
            signs = np.array(np.meshgrid(*[[-1, 1]] * G)).reshape(G, -1).T
            hits = np.abs(signs @ tot) >= abs(tot.sum()) - 1e-12 * np.abs(tot).sum()
            p_flip = hits.mean()
        else:
            signs = rng.choice([-1.0, 1.0], size=(n_flip, G))
            hits = np.abs(signs @ tot) >= abs(tot.sum()) - 1e-12 * np.abs(tot).sum()
            p_flip = (1 + hits.sum()) / (1 + n_flip)
        out.update(method="cluster", n_clusters=int(G), p_signflip=float(p_flip))
    elif serial:
        lrv, df = _ewc(e, horizon)
        se = np.sqrt(lrv[0, 0] / n)
        out["method"] = "serial (EWC)"
    else:
        se, df = e.std(ddof=1) / np.sqrt(n), n - 1
        out["method"] = "iid"
    t = m / se
    h = stats.t.ppf(0.5 + conf / 2, df) * se
    out.update(se=se, t=t, df=int(df), p=2 * stats.t.sf(abs(t), df), ci=(x.mean() - h, x.mean() + h))
    return out


def diff_test(a, b, clusters_a=None, clusters_b=None, conf=0.95):
    """mean(a) - mean(b). Clusters may be shared across groups (same crash in both)."""
    y = np.r_[np.asarray(a, float), np.asarray(b, float)]
    d = np.r_[np.ones(len(a)), np.zeros(len(b))]
    if (clusters_a is None) != (clusters_b is None):
        raise ValueError("give clusters for both groups or neither")
    if clusters_a is None:
        r = stats.ttest_ind(_clean(a), _clean(b), equal_var=False)
        return {"diff": np.nanmean(a) - np.nanmean(b), "ci": tuple(map(float, r.confidence_interval(conf))), "t": r.statistic,
                "p": r.pvalue, "df": r.df, "method": "Welch"}
    y, d, c = _clean(y, d, np.r_[np.asarray(clusters_a, object), np.asarray(clusters_b, object)])
    X = np.c_[np.ones(len(y)), d.astype(float)]
    XtX = np.linalg.inv(X.T @ X)
    beta = XtX @ X.T @ y
    u = (y - X @ beta)[:, None] * X
    codes = pd.factorize(c)[0]
    G = codes.max() + 1
    S = np.zeros((G, 2))
    np.add.at(S, codes, u)
    n = len(y)
    V = XtX @ (S.T @ S) @ XtX * G / (G - 1) * (n - 1) / (n - 2)
    t = beta[1] / np.sqrt(V[1, 1])
    h = stats.t.ppf(.5 + conf / 2, G - 1) * np.sqrt(V[1, 1])
    return {"diff": beta[1], "ci": (float(beta[1] - h), float(beta[1] + h)), "t": t, "p": 2 * stats.t.sf(abs(t), G - 1), "df": int(G - 1),
            "method": "cluster", "n_clusters": int(G)}


def group_test(x, groups, clusters=None, serial=False):
    """Do the means differ between 2 or more groups (weekdays, coins, regimes)? The ANOVA F-test in
    its Welch form, so groups may differ in size and variance.

    clusters: observations sharing an event. If each cluster sits in one group, every cluster
    counts once (Welch on cluster totals); if clusters span groups (the same day traded in all
    coins), a cluster-robust F. serial=True: x is ONE evenly spaced series in time order and groups
    label its periods (weekday, regime, before/after). pairs: which groups differ, Holm-corrected; read it only if p is
    small. kruskal_p (independent data only) asks about ranks, not means.
    """
    if clusters is not None and serial:
        raise ValueError("choose clusters or serial, not both")
    own = clusters is None
    x, g, c = _clean(x, groups, np.arange(len(np.asarray(x))) if own else clusters)
    k, names = pd.factorize(g, sort=True)
    c = pd.factorize(c)[0]
    K, G = len(names), c.max() + 1
    size = np.bincount(k)
    mean = np.bincount(k, weights=x) / size
    infl = np.zeros((G, K))
    np.add.at(infl, (c, k), (x - mean[k]) / size[k])
    present = np.zeros((G, K), bool)
    present[c, k] = True
    Gk = present.sum(0)
    if K < 2 or (Gk < 2).any():
        raise ValueError("need 2+ groups with 2+ independent clusters in each")
    infl *= np.sqrt(Gk / (Gk - 1))
    if serial:
        lrv, G = _ewc(infl)                           # G: independent pieces of information
        V = lrv * len(x)
    else:
        V = infl.T @ infl
    nested = not serial and (present.sum(1) == 1).all()
    if nested:
        w = 1 / np.diag(V)
        lam = ((1 - w / w.sum()) ** 2 / (Gk - 1)).sum()
        F = (w * (mean - (w * mean).sum() / w.sum()) ** 2).sum() / (K - 1) / (1 + 2 * (K - 2) / (K ** 2 - 1) * lam)
        df = (K - 1, (K ** 2 - 1) / (3 * lam))
    else:
        if G <= K:
            raise ValueError("too little independent data for this many groups")
        C = np.c_[-np.ones(K - 1), np.eye(K - 1)]
        d = C @ mean
        q = K - 1
        nu = G if serial else G - 1
        F = d @ np.linalg.solve(C @ V @ C.T, d) * (nu - q + 1) / (nu * q)
        df = (q, nu - q + 1)
    rows = []
    for i in range(K):
        for j in range(i):
            v = V[i, i] + V[j, j] - 2 * V[i, j]
            nu = v ** 2 / (V[i, i] ** 2 / (Gk[i] - 1) + V[j, j] ** 2 / (Gk[j] - 1)) if nested else G if serial else G - 1
            t = (mean[i] - mean[j]) / np.sqrt(v)
            rows.append({"a": names[i], "b": names[j], "diff": mean[i] - mean[j], "p": 2 * stats.t.sf(abs(t), nu)})
    pairs = pd.DataFrame(rows)
    pairs["p_holm"] = multipletests(pairs["p"], method="holm")[1]
    out = {"F": float(F), "df": tuple(map(float, df)), "p": float(stats.f.sf(F, *df)),
           "groups": pd.DataFrame({"mean": mean, "n": size, "n_clusters": Gk}, index=names),
           "pairs": pairs.sort_values("p").reset_index(drop=True),
           "method": "serial F (EWC)" if serial else "Welch ANOVA" if own else "Welch ANOVA on clusters" if nested else "cluster-robust F"}
    if own and not serial:
        out["kruskal_p"] = float(stats.kruskal(*[x[k == i] for i in range(K)]).pvalue)
    return out


def volatility_test(x, groups, clusters=None, serial=False):
    """Is one group (strategy, coin, period) more volatile? Brown-Forsythe: group_test on the
    distance from the group median. The classic variance-ratio F-test and Bartlett reject on fat
    tails alone. Two PERIODS of one series: volatility comes in spells, so pass blocks of about 100
    observations as clusters (np.arange(n) // 100); on simulated daily GARCH returns blocks of 25
    gave 21% false alarms, 100 gave 6%. Weekdays or hours: serial=True. Same dates in both series: use
    mean_test(abs(a - median(a)) - abs(b - median(b)), serial=True)."""
    x, g, c = _clean(x, groups, np.arange(len(np.asarray(x))) if clusters is None else clusters)
    s = pd.Series(x).groupby(g)
    out = group_test(np.abs(x - s.transform("median").to_numpy()), g, None if clusters is None else c, serial)
    out.pop("kruskal_p", None)
    out["groups"] = out["groups"].rename(columns={"mean": "mean_abs_dev"}).assign(sd=s.std())
    out["method"] = "Brown-Forsythe, " + out["method"]
    return out


def rate_test(a, b, clusters_a=None, clusters_b=None):
    """Is one win rate higher than another? a, b: 0/1 per trade, or a (wins, total) tuple when the
    trades are independent. Score test, Newcombe interval; cluster-robust with clusters.
    A higher win rate is not a better strategy: compare mean P&L with diff_test for that."""
    if clusters_a is not None or clusters_b is not None:
        if isinstance(a, tuple) or isinstance(b, tuple):
            raise ValueError("clusters need the 0/1 result of every trade, not totals")
        out = diff_test(a, b, clusters_a, clusters_b)
        return {"rate_a": float(np.nanmean(np.asarray(a, float))), "rate_b": float(np.nanmean(np.asarray(b, float))), **out}
    from statsmodels.stats.proportion import confint_proportions_2indep, test_proportions_2indep
    (ka, na), (kb, nb) = [v if isinstance(v, tuple) else (int(_clean(v).sum()), len(_clean(v))) for v in (a, b)]
    if not (0 <= ka <= na and 0 <= kb <= nb and na and nb):
        raise ValueError("wins must lie between 0 and the total")
    if ka + kb in (0, na + nb):
        return {"rate_a": ka / na, "rate_b": kb / nb, "diff": 0.0, "p": 1.0, "method": "score", "ci": (np.nan, np.nan)}
    r = test_proportions_2indep(ka, na, kb, nb, method="score", compare="diff", correction=False)
    ci = confint_proportions_2indep(ka, na, kb, nb, method="newcomb", compare="diff")
    return {"rate_a": ka / na, "rate_b": kb / nb, "diff": ka / na - kb / nb, "ci": tuple(map(float, ci)),
            "p": float(r.pvalue), "n": (int(na), int(nb)), "method": "score"}


def table_test(rows, cols, clusters=None, reps=9999, seed=0):
    """Are two categories related (exit reason by coin, outcome by weekday)? Chi-square, with the
    p-value from shuffling when any expected count is under 5. One label per observation.

    clusters: whole clusters are shuffled, which needs one of the two labels to be constant within
    each cluster. cramers_v: strength, 0 to 1. excess: standardised residuals, beyond +-3 is where
    the relation sits."""
    d = pd.DataFrame({"r": np.asarray(rows), "c": np.asarray(cols)})
    d["k"] = np.arange(len(d)) if clusters is None else np.asarray(clusters)
    d = d.dropna()
    r, rn = pd.factorize(d["r"], sort=True)
    c, cn = pd.factorize(d["c"], sort=True)
    if len(rn) < 2 or len(cn) < 2:
        raise ValueError("each label needs 2+ categories")
    tab = np.zeros((len(rn), len(cn)))
    np.add.at(tab, (r, c), 1)
    n = tab.sum()
    pr, pc = tab.sum(1, keepdims=True) / n, tab.sum(0, keepdims=True) / n
    exp = n * pr * pc
    chi = float(((tab - exp) ** 2 / exp).sum())
    df = (len(rn) - 1) * (len(cn) - 1)
    out = {"chi2": chi, "df": df, "cramers_v": float(np.sqrt(chi / n / min(len(rn) - 1, len(cn) - 1)))}
    if clusters is None and exp.min() >= 5:
        out.update(p=float(stats.chi2.sf(chi, df)), method="chi-square")
    else:
        k = pd.factorize(d["k"])[0]
        G = k.max() + 1
        fixed, other, m = (r, c, len(rn)), (c, r, len(cn)), None
        for lab, oth, m in (fixed, other):
            if (pd.Series(lab).groupby(k).nunique() == 1).all():
                break
        else:
            raise ValueError("both labels vary within clusters, so shuffling clusters is not possible: "
                             "use one row per cluster, or group_test on a 0/1 outcome with clusters")
        O = oth.max() + 1
        counts = np.zeros((G, O))
        np.add.at(counts, (k, oth), 1)
        label = np.zeros(G, int)
        label[k] = lab
        rng, hits = np.random.default_rng(seed), 0
        for _ in range(reps):
            t = np.zeros((m, O))
            np.add.at(t, rng.permutation(label), counts)
            e = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / n
            hits += ((t - e) ** 2 / e).sum() >= chi * (1 - 1e-12)
        out.update(p=(1 + hits) / (1 + reps), method="shuffled labels" if clusters is None else "shuffled clusters", n_clusters=int(G))
    res = (tab - exp) / np.sqrt(exp * (1 - pr) * (1 - pc))
    return {**out, "table": pd.DataFrame(tab.astype(int), rn, cn), "excess": pd.DataFrame(res, rn, cn)}


def permutation_test(a, b, clusters_a=None, clusters_b=None, reps=9999, seed=0):
    """mean(a) = mean(b) by reshuffling who belongs to which group: no normality assumed, best
    with few observations. Shuffles whole clusters if given. The t-statistic is shuffled, not the
    raw difference, so unequal variances do not cause false alarms in larger samples. With few
    clusters p cannot go below smallest_possible_p, whatever the data say."""
    if (clusters_a is None) != (clusters_b is None):
        raise ValueError("give clusters for both groups or neither")
    parts = []
    for v, c in ((a, clusters_a), (b, clusters_b)):
        v, c = _clean(v, np.arange(len(np.asarray(v))) if c is None else c)
        g = pd.Series(v).groupby(c)
        parts.append((g.sum(), g.size()))
    if clusters_a is not None and len(parts[0][0].index.intersection(parts[1][0].index)):
        raise ValueError("a cluster is in both groups: use diff_test, which handles shared clusters")
    s, n = np.r_[parts[0][0], parts[1][0]].astype(float), np.r_[parts[0][1], parts[1][1]].astype(float)
    A, G = len(parts[0][0]), len(s)
    if min(A, G - A) < 2:
        raise ValueError("need 2+ independent clusters in each group")
    s = s - s.sum() / n.sum() * n                     # same t, better rounding

    def tstat(L):
        d, v = 0.0, 0.0
        for M, sign in ((L, 1), (1 - L, -1)):
            N, k = M @ n, M.sum(1)
            m = M @ s / N
            d = d + sign * m
            v = v + k / (k - 1) * np.maximum(M @ s ** 2 - 2 * m * (M @ (s * n)) + m ** 2 * (M @ n ** 2), 0) / N ** 2
        return np.where(np.abs(d) < 1e-14 * np.abs(s).sum(), 0.0, d / np.sqrt(np.maximum(v, 1e-300)))
    t = tstat((np.arange(G) < A).astype(float)[None])[0]
    ways = comb(G, A)
    if ways <= 20000:
        L = np.zeros((ways, G))
        idx = np.array(list(combinations(range(G), A)))
        L[np.arange(ways)[:, None], idx] = 1
        p = float((np.abs(tstat(L)) >= abs(t) * (1 - 1e-9)).mean())
        floor = (2 if 2 * A == G else 1) / ways
    else:
        rng, hits = np.random.default_rng(seed), 0
        for k in np.diff(np.r_[np.arange(0, reps, 1000), reps]):
            L = (rng.random((k, G)).argsort(1) < A).astype(float)
            hits += (np.abs(tstat(L)) >= abs(t) * (1 - 1e-9)).sum()
        p, floor = float((1 + hits) / (1 + reps)), 1 / (1 + reps)
    return {"diff": float(parts[0][0].sum() / parts[0][1].sum() - parts[1][0].sum() / parts[1][1].sum()), "t": float(t),
            "p": p, "smallest_possible_p": floor, "n_clusters": (A, G - A)}


def correlation_test(x, y, method="spearman", serial=False, clusters=None, conf=0.95):
    """Is a correlation real? Robust to autocorrelation (serial=True), shared events (clusters) and
    to volatility moving in both series, which the textbook p-value is not. spearman by default:
    one crash can make a Pearson correlation. Prices or other trending levels: use changes."""
    if clusters is not None and serial:
        raise ValueError("choose clusters or serial, not both")
    x, y, c = _clean(x, y, np.arange(len(np.asarray(x))) if clusters is None else clusters)
    y, n = y.astype(float), len(x)
    if method == "spearman":
        ux, uy = stats.rankdata(x), stats.rankdata(y)
    elif method == "pearson":
        ux, uy = x, y
    else:
        raise ValueError(method)
    if ux.std() == 0 or uy.std() == 0:
        raise ValueError("a constant series has no correlation")
    zx, zy = (ux - ux.mean()) / ux.std(), (uy - uy.mean()) / uy.std()
    r = float((zx * zy).mean())
    if method == "pearson":
        infl = zx * zy - r / 2 * (zx ** 2 + zy ** 2)
    else:                                             # each point also moves everybody else's rank
        def shift(v, other, sd):
            o = np.argsort(v, kind="stable")
            tail = np.r_[np.cumsum(other[o][::-1])[::-1], 0.0]
            return (tail[np.searchsorted(v[o], v, "left")] + tail[np.searchsorted(v[o], v, "right")]) / 2 / sd
        infl = zx * zy + shift(x, zy, ux.std()) + shift(y, zx, uy.std())
    infl = infl - infl.mean()
    if serial:
        lrv, df = _ewc(infl)
        var = lrv[0, 0] / n
    else:
        s = np.bincount(pd.factorize(c)[0], weights=infl)
        df = len(s) - 1
        if df < 2:
            raise ValueError("too few clusters")
        var = len(s) / df * (s ** 2).sum() / n ** 2
    rc = np.clip(r, -1 + 1e-12, 1 - 1e-12)
    z, se = np.arctanh(rc), np.sqrt(var) / (1 - rc ** 2)
    h = stats.t.ppf(.5 + conf / 2, df) * se
    out = {"r": r, "ci": (float(np.tanh(z - h)), float(np.tanh(z + h))), "p": float(2 * stats.t.sf(abs(z / se), df)) if se > 0 else 0.0,
           "n": n, "df": int(df), "method": method + (", serial" if serial else ", clusters" if clusters is not None else "")}
    ac = [pd.Series(v).autocorr() for v in (x, y)] if n > 20 and clusters is None else [0, 0]
    if min(ac) > .97:
        out["warning"] = "both series trend like price levels: correlation is meaningless, use changes"
    elif not serial and min(ac) > .1:
        out["warning"] = "both series are autocorrelated: use serial=True"
    return out


def effective_n(x, clusters=None, serial=False):
    """How many INDEPENDENT observations x is worth when estimating its mean.

    clusters: ANOVA intraclass correlation -> design effect for unequal clusters.
    serial: variance / long-run variance.
    """
    if clusters is None and not serial:
        raise ValueError("say how observations depend: clusters=... or serial=True")
    if clusters is None:
        x = _clean(x)
        lrv, _ = _ewc(x)
        return {"n": len(x), "n_eff": min(len(x) * x.var(ddof=1) / lrv[0, 0], len(x))}
    x, clusters = _clean(x, clusters)
    n = len(x)
    g = pd.Series(x).groupby(pd.factorize(clusters)[0])
    size, mu = g.size().to_numpy(), g.mean().to_numpy()
    G = len(size)
    if G < 2 or G == n:
        return {"n": n, "n_clusters": G, "icc": np.nan, "n_eff": float(G)}
    msb = (size * (mu - x.mean()) ** 2).sum() / (G - 1)
    msw = g.apply(lambda s: ((s - s.mean()) ** 2).sum()).sum() / (n - G)
    n0 = (n - (size ** 2).sum() / n) / (G - 1)
    icc = float(np.clip((msb - msw) / (msb + (n0 - 1) * msw), 0, 1))
    deff = 1 + ((size ** 2).sum() / n - 1) * icc
    return {"n": n, "n_clusters": G, "icc": icc, "design_effect": deff, "n_eff": n / deff}


def bootstrap_ci(x, stat=np.mean, clusters=None, block=None, reps=4000, conf=0.95, seed=0):
    """Percentile CI for any statistic. clusters -> resample whole clusters; otherwise the
    stationary bootstrap with mean block length `block` (None = Politis-White automatic).
    stat takes a 1-D array. Not valid for max/min-type statistics."""
    rng = np.random.default_rng(seed)
    if clusters is not None:
        x, clusters = _clean(x, clusters)
        codes = pd.factorize(clusters)[0]
        groups = [np.flatnonzero(codes == k) for k in range(codes.max() + 1)]
        G = len(groups)
        draws = [stat(x[np.concatenate([groups[k] for k in rng.integers(0, G, G)])]) for _ in range(reps)]
        info = {"n_clusters": G}
    else:
        from arch.bootstrap import StationaryBootstrap, optimal_block_length
        x = _clean(x)
        if block is None:
            block = max(1.0, float(optimal_block_length(x)["stationary"].iloc[0]))
        bs = StationaryBootstrap(block, x, seed=np.random.default_rng(seed))
        draws = [stat(d[0][0]) for d in bs.bootstrap(reps)]
        info = {"block": float(block)}
    lo, hi = np.quantile(draws, [(1 - conf) / 2, (1 + conf) / 2])
    return {"stat": float(stat(x)), "ci": (float(lo), float(hi)), "se": float(np.std(draws, ddof=1)),
            "share_below_0": float(np.mean(np.asarray(draws) <= 0)), **info}


def _sr_influence(r):
    z = (r - r.mean()) / r.std()
    return z - r.mean() / r.std() / 2 * (z ** 2 - 1)


def sharpe_test(r, periods_per_year, benchmark_ann=0.0, serial=True, conf=0.95):
    """Sharpe ratio with a standard error valid under fat tails, skew and (serial=True)
    autocorrelation. r: excess returns per period. The simple formula sqrt((1+SR^2/2)/T)
    is too small for crash-buying or option-selling P&L; this one is not."""
    r = _clean(r)
    T, sr, b = len(r), r.mean() / r.std(ddof=1), benchmark_ann / np.sqrt(periods_per_year)
    psi = _sr_influence(r)
    if serial:
        lrv, df = _ewc(psi)
        se = np.sqrt(lrv[0, 0] / T)
    else:
        se, df = np.sqrt((psi ** 2).mean() / (T - 1)), T - 1
    k = np.sqrt(periods_per_year)
    t = (sr - b) / se
    h = stats.t.ppf(0.5 + conf / 2, df) * se
    return {"sharpe_ann": sr * k, "se_ann": se * k, "ci_ann": ((sr - h) * k, (sr + h) * k), "t": t,
            "p_two_sided": 2 * stats.t.sf(abs(t), df), "prob_above_benchmark": stats.t.cdf(t, df),
            "T": T, "years": T / periods_per_year}


def sharpe_diff_test(r1, r2, periods_per_year):
    """Are two Sharpe ratios on the SAME dates different? (delta method, as Ledoit-Wolf 2008)"""
    r1, r2 = _clean(r1, r2)
    s1, s2 = r1.mean() / r1.std(ddof=1), r2.mean() / r2.std(ddof=1)
    lrv, df = _ewc(_sr_influence(r1) - _sr_influence(r2))
    t = (s1 - s2) / np.sqrt(lrv[0, 0] / len(r1))
    k = np.sqrt(periods_per_year)
    return {"sharpe1_ann": s1 * k, "sharpe2_ann": s2 * k, "diff_ann": (s1 - s2) * k, "t": t,
            "p": 2 * stats.t.sf(abs(t), df)}


def adjust_pvalues(pvals, method="holm", alpha=0.05):
    """Multiple-testing correction. holm: any false positive is costly. fdr_bh: screening, some
    false hits tolerated. fdr_by: like bh, valid under any dependence between tests."""
    p = pd.Series(pvals, dtype=float)
    ok = p.notna()
    out = pd.DataFrame({"p": p, "p_adj": np.nan, "significant": False})
    rej, adj, *_ = multipletests(p[ok], alpha=alpha, method=method)
    out.loc[ok, "p_adj"], out.loc[ok, "significant"] = adj, rej
    return out


def years_needed(sharpe_ann, power=0.8, alpha=0.05, benchmark_ann=0.0):
    """Years of data to detect a true annual Sharpe with a two-sided test (iid returns)."""
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return (z / (sharpe_ann - benchmark_ann)) ** 2


def trades_needed(mean, sd, power=0.8, alpha=0.05, design_effect=1.0):
    """Trades to detect a true mean P&L per trade; multiply by effective_n()['design_effect']."""
    n = 2.0
    for _ in range(100):
        new = ((stats.t.ppf(1 - alpha / 2, max(n - 1, 1)) + stats.norm.ppf(power)) * sd / mean) ** 2
        n, done = new, abs(new - n) < 1e-6
        if done:
            break
    return int(np.ceil(n * design_effect))


def min_detectable_mean(sd, n_eff, power=0.8, alpha=0.05):
    """Smallest true mean this much data would usually catch. Report it beside every
    'not significant', so absence of evidence is not read as evidence of absence."""
    return (stats.t.ppf(1 - alpha / 2, n_eff - 1) + stats.norm.ppf(power)) * sd / np.sqrt(n_eff)


def placebo_pvalue(actual, placebo, side="greater"):
    """p-value of an actual result among placebo results; never exactly 0."""
    q = np.asarray(placebo, float)
    if np.isnan(q).any():
        raise ValueError("placebo runs contain NaN: fix them, do not drop them")
    k = {"greater": q >= actual, "less": q <= actual,
         "two-sided": np.abs(q - q.mean()) >= abs(actual - q.mean())}[side].sum()
    return {"p": (1 + k) / (1 + len(q)), "placebo_mean": q.mean(), "placebo_p95": np.quantile(q, 0.95),
            "n_placebo": len(q)}


# ---------- was the right test used? ----------
def audit_assumptions(x, times=None, holding=None, claimed_p=None):
    """What a plain t-test on x would get wrong, and the p-value from a suitable test.

    x in time order. times + holding (same units; numbers or datetimes and '3D'): trades whose
    holding periods overlap are not independent and are clustered. Returns findings,
    the recommended test and its p next to the naive one."""
    from statsmodels.stats.diagnostic import acorr_ljungbox
    v = _clean(x)
    n = len(v)
    lag = [max(1, min(10, n // 5))]
    out = {"n": n, "naive_p": stats.ttest_1samp(v, 0).pvalue, "autocorr_p": acorr_ljungbox(v, lags=lag)["lb_pvalue"].iloc[0],
           "vol_cluster_p": acorr_ljungbox((v - v.mean()) ** 2, lags=lag)["lb_pvalue"].iloc[0], "skew": stats.skew(v),
           "kurtosis": stats.kurtosis(v, fisher=False), "biggest_share": np.abs(v).max() / np.abs(v).sum()}
    find, ids = [], None
    if times is not None and holding is not None:
        if len(np.asarray(x)) != n:
            raise ValueError("drop NaN trades before passing times")
        ids = merge_events(times, holding)
        g = len(np.unique(ids))
        if g < n:
            find.append(f"{n} trades overlap into {g} separate events: count events, not trades")
        else:
            ids = None
    if ids is not None and len(np.unique(ids)) > 1:
        a = mean_test(v, clusters=ids)
        small = a["n_clusters"] < 30
        out.update(recommended="mean_test(clusters=events)" + (" p_signflip" if small else ""), robust_p=a["p_signflip"] if small else a["p"])
    elif ids is not None:
        out.update(recommended="none: a single event cannot be tested", robust_p=np.nan)
    elif out["autocorr_p"] < .05:
        find.append("autocorrelated: independent-sample tests overstate or understate significance")
        a = mean_test(v, serial=True)
        out.update(recommended="mean_test(serial=True)", robust_p=a["p"])
    else:
        out.update(recommended="mean_test()", robust_p=mean_test(v)["p"])
    if n < 30 * max(1.0, out["skew"] ** 2) and abs(out["skew"]) > 1:
        find.append("strong skew for this sample size: t-tests misfire, prefer bootstrap_ci() and look for unseen losses")
    if out["biggest_share"] > .25:
        find.append("one observation carries over a quarter of all P&L movement: the result is that observation")
    if claimed_p is not None and np.isfinite(out["robust_p"]) and (claimed_p < .05) != (out["robust_p"] < .05):
        find.append(f"conclusion changes: claimed p {claimed_p:.3g}, suitable test {out['robust_p']:.3g}")
    out["findings"] = find or ["no violation detected"]
    return out


def false_positive_rate(test_fn, x, clusters=None, block=None, reps=500, alpha=0.05, seed=0):
    """Direct check of ANY test on data shaped like yours: remove the mean, resample keeping the
    dependence (whole clusters, or blocks), count how often the test still cries 'significant'.
    test_fn(sample) -> p, or test_fn(sample, clusters) when clusters are given. Far above alpha =
    the test is unfit for this data, whatever its name."""
    rng = np.random.default_rng(seed)
    hits = 0
    if clusters is not None:
        x, clusters = _clean(x, clusters)
        codes = pd.factorize(clusters)[0]
        G = codes.max() + 1
        groups = [np.flatnonzero(codes == k) for k in range(G)]
        z = x - x.mean()
        for _ in range(reps):
            pick = rng.integers(0, G, G)
            # random signs keep the null exact although cluster sizes vary between resamples
            sg = rng.choice([-1.0, 1.0], G)
            s = np.concatenate([z[groups[k]] * sg[i] for i, k in enumerate(pick)])
            c = np.concatenate([np.full(len(groups[k]), i) for i, k in enumerate(pick)])
            hits += test_fn(s, c) < alpha
    else:
        from arch.bootstrap import optimal_block_length
        z = _clean(x)
        z = z - z.mean()
        T = len(z)
        b = int(np.ceil(block or max(1.0, 2 * float(optimal_block_length(z)["circular"].iloc[0]))))
        for _ in range(reps):
            i = (rng.integers(0, T, int(np.ceil(T / b)))[:, None] + np.arange(b)).ravel()[:T] % T
            hits += test_fn(z[i]) < alpha
    k = int(hits)
    ci = stats.binomtest(k, reps).proportion_ci(method="wilson")
    return {"false_positive_rate": k / reps, "ci": (ci.low, ci.high), "nominal": alpha, "fit_for_purpose": bool(ci.low <= alpha)}
