"""Regression that survives real data, and cause versus correlation."""
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats


# --- shared helper: identical copy in stat_tests.py (tests enforce it) ---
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


def _xy(y, X):
    X = pd.DataFrame(X).reset_index(drop=True)
    X.columns = X.columns.map(str)
    d = pd.concat([pd.Series(np.asarray(y, float), name="_y"), X.astype(float)], axis=1).dropna()
    return d["_y"], sm.add_constant(d[X.columns], has_constant="add")


def diagnose(y, X, ordered=True, lags=10):
    """What is wrong with plain OLS here, and which standard errors to use. ordered=True: rows are a
    time series. Heteroskedasticity and autocorrelation spoil the ERRORS, not the coefficients;
    a wrong functional form or an omitted cause spoils the coefficients, and no robust error fixes that."""
    from statsmodels.stats.diagnostic import acorr_breusch_godfrey, het_breuschpagan, het_white, linear_reset
    from statsmodels.stats.outliers_influence import OLSInfluence, variance_inflation_factor
    y, X = _xy(y, X)
    f = sm.OLS(y, X).fit()
    # White's test sees noise that grows with |x|, which Breusch-Pagan misses; too many terms for wide X
    het = het_white if X.shape[1] <= 7 else het_breuschpagan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        bg = acorr_breusch_godfrey(f, nlags=lags)[1] if ordered else np.nan
    out = {"het_p": het(f.resid, X)[1], "autocorr_p": bg,
           "reset_p": float(linear_reset(f, power=3, use_f=True, cov_type="HC3").pvalue),
           "residual_kurtosis": float(stats.kurtosis(f.resid, fisher=False)),
           "vif": {c: float(variance_inflation_factor(X.to_numpy(), i)) for i, c in enumerate(X.columns) if c != "const"} if X.shape[1] > 2 else {}}
    cook = OLSInfluence(f).cooks_distance[0]
    i = int(np.argmax(cook))
    drop = sm.OLS(y.drop(y.index[i]), X.drop(X.index[i])).fit()
    out["most_influential"] = {"row": int(y.index[i]), "cook": float(cook.iloc[i] if hasattr(cook, "iloc") else cook[i]), "coef_without_it": drop.params.drop("const").to_dict()}
    n = []
    if ordered and out["autocorr_p"] < .05:
        n.append("autocorrelated residuals: se='hac'")
    elif out["het_p"] < .05:
        n.append("heteroskedastic: se='hc3'")
    if out["reset_p"] < .05:
        n.append("wrong functional form: coefficients themselves are suspect (nonlinearity, missing interaction)")
    if any(v > 10 for v in out["vif"].values()):
        n.append("collinear regressors: individual coefficients are unstable, their joint fit is not")
    if ordered:
        for c in X.columns.drop("const"):
            if y.autocorr() > .97 and X[c].autocorr() > .97:
                n.append(f"y and {c} are both near unit root: likely SPURIOUS regression, use differences or cointegration")
    return {**out, "notes": n or ["no violation detected"]}


def regress(y, X, se="hc3", clusters=None, lags=None):
    """OLS with a stated error type: 'hc3' (independent rows), 'hac' (time series), 'cluster'."""
    if (se == "cluster") != (clusters is not None):
        raise ValueError("clusters and se='cluster' go together")
    if clusters is not None:
        d = pd.DataFrame(X).reset_index(drop=True).assign(_c=pd.factorize(np.asarray(clusters))[0])
        ok = d.notna().all(axis=1).to_numpy() & np.isfinite(np.asarray(y, float))
        y, X, g = np.asarray(y, float)[ok], d.loc[ok].drop(columns="_c"), d.loc[ok, "_c"].to_numpy()
    y, X = _xy(y, X)
    if se == "hac":
        kw = {"cov_type": "HAC", "cov_kwds": {"maxlags": lags or int(np.ceil(1.3 * len(y) ** .5)), "use_correction": True}}
    elif se == "cluster":
        kw = {"cov_type": "cluster", "cov_kwds": {"groups": g}}
    elif se == "hc3":
        kw = {"cov_type": "HC3"}
    else:
        raise ValueError(se)
    f = sm.OLS(y, X).fit(use_t=True, **kw)
    return {"table": pd.DataFrame({"coef": f.params, "se": f.bse, "t": f.tvalues, "p": f.pvalues}), "r2": f.rsquared, "n": int(f.nobs)}


def joint_test(y, X, names=None, se="hac", clusters=None):
    """F-test: do these columns of X matter TOGETHER? names=None tests all of them. Needed when
    regressors are correlated: each t can be small while the group matters. Same se choices as
    regress; 'hac' here uses a cosine long-run variance with matching F critical values, because
    the usual Newey-West F gives many false alarms; 'cluster' uses the jackknife. classic_p: the textbook F, for comparison."""
    if (se == "cluster") != (clusters is not None):
        raise ValueError("clusters and se='cluster' go together")
    if clusters is not None:
        clusters = np.asarray(clusters)
        y = np.where(pd.isna(clusters), np.nan, np.asarray(y, float))
    y, X = _xy(y, X)
    names = [c for c in X.columns if c != "const"] if names is None else [str(c) for c in ([names] if isinstance(names, str) else names)]
    if set(names) - set(X.columns):
        raise ValueError(f"not in X: {set(names) - set(X.columns)}")
    pos, q = [X.columns.get_loc(c) for c in names], len(names)
    M, v = X.to_numpy(), y.to_numpy()
    n, k = M.shape
    if np.linalg.matrix_rank(M) < k:
        raise ValueError("columns of X are exact combinations of each other: drop one")
    A = np.linalg.inv(M.T @ M)
    b = A @ M.T @ v
    u = v - M @ b
    if se == "hac":
        lrv, B = _ewc(M * u[:, None])
        V, scale, df2 = A @ lrv @ A * n, (B - q + 1) / B, B - q + 1
    elif se == "hc3":
        Z = M * (u / (1 - ((M @ A) * M).sum(1)))[:, None]
        V, scale, df2 = A @ Z.T @ Z @ A, 1.0, n - k
    elif se == "cluster":
        g = pd.factorize(clusters[y.index])[0]
        G = g.max() + 1
        if G <= k:
            raise ValueError("fewer clusters than coefficients")
        # leave one cluster out at a time: usual cluster errors are too small when X varies by cluster
        D = np.array([np.linalg.lstsq(M[g != j], v[g != j], rcond=None)[0] - b for j in range(G)])
        V, scale, df2 = (G - 1) / G * D.T @ D, (G - q) / (G - 1), G - q
    else:
        raise ValueError(se)
    if df2 < 1:
        raise ValueError(f"testing {q} coefficients needs more independent data")
    F = b[pos] @ np.linalg.solve(V[np.ix_(pos, pos)], b[pos]) * scale / q
    rest = np.delete(M, pos, axis=1)
    ssr0, ssr1 = ((v - rest @ np.linalg.lstsq(rest, v, rcond=None)[0]) ** 2).sum(), (u ** 2).sum()
    Fc = (ssr0 - ssr1) / q / (ssr1 / (n - k))
    return {"tested": names, "F": float(F), "df": (q, int(df2)), "p": float(stats.f.sf(F, q, df2)),
            "r2_added": float((ssr0 - ssr1) / ((v - v.mean()) ** 2).sum()), "classic_F": float(Fc), "classic_p": float(stats.f.sf(Fc, q, n - k)), "n": n}


def iv_2sls(y, endog, instruments, exog=None):
    """Two-stage least squares, one endogenous regressor, heteroskedasticity-robust.

    first_stage_f under ~10 (safer: 100 for ordinary t-tests) = weak instrument: ignore the point
    estimate and use ar_ci (Anderson-Rubin), valid at any strength; it may be unbounded, which is
    the honest answer. overid_p (needs 2+ instruments) small = some instrument is invalid. A high
    value proves nothing. That an instrument affects y ONLY through endog is an argument you must
    make, never a test result."""
    d = pd.concat([pd.Series(np.asarray(y, float), name="y"), pd.Series(np.asarray(endog, float), name="x"),
                   pd.DataFrame(np.asarray(pd.DataFrame(instruments), float)).add_prefix("z")]
                  + ([] if exog is None else [pd.DataFrame(np.asarray(pd.DataFrame(exog), float)).add_prefix("w")]), axis=1).dropna()
    n = len(d)
    W = np.c_[np.ones(n), d.filter(regex="^w").to_numpy(float)]
    M = lambda v: v - W @ np.linalg.lstsq(W, v, rcond=None)[0]
    Y, Xx, Z = M(d["y"].to_numpy(float)), M(d["x"].to_numpy(float)), M(d.filter(regex="^z").to_numpy(float))
    kz, df = Z.shape[1], n - W.shape[1] - Z.shape[1]

    def wald(v):
        """Robust F that instruments jointly matter for v."""
        c = np.linalg.lstsq(Z, v, rcond=None)[0]
        e = v - Z @ c
        A = np.linalg.inv(Z.T @ Z)
        V = A @ (Z * e[:, None] ** 2).T @ Z @ A * n / df
        return float(c @ np.linalg.solve(V, c) / kz)
    P = Z @ np.linalg.lstsq(Z, Xx, rcond=None)[0]
    b = (P @ Y) / (P @ Xx)
    e = Y - b * Xx
    se = np.sqrt((P ** 2 * e ** 2).sum() * n / df) / (P @ Xx)
    ols = (Xx @ Y) / (Xx @ Xx)
    crit = stats.f.ppf(.95, kz, df)
    grid = b + np.linspace(-1, 1, 801) * max(20 * se, 1e-12)
    # wald(Y - g*Xx) for every g at once: its coefficients are linear and its variance quadratic in g
    C = np.linalg.lstsq(Z, np.c_[Y, Xx], rcond=None)[0]
    E, A = np.c_[Y, Xx] - Z @ C, np.linalg.inv(Z.T @ Z)
    S0, S1, S2 = (A @ (Z * w[:, None]).T @ Z @ A * n / df for w in (E[:, 0] ** 2, E[:, 0] * E[:, 1], E[:, 1] ** 2))
    c = C[:, 0] - grid[:, None] * C[:, 1]
    V = S0 - 2 * grid[:, None, None] * S1 + grid[:, None, None] ** 2 * S2
    inside = (c * np.linalg.solve(V, c[:, :, None])[:, :, 0]).sum(1) / kz <= crit
    ci = (np.nan, np.nan) if not inside.any() else (-np.inf if inside[0] else grid[inside][0], np.inf if inside[-1] else grid[inside][-1])
    v = Xx - P                                   # Wu-Hausman: does the first-stage residual matter?
    H = sm.OLS(Y, np.c_[Xx, v]).fit(cov_type="HC1")
    out = {"coef": b, "se": se, "p": 2 * stats.t.sf(abs(b / se), df), "ar_ci": tuple(map(float, ci)), "first_stage_f": wald(Xx),
           "ols_coef": ols, "endogeneity_p": float(H.pvalues[1]), "n": n}
    if kz > 1:                                   # Hansen J from two-step GMM
        S = (Z * e[:, None] ** 2).T @ Z / n
        Wt = np.linalg.inv(S)
        zx, zy = Z.T @ Xx / n, Z.T @ Y / n
        g = zy - zx * (zx @ Wt @ zy) / (zx @ Wt @ zx)
        out["overid_p"] = float(stats.chi2.sf(n * g @ Wt @ g, kz - 1))
    return out


def diff_in_diff(df, y, unit, time, treated, event_time):
    """Treated against control units before/after ONE common date: unit and time fixed effects,
    errors clustered by unit. pretrend_p tests whether groups already diverged before; a pass is
    weak comfort when there is little pre-data. Units treated at different dates need an estimator
    built for that: two-way fixed effects can even get the sign wrong."""
    d = df[[y, unit, time, treated]].dropna().copy()
    if d.groupby(unit)[treated].nunique().max() > 1:
        raise ValueError(f"'{treated}' must be constant per unit: 1 = ever treated")
    d["post"] = (d[time] >= event_time).astype(float)

    def within(c):
        v = c.astype(float)
        for _ in range(200):
            o = v
            v = v - v.groupby(d[unit]).transform("mean")
            v = v - v.groupby(d[time]).transform("mean")
            if (v - o).abs().max() < 1e-12:
                break
        return v

    def fit(cols, rows=None):
        nonlocal d
        keep = d
        d = d if rows is None else d[rows]
        X = np.column_stack([within(c.loc[d.index]) for c in cols])
        f = sm.OLS(within(d[y]), X).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d[unit])[0]}, use_t=True)
        d = keep
        return f
    f = fit([d[treated] * d["post"]])
    out = {"effect": float(f.params.iloc[0]), "se": float(f.bse.iloc[0]), "p": float(f.pvalues.iloc[0]), "ci": tuple(map(float, f.conf_int().iloc[0])),
           "n_units": d[unit].nunique(), "n_treated": int(d.groupby(unit)[treated].first().sum())}
    pre = d["post"] == 0
    if d.loc[pre, time].nunique() >= 3:
        tt = pd.Series(pd.factorize(d[time], sort=True)[0], d.index).astype(float)
        out["pretrend_p"] = float(fit([d[treated] * tt], pre).pvalues.iloc[0])
    return out


def event_study(returns, market, events, window=(0, 5), estimation=120, gap=10):
    """Average abnormal return around events (listings, unlocks, earnings). returns: dates x assets;
    events: [(asset, date)]. Market model estimated BEFORE each event. p uses event-DATE clusters
    on standardised returns, since events on one day share one shock. car_path shows the drift
    before the event: movement there means leakage or a mis-dated event."""
    idx, m = returns.index, pd.Series(market).reindex(returns.index).to_numpy(float)
    a, b = window
    rows, paths, skipped = [], [], []
    pre = min(5, gap)
    for asset, date in events:
        i = idx.searchsorted(date)
        r = returns[asset].to_numpy(float) if asset in returns else None
        lo = i - gap - estimation
        if r is None or lo < 0 or i + b >= len(idx) or i + a < 0:
            skipped.append((asset, date))
            continue
        e = slice(lo, i - gap)
        ok = np.isfinite(r[e]) & np.isfinite(m[e])
        w = np.arange(i - pre, i + b + 1)
        if ok.sum() < .8 * estimation or not (np.isfinite(r[w]) & np.isfinite(m[w])).all():
            skipped.append((asset, date))
            continue
        f = stats.linregress(m[e][ok], r[e][ok])
        ab = r - f.intercept - f.slope * m
        n, k = ok.sum(), b - a + 1
        s = np.sqrt((ab[e][ok] ** 2).sum() / (n - 2))
        mw = m[i + a:i + b + 1]
        sd = s * np.sqrt(k + k * k / n + ((mw - m[e][ok].mean()).sum()) ** 2 / ((m[e][ok] - m[e][ok].mean()) ** 2).sum())
        car = ab[i + a:i + b + 1].sum()
        rows.append({"asset": asset, "date": idx[i], "car": car, "scar": car / sd})
        paths.append(ab[w].cumsum())
    d = pd.DataFrame(rows)
    if len(d) < 3:
        raise ValueError(f"only {len(d)} usable events, {len(skipped)} skipped")
    c = pd.factorize(d["date"])[0]
    G = c.max() + 1
    s = np.bincount(c, weights=d["scar"] - d["scar"].mean(), minlength=G)
    t = d["scar"].mean() / (np.sqrt(G / (G - 1) * (s ** 2).sum()) / len(d)) if G > 1 else np.nan
    return {"mean_car": d["car"].mean(), "median_car": d["car"].median(), "share_positive": (d["car"] > 0).mean(), "t": t,
            "p": 2 * stats.t.sf(abs(t), G - 1) if G > 1 else np.nan, "n_events": len(d), "n_dates": int(G), "skipped": skipped,
            "car_path": pd.Series(np.mean(paths, axis=0), range(-pre, b + 1)), "events": d}


def granger(y, x, lags=5):
    """Do past x help predict y beyond past y? Heteroskedasticity-robust. This is PREDICTION, not
    cause: a common driver seen by x first gives the same result. Use stationary inputs."""
    d = pd.DataFrame({"y": np.asarray(y, float), "x": np.asarray(x, float)})
    Z = pd.concat([d[c].shift(k).rename(f"{c}{k}") for c in "yx" for k in range(1, lags + 1)], axis=1)
    d = pd.concat([d["y"], Z], axis=1).dropna()
    f = sm.OLS(d["y"], sm.add_constant(d[Z.columns])).fit(cov_type="HC3")
    R = np.zeros((lags, 2 * lags + 1))
    R[:, lags + 1:] = np.eye(lags)
    w = f.wald_test(R, use_f=True, scalar=True)
    return {"F": float(w.statistic), "p": float(w.pvalue), "sum_of_x_coefs": float(f.params.iloc[lags + 1:].sum())}
