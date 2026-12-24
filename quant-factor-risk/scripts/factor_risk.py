"""Signal quality, alpha/beta, Barra-style factor risk models, covariance, book construction, VaR.

Panels are wide DataFrames, dates x assets. Returns are fractions. Weights are fractions of
equity (shorts negative).
"""
import numpy as np
import pandas as pd
from scipy import optimize, stats


# --- shared helper: identical copy in stat_tests.py and tsa.py (tests enforce it) ---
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


def _hac_mean(x, horizon=1):
    x = pd.Series(x).dropna().to_numpy(float)
    lrv, df = _ewc(x, horizon)
    t = x.mean() / np.sqrt(lrv[0, 0] / len(x))
    return x.mean(), t, 2 * stats.t.sf(abs(t), df)


# ---------- signals ----------
def forward_returns(prices, horizon=1, delay=1):
    """Return earned from t+delay to t+delay+horizon, stamped at signal date t. delay=1 trades at
    the next close; delay=0 assumes a fill at the very close the signal was computed from."""
    p = prices.shift(-delay)
    return p.shift(-horizon) / p - 1


def information_coefficient(signal, fwd, horizon=1, method="spearman", min_assets=10):
    """Per-date cross-sectional rank correlation, and a test allowing for overlapping horizons.
    Mean IC of 0.02-0.05 is good for real; 0.15+ usually means look-ahead."""
    s, f = signal.align(fwd, join="inner")
    ok = s.notna() & f.notna()
    s, f = s.where(ok), f.where(ok)
    if method == "spearman":
        s, f = s.rank(axis=1), f.rank(axis=1)
    ic = s.corrwith(f, axis=1).where(ok.sum(axis=1) >= min_assets).dropna()
    m, t, p = _hac_mean(ic, horizon)
    return {"mean_ic": m, "t": t, "p": p, "ic_std": ic.std(), "share_positive": (ic > 0).mean(),
            "n_dates": len(ic), "series": ic}


def quantile_returns(signal, fwd, q=5, horizon=1):
    """Mean forward return by signal bucket, equal-weighted per date, and the top-minus-bottom
    test. A real signal is roughly monotonic; one extreme bucket carrying it all is a warning."""
    s, f = signal.align(fwd, join="inner")
    s = s.where(f.notna())
    n = s.notna().sum(axis=1)
    b = np.ceil(s.rank(axis=1, method="average").div(n, axis=0) * q).clip(1, q)
    by = pd.DataFrame({k: f.where(b == k).mean(axis=1) for k in range(1, q + 1)})[n >= 2 * q]
    spread = by[q] - by[1]
    m, t, p = _hac_mean(spread, horizon)
    mean = by.mean()
    return {"by_quantile": mean, "spread": m, "t": t, "p": p, "spread_series": spread,
            "monotonicity": float(stats.spearmanr(mean.index, mean).statistic), "n_dates": len(by)}


def neutralize(signal, *exposures):
    """Residual of each date's signal on the exposures (beta, size, volatility, sector dummies).
    If the IC dies after this, the signal was just that exposure."""
    out = pd.DataFrame(np.nan, index=signal.index, columns=signal.columns)
    ex = [e.reindex_like(signal) for e in exposures]
    for t in signal.index:
        X = np.column_stack([np.ones(signal.shape[1])] + [e.loc[t].to_numpy(float) for e in ex])
        y = signal.loc[t].to_numpy(float)
        ok = np.isfinite(y) & np.isfinite(X).all(1)
        if ok.sum() > X.shape[1] + 1:
            out.loc[t, signal.columns[ok]] = y[ok] - X[ok] @ np.linalg.lstsq(X[ok], y[ok], rcond=None)[0]
    return out


def fama_macbeth(fwd, signals, horizon=1, standardize=True):
    """Do several signals each add something? One cross-sectional regression per date, then test
    the average slope. signals: dict name -> panel. Slope = return per 1 cross-sectional sd."""
    names, rows = list(signals), []
    for t in fwd.index:
        cols = [signals[n].loc[t].reindex(fwd.columns).to_numpy(float) if t in signals[n].index
                else np.full(fwd.shape[1], np.nan) for n in names]
        X, y = np.column_stack(cols), fwd.loc[t].to_numpy(float)
        ok = np.isfinite(y) & np.isfinite(X).all(1)
        if ok.sum() < 3 * (len(names) + 1):
            continue
        X = X[ok]
        if standardize:
            sd = X.std(0)
            if (sd == 0).any():
                continue
            X = (X - X.mean(0)) / sd
        b = np.linalg.lstsq(np.c_[np.ones(len(X)), X], y[ok], rcond=None)[0]
        rows.append(pd.Series(b[1:], index=names, name=t))
    d = pd.DataFrame(rows)
    res = pd.DataFrame({n: _hac_mean(d[n], horizon) for n in names}, index=["slope", "t", "p"]).T
    res["n_dates"] = len(d)
    return res


# ---------- alpha / beta ----------
def alpha_beta(r, factors, periods_per_year, horizon=1):
    """Regress returns on factors with autocorrelation-robust errors. r and factors must both be
    excess (or both be perp/long-short) returns. alpha is what the factors cannot explain."""
    F = pd.DataFrame(factors)
    d = pd.concat([pd.Series(r).rename("_r"), F], axis=1).dropna()
    X = np.c_[np.ones(len(d)), d[F.columns].to_numpy(float)]
    y = d["_r"].to_numpy(float)
    XtX = np.linalg.inv(X.T @ X)
    b = XtX @ X.T @ y
    u = y - X @ b
    # scores divided by the regressors' second moments = influence functions; these handle
    # heteroskedasticity and serial correlation together
    lrv, df = _ewc((X * u[:, None]) @ XtX * len(d), horizon)
    t = b / np.sqrt(np.diag(lrv) / len(d))
    p = 2 * stats.t.sf(np.abs(t), df)
    return {"alpha_ann": b[0] * periods_per_year, "alpha_t": t[0], "alpha_p": p[0],
            "betas": pd.DataFrame({"beta": b[1:], "t": t[1:], "p": p[1:]}, index=F.columns),
            "r2": 1 - u.var() / y.var(), "resid_vol_ann": u.std() * np.sqrt(periods_per_year), "n": len(d)}


def lagged_beta(r, market, lags=1):
    """Dimson beta: sum of slopes on market at t-lags..t. Use when closes are not simultaneous
    (US stocks vs 24/7 crypto) or the asset is stale; plain beta is then biased toward zero."""
    m = pd.Series(market)
    d = pd.concat([pd.Series(r).rename("_r")] + [m.shift(k).rename(k) for k in range(lags + 1)], axis=1).dropna()
    X = np.c_[np.ones(len(d)), d.iloc[:, 1:].to_numpy(float)]
    b = np.linalg.lstsq(X, d["_r"].to_numpy(float), rcond=None)[0]
    return {"beta": float(b[1:].sum()), "same_day": float(b[1])}


def shrunk_betas(returns, market):
    """Vasicek: noisy betas pulled toward the cross-section's mean in proportion to their noise.
    Hedging on raw betas over-corrects the extremes, which then revert."""
    b, se = {}, {}
    for a in returns:
        d = pd.concat([returns[a], pd.Series(market)], axis=1).dropna()
        f = stats.linregress(d.iloc[:, 1], d.iloc[:, 0])
        b[a], se[a] = f.slope, f.stderr
    b, v = pd.Series(b), pd.Series(se) ** 2
    prior = max(b.var() - v.mean(), 1e-12)
    w = prior / (prior + v)
    return pd.DataFrame({"raw": b, "shrunk": w * b + (1 - w) * b.mean(), "weight_on_raw": w})


# ---------- covariance and books ----------
def covariance(returns, periods_per_year, method="ledoit_wolf", halflife=60):
    """ledoit_wolf: shrinkage, needed whenever assets are not few relative to dates. ewma: recent
    data, but near-singular for many assets. Complete rows only."""
    R = returns.dropna()
    if len(R) < 0.8 * len(returns):
        raise ValueError(f"only {len(R)} of {len(returns)} rows are complete: drop short-history assets first")
    if method == "ledoit_wolf":
        from sklearn.covariance import LedoitWolf
        C = LedoitWolf().fit(R.to_numpy(float)).covariance_
    elif method == "ewma":
        w = 0.5 ** (np.arange(len(R))[::-1] / halflife)
        X = (R - R.mean()).to_numpy(float)
        C = (X * (w / w.sum())[:, None]).T @ X
    else:
        raise ValueError(method)
    return pd.DataFrame(C * periods_per_year, R.columns, R.columns)


def inverse_vol_weights(vol, gross=1.0, sides=None):
    """|weight| proportional to 1/vol. With sides (+1/-1) each leg gets half the gross, which is
    dollar-neutral, NOT beta-neutral: low-vol longs against high-vol shorts is a net short."""
    w = 1 / pd.Series(vol, dtype=float)
    if sides is None:
        return w / w.sum() * gross
    s = pd.Series(sides).reindex(w.index)
    leg = w.groupby(s).transform("sum")
    return s * w / leg * gross / s.nunique()


def risk_parity_weights(cov):
    """Long-only equal risk contributions, correlations included."""
    C = np.asarray(cov, float)
    n = len(C)
    s = np.sqrt(np.diag(C))
    corr = C / np.outer(s, s)
    f = optimize.minimize(lambda y: 0.5 * y @ corr @ y - np.log(y).sum() / n, np.ones(n),
                          jac=lambda y: corr @ y - 1 / (n * y), bounds=[(1e-9, None)] * n,
                          method="L-BFGS-B", options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 5000})
    w = f.x / s
    return pd.Series(w / w.sum(), index=getattr(cov, "index", None))


def beta_neutral(weights, betas):
    """Rescale the long and short legs so book beta is 0, total gross unchanged. Only as good as
    the betas; betas from calm periods understate co-movement in a crash."""
    w, b = pd.Series(weights, dtype=float), pd.Series(betas, dtype=float).reindex(pd.Series(weights).index)
    L, S = w > 0, w < 0
    bl, bs = (w * b)[L].sum(), -(w * b)[S].sum()
    if bl <= 0 or bs <= 0:
        raise ValueError("a leg has non-positive beta: scaling legs cannot neutralise this book")
    gl, gs = w[L].sum(), -w[S].sum()
    k = bl / bs
    a = (gl + gs) / (gl + k * gs)
    return w.where(~L, w * a).where(~S, w * a * k)


def book_risk(weights, cov, betas=None):
    """Volatility, exposures, each position's share of risk, and the number of effective bets."""
    w = pd.Series(weights, dtype=float)
    C = pd.DataFrame(cov).loc[w.index, w.index].to_numpy(float)
    var = float(w @ C @ w)
    rc = pd.Series(w.to_numpy() * (C @ w.to_numpy()) / var, w.index)
    vals, vecs = np.linalg.eigh(C)
    p = (vecs.T @ w.to_numpy()) ** 2 * np.clip(vals, 0, None)
    p = p / p.sum()
    p = p[p > 1e-15]
    out = {"vol_ann": np.sqrt(var), "gross": w.abs().sum(), "net": w.sum(),
           "risk_share": rc.sort_values(ascending=False), "effective_bets": float(np.exp(-(p * np.log(p)).sum()))}
    if betas is not None:
        out["beta"] = float((w * pd.Series(betas).reindex(w.index)).sum())
    return out


# ---------- tails ----------
def var_es(r, level=0.99, tail=0.10):
    """Value at risk and expected shortfall as positive losses: historical, normal, and a
    generalised-Pareto fit to the worst `tail` share. shape > 0 = fat tail; near 0.5 the ES is
    barely defined. The historical ES at 99% on 500 days is the average of 5 numbers."""
    x = -pd.Series(r).dropna().to_numpy(float)
    q = np.quantile(x, level)
    z = stats.norm.ppf(level)
    out = {"var_hist": q, "es_hist": x[x >= q].mean(), "var_normal": x.mean() + z * x.std(ddof=1),
           "es_normal": x.mean() + x.std(ddof=1) * stats.norm.pdf(z) / (1 - level)}
    u = np.quantile(x, 1 - tail)
    ex = x[x > u] - u
    if len(ex) >= 30:
        xi, _, beta = stats.genpareto.fit(ex, floc=0)
        ratio = (1 - level) / (len(ex) / len(x))
        v = u + (beta / xi * (ratio ** -xi - 1) if abs(xi) > 1e-6 else -beta * np.log(ratio))
        out.update(var_evt=v, es_evt=(v + beta - xi * u) / (1 - xi) if xi < 1 else np.inf, shape=xi, n_tail=len(ex))
    return out


def var_backtest(breaches, level=0.99):
    """breaches: True where the loss beat the VaR forecast made the day before. Kupiec: right
    number of breaches? Christoffersen: do they cluster? A model can pass one and fail the other."""
    b = np.asarray(breaches).astype(int)
    n, x, p = len(b), int(b.sum()), 1 - level

    def ll(k, m, q):
        return (k * np.log(q) if k else 0.0) + ((m - k) * np.log(1 - q) if m - k else 0.0)
    kup = -2 * (ll(x, n, p) - ll(x, n, x / n))
    a, c = b[:-1], b[1:]
    n0, n1, x0, x1 = (a == 0).sum(), (a == 1).sum(), c[a == 0].sum(), c[a == 1].sum()
    ind = np.nan
    if n1 and x0 + x1:
        ind = 2 * (ll(x0, n0, x0 / n0) + ll(x1, n1, x1 / n1) - ll(x0 + x1, n0 + n1, (x0 + x1) / (n0 + n1)))
    return {"breaches": x, "expected": n * p, "kupiec_lr": kup, "kupiec_p": stats.chi2.sf(kup, 1),
            "clustering_p": stats.chi2.sf(ind, 1) if np.isfinite(ind) else np.nan}


# ---------- Barra / Axioma style fundamental factor model ----------
def standardize_exposure(raw, cap, clip=3.0):
    """Style exposure per date: winsorise by robust z-score, then cap-weighted mean 0 (the market
    portfolio has no style tilt) and equal-weighted sd 1."""
    med = raw.median(axis=1)
    mad = raw.sub(med, axis=0).abs().median(axis=1) * 1.4826
    z = raw.sub(med, axis=0).div(mad.where(mad > 0), axis=0).clip(-clip, clip)
    w = cap.reindex_like(raw).where(z.notna())
    z = z.sub((z * w).sum(axis=1) / w.sum(axis=1), axis=0)
    return z.div(z.std(axis=1), axis=0)


def fit_factor_model(returns, styles, groups, cap):
    """Daily cross-sectional regression: market + group (sector/category) + style factor returns.

    returns, cap: dates x assets. styles: {name: exposure panel}. groups: Series asset -> group.
    Exposures and caps are lagged ONE period here, so pass them as known at each date's close.
    Weights sqrt(cap); cap-weighted group returns sum to 0, so 'market' is the cap-weighted
    market. Exposures are characteristics, not regression betas: that is what separates this from
    alpha_beta(), and why it reacts at once when a stock's character changes."""
    g = pd.Series(groups).reindex(returns.columns)
    if g.isna().any():
        raise ValueError(f"no group for {list(g.index[g.isna()][:5])}")
    gs = sorted(g.unique())
    D = np.column_stack([(g == k).to_numpy(float) for k in gs])
    S = {k: v.reindex_like(returns).shift().to_numpy(float) for k, v in styles.items()}
    C, R = cap.reindex_like(returns).shift().to_numpy(float), returns.to_numpy(float)
    names = ["market"] + gs + list(styles)
    F, E, r2 = np.full((len(R), len(names)), np.nan), np.full(R.shape, np.nan), np.full(len(R), np.nan)
    for t in range(1, len(R)):
        X = np.column_stack([np.ones(R.shape[1]), D] + [S[k][t] for k in styles])
        ok = np.isfinite(X).all(1) & np.isfinite(R[t]) & (C[t] > 0)
        if ok.sum() < 3 * X.shape[1]:
            continue
        X, y, c = X[ok], R[t, ok], C[t, ok]
        gc = X[:, 1:1 + len(gs)].T @ c
        live = gc > 0
        # impose sum(groupcap * f_group) = 0 by substituting out the largest live group
        T = np.eye(len(names))
        j = int(np.argmax(gc))
        T[1 + j, 1:1 + len(gs)] = -gc / gc[j]
        keep = [i for i in range(len(names)) if i != 1 + j and not (1 <= i <= len(gs) and not live[i - 1])]
        T = T[:, keep]
        sw = c ** 0.25                            # sqrt of sqrt(cap) weights
        b = np.linalg.lstsq((X @ T) * sw[:, None], y * sw, rcond=None)[0]
        f = T @ b
        F[t] = f
        E[t, ok] = y - X @ f
        w = np.sqrt(c)
        r2[t] = 1 - (w * E[t, ok] ** 2).sum() / (w * (y - np.average(y, weights=w)) ** 2).sum()
    return {"factor_returns": pd.DataFrame(F, returns.index, names).dropna(how="all"), "specific_returns": pd.DataFrame(E, returns.index, returns.columns),
            "r2": pd.Series(r2, returns.index).dropna(), "groups": g, "group_names": gs, "style_names": list(styles)}


def exposure_matrix(model, styles, date):
    """Assets x factors, as known at `date`."""
    g = model["groups"]
    X = pd.DataFrame({"market": 1.0, **{k: (g == k).astype(float) for k in model["group_names"]}}, index=g.index)
    for k in model["style_names"]:
        X[k] = styles[k].loc[date].reindex(g.index)
    return X


def factor_covariance(factor_returns, periods_per_year, vol_halflife=60, corr_halflife=200, lags=2):
    """EWMA covariance: volatilities react faster than correlations, Newey-West terms for returns
    that spill into the next days. Annualised."""
    F = factor_returns.dropna()
    T = len(F)

    def ew(hl):
        w = 0.5 ** (np.arange(T)[::-1] / hl)
        X = (F - np.average(F, axis=0, weights=w)).to_numpy(float)
        V = (X * (w / w.sum())[:, None]).T @ X
        for k in range(1, lags + 1):
            wk = w[k:] / w[k:].sum()
            G = (X[k:] * wk[:, None]).T @ X[:-k]
            V = V + (1 - k / (lags + 1)) * (G + G.T)
        return V
    Vv, Vc = ew(vol_halflife), ew(corr_halflife)
    s, c = np.sqrt(np.clip(np.diag(Vv), 1e-18, None)), np.sqrt(np.clip(np.diag(Vc), 1e-18, None))
    V = Vc / np.outer(c, c) * np.outer(s, s)
    val, vec = np.linalg.eigh(V)
    V = (vec * np.clip(val, 0, None)) @ vec.T
    return pd.DataFrame(V * periods_per_year, F.columns, F.columns)


def specific_variance(specific_returns, periods_per_year, halflife=60, min_obs=60, shrink=0.2):
    """EWMA, pulled a little toward the average asset; short histories get the average itself."""
    e = specific_returns
    v = (e ** 2).ewm(halflife=halflife, ignore_na=True).mean().iloc[-1].where(e.notna().sum() >= min_obs)
    return ((1 - shrink) * v + shrink * v.mean()).fillna(v.mean()) * periods_per_year


def factor_risk(weights, X, F, spec_var):
    """Portfolio risk split into factors and stock-specific, and who contributes what."""
    w = pd.Series(weights, dtype=float)
    if X.loc[w.index].isna().any().any():
        raise ValueError("held assets without exposures")
    x = X.loc[w.index].T @ w
    Fm = F.loc[x.index, x.index]
    fv, sv = float(x @ Fm @ x), float((w ** 2 * spec_var.reindex(w.index)).sum())
    return {"vol_ann": np.sqrt(fv + sv), "factor_vol": np.sqrt(fv), "specific_vol": np.sqrt(sv), "factor_share": fv / (fv + sv),
            "exposures": x, "variance_share": (x * (Fm @ x) / (fv + sv)).sort_values(ascending=False)}


def attribute_return(weights, X, factor_return, specific_return):
    """One period's P&L by factor plus stock selection. Adds up exactly."""
    w = pd.Series(weights, dtype=float)
    a = (X.loc[w.index].T @ w) * factor_return.reindex(X.columns)
    return pd.concat([a, pd.Series({"specific": float((w * specific_return.reindex(w.index)).sum())})])


def bias_statistic(portfolio_returns, forecast_vol):
    """Is a risk model right? sd of return / forecast made BEFORE. 1 = right, 1.3 = risk is 30%
    higher than claimed. Test on portfolios you would hold, optimised ones above all: optimisers
    seek out exactly the risks the model misses."""
    z = (pd.Series(portfolio_returns) / pd.Series(forecast_vol)).dropna()
    h = 2 / np.sqrt(2 * len(z))
    b = z.std()
    return {"bias": b, "band95": (1 - h, 1 + h), "ok": bool(abs(b - 1) <= h), "bias_winsorised": z.clip(-3, 3).std(), "n": len(z)}
