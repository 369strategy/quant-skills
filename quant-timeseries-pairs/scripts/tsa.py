"""Spreads, pairs, basis, funding, volatility: time-series tests with the right critical values.

Prices go in as LOG prices for unit-root and cointegration work. Returns are fractions.
"""
import itertools
import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import lfilter
from statsmodels.stats.multitest import multipletests


# --- shared helper: identical copy in factor_risk.py and stat_tests.py (tests enforce it) ---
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


def stationarity(x, alpha=0.05):
    """ADF (null: unit root) and KPSS (null: stationary) read together. For ONE series whose
    weights were fixed in advance: funding, a basis, a 1:1 or 3x spread. If the hedge ratio was
    ESTIMATED from the same data use cointegration(): ADF tables are wrong for residuals."""
    from arch.unitroot import ADF, KPSS
    x = pd.Series(x).dropna().to_numpy(float)
    adf, kpss = ADF(x, trend="c", method="aic"), KPSS(x, trend="c")
    a, k = adf.pvalue < alpha, kpss.pvalue < alpha
    verdict = {(True, False): "stationary", (False, True): "unit root",
               (True, True): "conflict: mean-reverting but with breaks or long memory, look for a level shift",
               (False, False): "undecided: too little data"}[(bool(a), bool(k))]
    return {"adf_p": float(adf.pvalue), "kpss_p": float(kpss.pvalue), "verdict": verdict, "n": len(x)}


def variance_ratio(log_price, lags=(2, 5, 10, 20)):
    """Lo-MacKinlay, heteroskedasticity-robust. vr < 1 mean-reverts, > 1 trends. p is per lag;
    p_joint is Bonferroni over the lags. On trade prices, vr(2) < 1 is often just bid-ask bounce."""
    from arch.unitroot import VarianceRatio
    x = pd.Series(log_price).dropna().to_numpy(float)
    rows = []
    for q in lags:
        v = VarianceRatio(x, q, robust=True)
        rows.append({"lag": q, "vr": v.vr, "z": v.stat, "p": v.pvalue})
    d = pd.DataFrame(rows).set_index("lag")
    d["p_joint"] = min(1.0, d["p"].min() * len(d))
    return d


def cointegration(y, x):
    """Engle-Granger for y on x (x: Series or DataFrame) with MacKinnon residual critical values.
    y must be chosen in advance: running both directions and keeping the smaller p roughly
    doubles false positives. Hedge ratio by DOLS, which is unbiased in finite samples unlike the
    first-stage OLS. Inputs: log prices -> beta is a dollar ratio; raw prices -> a unit ratio."""
    import statsmodels.api as sm
    from statsmodels.tsa.stattools import coint
    X = pd.DataFrame(x)
    d = pd.concat([pd.Series(y).rename("_y"), X], axis=1).dropna()
    Y, X = d["_y"], d[X.columns]
    stat, p, crit = coint(Y, X, trend="c", autolag="aic")
    leads = max(1, int(len(d) ** (1 / 3) / 2))
    dX = X.diff()
    Z = pd.concat([X] + [dX.shift(j).add_suffix(f"_d{j}") for j in range(-leads, leads + 1)], axis=1).dropna()
    beta = sm.OLS(Y.loc[Z.index], sm.add_constant(Z)).fit().params[list(X.columns)]
    spread = Y - X @ beta.to_numpy()
    return {"p": float(p), "stat": float(stat), "crit_5pct": float(crit[1]), "beta": beta.to_dict(),
            "spread": spread - spread.mean(), "n": len(d)}


def johansen(df, lags=1):
    """Trace test for 3+ series (or no natural y). rank = number of stationary combinations at
    5%. Oversized in short samples: want 250+ rows and few series."""
    from statsmodels.tsa.vector_ar.vecm import coint_johansen
    d = pd.DataFrame(df).dropna()
    r = coint_johansen(d.to_numpy(float), det_order=0, k_ar_diff=lags)
    rank = 0
    for s, c in zip(r.lr1, r.cvt[:, 1]):
        if s <= c:
            break
        rank += 1
    v = r.evec[:, 0]
    return {"rank": rank, "trace": r.lr1.tolist(), "crit_5pct": r.cvt[:, 1].tolist(),
            "first_vector": dict(zip(d.columns, v / v[0]))}


def pairs_scan(log_prices, alpha=0.05, method="fdr_by", min_obs=250):
    """Engle-Granger on every pair (first column alphabetically is y), then corrected for the
    number of pairs. 50 names = 1,225 pairs = about 61 false hits at an uncorrected 5%."""
    P = pd.DataFrame(log_prices)
    rows = []
    for a, b in itertools.combinations(sorted(P.columns), 2):
        d = P[[a, b]].dropna()
        if len(d) < min_obs:
            continue
        c = cointegration(d[a], d[b])
        rows.append({"y": a, "x": b, "beta": c["beta"][b], "p": c["p"], "n": c["n"]})
    out = pd.DataFrame(rows)
    if len(out):
        rej, adj, *_ = multipletests(out["p"], alpha=alpha, method=method)
        out["p_adj"], out["significant"] = adj, rej
        out = out.sort_values("p", ignore_index=True)
    return out


def _ar1(x):
    """OLS slope with intercept along the last axis."""
    a, b = x[..., :-1], x[..., 1:]
    a = a - a.mean(-1, keepdims=True)
    return (a * b).sum(-1) / (a ** 2).sum(-1)


def half_life(x, conf=0.90, seed=0):
    """Mean-reversion half-life in periods, with a confidence interval that is honest near a
    unit root.

    OLS AR(1) is biased toward FASTER reversion, badly so near a unit root: a pure random walk
    of 500 points shows a "half-life" of about 80. The estimate here is median-unbiased (Andrews
    1993) and the interval inverts the simulated AR(1) distribution. An upper bound of inf means
    the data cannot rule out no reversion at all.

    noisy=True: x carries bid-ask bounce or stale quotes, which fake quick reversion, and
    half_life is wrong. Use half_life_denoised (AR(1) seen through white noise, i.e. ARMA(1,1),
    by maximum likelihood) and rebuild x from mid prices if you can.
    """
    x = pd.Series(x).dropna().to_numpy(float)
    T = len(x)
    if T < 30:
        raise ValueError("fewer than 30 observations")
    phi = float(_ar1(x))
    a = (1 - conf) / 2

    def hl(p):
        return np.inf if p >= 1 else 0.0 if p <= 0 else float(-np.log(2) / np.log(p))
    if T * (1 - phi) > 100:          # far from a unit root: normal theory plus Kendall's bias term
        med = phi + (1 + 3 * phi) / T
        w = stats.norm.ppf(1 - a) * np.sqrt((1 - min(med, 1) ** 2) / T)
        lo, hi = med - w, med + w
    else:
        n = min(T, 2000)             # the distribution depends on T(1-phi), so long series rescale
        rng = np.random.default_rng(seed)
        reps = int(np.clip(1.5e6 / n, 750, 2500))
        eps, z0 = rng.standard_normal((reps, n)), rng.standard_normal(reps)
        obs = 1 - (1 - phi) * T / n

        def cdf(p):
            """P(OLS estimate <= observed | true phi = p); falls as p rises."""
            s = lfilter([1.0], [1.0, -p], eps, axis=1)
            if p < 1:
                s += (z0 / np.sqrt(1 - p * p))[:, None] * p ** np.arange(1, n + 1)
            return (_ar1(s) <= obs).mean()

        o = min(obs, 1.0)
        w = max(np.sqrt((1 - o * o) / n), 3 / n)
        grid = np.unique(np.clip(np.linspace(o - 4 * w, o + 8 * w, 15), -0.99, 1.0))
        z = stats.norm.ppf(np.clip([cdf(p) for p in grid], 0.5 / reps, 1 - 0.5 / reps))
        z = np.minimum.accumulate(z)

        def invert(target):          # probit of the cdf is close to linear, so interpolate there
            t = stats.norm.ppf(target)
            return grid[-1] if z[-1] >= t else float(np.interp(-t, -z, grid))
        lo, med, hi = (1 - (1 - invert(q)) * n / T for q in (1 - a, 0.5, a))
    d = x - x.mean()
    rob = (d[2:] @ d[:-2]) / (d[1:] @ d[:-1])
    noisy = bool((d[1:] @ d[:-1]) > 0 and rob - phi > 2.5 * np.sqrt(max(1 - phi ** 2, 1 / T) / T))
    out = {"half_life": hl(med), "ci": (hl(lo), hl(hi)), "phi": med, "phi_ols": phi,
           "half_life_ols": hl(phi), "noisy": noisy, "n": T}
    if noisy:
        import warnings
        from statsmodels.tsa.arima.model import ARIMA
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f = ARIMA(x, order=(1, 0, 1), trend="c").fit()
        k = f.model.param_names.index("ar.L1")
        p, se = f.params[k], f.bse[k]
        z = stats.norm.ppf(1 - a)
        out.update(half_life_denoised=hl(p), ci_denoised=(hl(p - z * se), hl(p + z * se)))
    return out


def zscore(x, window, min_periods=None):
    """Trailing z-score, current point included, nothing from the future."""
    r = pd.Series(x).rolling(window, min_periods=min_periods or window)
    return (pd.Series(x) - r.mean()) / r.std()


def ohlc_vol(df, periods_per_year, window=20, method="yang_zhang"):
    """Annualised volatility from open/high/low/close, far less noisy than close-to-close.
    yang_zhang: markets with overnight gaps (stocks). rogers_satchell: 24/7 markets, any drift.
    parkinson: high/low only, assumes no drift. All read LOW when trading is thin."""
    o, h, l, c = (np.log(df[k]) for k in ("open", "high", "low", "close"))
    rs = (h - c) * (h - o) + (l - c) * (l - o)
    if method == "rogers_satchell":
        v = rs.rolling(window).mean()
    elif method == "parkinson":
        v = ((h - l) ** 2).rolling(window).mean() / (4 * np.log(2))
    elif method == "yang_zhang":
        k = 0.34 / (1.34 + (window + 1) / (window - 1))
        v = (o - c.shift()).rolling(window).var() + k * (c - o).rolling(window).var() + (1 - k) * rs.rolling(window).mean()
    else:
        raise ValueError(method)
    return np.sqrt(v * periods_per_year)


def ewma_vol(returns, halflife, periods_per_year):
    """FORECAST for each date made the period before (shifted): safe to size with."""
    return np.sqrt((pd.Series(returns) ** 2).ewm(halflife=halflife).mean().shift() * periods_per_year)


def garch(returns, periods_per_year, horizon=1, asymmetric=False, dist="t"):
    """GARCH(1,1), or GJR with asymmetric=True. Full-sample fit: fine for describing today,
    look-ahead if its past volatilities feed a backtest. Wants 1000+ observations.
    no_long_run True (shocks fade slower than a tenth of the sample, common in crypto): the level it
    returns to cannot be estimated, so a forecast for many periods is mostly today's volatility."""
    from arch import arch_model
    from statsmodels.stats.diagnostic import acorr_ljungbox
    r = pd.Series(returns).dropna() * 100
    f = arch_model(r, mean="Constant", vol="GARCH", p=1, o=int(asymmetric), q=1, dist=dist).fit(disp="off")
    p = f.params
    pers = p["alpha[1]"] + p["beta[1]"] + 0.5 * p.get("gamma[1]", 0.0)
    v = f.forecast(horizon=horizon, reindex=False).variance.iloc[-1].mean()
    k = np.sqrt(periods_per_year) / 100
    hl = np.log(0.5) / np.log(pers) if pers < 1 else np.inf
    drift = bool(hl > len(r) / 10)
    lb = acorr_ljungbox(pd.Series(f.std_resid).dropna() ** 2, lags=[10])["lb_pvalue"].iloc[0]
    return {"forecast_vol_ann": float(np.sqrt(v) * k), "persistence": float(pers),
            "shock_half_life": float(hl),
            "no_long_run": drift, "long_run_vol_ann": float(np.sqrt(p["omega"] / (1 - pers)) * k) if not drift else np.nan,
            "leftover_arch_p": float(lb), "converged": f.convergence_flag == 0, "params": p.to_dict()}


def garch_forecasts(returns, periods_per_year, horizon=1, asymmetric=False, dist="t", min_train=750, refit_every=20):
    """Walk-forward GARCH: row t is the annualised vol forecast for t .. t+horizon-1, made with
    returns up to t-1 only. Safe in a backtest. Parameters refitted every `refit_every` rows."""
    from arch import arch_model
    r = pd.Series(returns).dropna() * 100
    x, out = r.to_numpy(float), np.full(len(r), np.nan)
    for i in range(min_train, len(x), refit_every):
        f = arch_model(x[:i], mean="Constant", vol="GARCH", p=1, o=int(asymmetric), q=1, dist=dist).fit(disp="off")
        mu, w, a, b = (f.params[k] for k in ("mu", "omega", "alpha[1]", "beta[1]"))
        g = f.params.get("gamma[1]", 0.0)
        ps, h = min(a + b + g / 2, 0.9999), f.conditional_volatility[-1] ** 2
        lr, m = w / (1 - ps), (1 - ps ** horizon) / (horizon * (1 - ps))
        for t in range(i, min(i + refit_every, len(x))):
            e = x[t - 1] - mu
            h = w + (a + g * (e < 0)) * e * e + b * h
            out[t] = lr + (h - lr) * m
    return pd.Series(np.sqrt(out * periods_per_year) / 100, index=r.index, name="garch_vol")


def compare_vol_forecasts(realized_var, forecast_var_1, forecast_var_2, horizon=1):
    """Diebold-Mariano on QLIKE loss, which ranks forecasts correctly even though realised
    variance is itself a noisy proxy. Negative diff = forecast 1 is better."""
    d = pd.concat([pd.Series(v) for v in (realized_var, forecast_var_1, forecast_var_2)], axis=1).dropna()
    rv, f1, f2 = d.to_numpy(float).T
    diff = (np.log(f1) + rv / f1) - (np.log(f2) + rv / f2)
    lrv, df = _ewc(diff, horizon)
    t = diff.mean() / np.sqrt(lrv[0, 0] / len(diff))
    return {"qlike_diff": diff.mean(), "t": t, "p": 2 * stats.t.sf(abs(t), df), "n": len(diff)}


# null quantiles of the statistic below: tests/simulate_level_shift_table.py, 200,000 draws;
# agree with Shao & Zhang (2010) table 1
_SN_P = np.array([.9, .7, .5, .3, .2, .1, .05, .025, .01, .005, .001])
_SN_Q = np.array([2.98, 4.67, 7.68, 13.65, 19.11, 29.37, 40.83, 53.57, 71.45, 86.12, 124.51])


def level_shift(x, what="mean"):
    """Did the mean (or variance) change at an UNKNOWN date? Shao-Zhang self-normalised test:
    robust to autocorrelation with nothing to tune. Testing a date you spotted on the chart as
    if it were known in advance overstates significance. `date` only matters when p is small.
    p is floored at 0.001. One shift at a time: re-run on each side to look for more."""
    s = pd.Series(x).dropna()
    v = s.to_numpy(float)
    if what == "variance":
        v = (v - v.mean()) ** 2
    e = v - v.mean()
    T, t = len(e), np.arange(1, len(e) + 1.0)

    def left(z):
        S = z.cumsum()
        return S, (S ** 2).cumsum() - 2 * S / t * (t * S).cumsum() + S ** 2 / t ** 2 * (t ** 2).cumsum()
    S, L = left(e)
    R = left(e[::-1])[1][::-1]
    g = S[:-1] ** 2 / T / ((L[:-1] + R[1:]) / T ** 2)
    stat = g.max()
    k = int(np.argmax(np.abs(S[:-1]))) + 1
    p = float(np.exp(np.interp(np.log(max(stat, 1e-9)), np.log(_SN_Q), np.log(_SN_P))))
    return {"p": p, "stat": float(stat), "date": s.index[k], "before": float(v[:k].mean()),
            "after": float(v[k:].mean()), "n": T}


def regime_probabilities(returns, refit_every=60, min_train=500, k=2):
    """Probability of the HIGH-volatility regime, walk-forward: parameters fitted on the past
    only and filtered (not smoothed) probabilities, so row t is known at the end of period t.
    The usual smoothed output of a full-sample fit uses the future and backtests like magic."""
    import warnings
    from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
    r = pd.Series(returns).dropna() * 100
    out = pd.Series(np.nan, index=r.index, name="p_high_vol")
    for s in range(min_train, len(r), refit_every):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = MarkovRegression(r.to_numpy()[:s], k_regimes=k, switching_variance=True).fit(disp=False)
            e = min(s + refit_every, len(r))
            f = MarkovRegression(r.to_numpy()[:e], k_regimes=k, switching_variance=True).filter(fit.params)
        names = fit.model.param_names
        hi = int(np.argmax([fit.params[names.index(f"sigma2[{j}]")] for j in range(k)]))
        out.iloc[s:e] = np.asarray(f.filtered_marginal_probabilities)[s:e, hi]
    return out
