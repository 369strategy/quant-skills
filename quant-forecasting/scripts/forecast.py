"""Forecasts judged honestly: rolling-origin tests, baselines, SARIMAX, and scoring of
probabilities (Brier, log loss, calibration, CRPS)."""
import warnings
import numpy as np
import pandas as pd
from scipy import stats


# ---------- point forecasts ----------
def naive(y, h, exog=None, exog_future=None):
    return np.full(h, y.iloc[-1])


def seasonal_naive(m):
    return lambda y, h, exog=None, exog_future=None: np.resize(y.to_numpy()[-m:], h)


def drift(y, h, exog=None, exog_future=None):
    return y.iloc[-1] + np.arange(1, h + 1) * (y.iloc[-1] - y.iloc[0]) / (len(y) - 1)


def historical_mean(y, h, exog=None, exog_future=None):
    return np.full(h, y.mean())


def sarimax(order, seasonal=(0, 0, 0, 0), trend=None):
    """Forecaster for rolling_origin. exog_future must hold values KNOWN at forecast time (calendar,
    scheduled funding); feeding actual future exog is the usual SARIMAX look-ahead."""
    def f(y, h, exog=None, exog_future=None):
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = SARIMAX(y.to_numpy(float), exog=exog, order=order, seasonal_order=seasonal, trend=trend).fit(disp=False)
        return m.forecast(h, exog=exog_future)
    return f


def select_sarimax(y, max_p=3, max_q=3, d=0, seasonal=(0, 0, 0, 0), exog=None):
    """Order by corrected AIC, with residual checks. AICc cannot compare different d: choose
    differencing with stationarity() first. leftover_autocorr_p < 0.05: structure remains."""
    from statsmodels.stats.diagnostic import acorr_ljungbox
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    y = pd.Series(y).astype(float).reset_index(drop=True)
    rows, best = [], None
    for p in range(max_p + 1):
        for q in range(max_q + 1):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    m = SARIMAX(y, exog=exog, order=(p, d, q), seasonal_order=seasonal, trend="c" if d == 0 else None).fit(disp=False)
            except (np.linalg.LinAlgError, ValueError):
                continue
            rows.append({"p": p, "q": q, "aicc": m.aicc, "bic": m.bic, "converged": bool(m.mle_retvals["converged"])})
            if best is None or m.aicc < best[0]:
                best = (m.aicc, (p, d, q), m)
    e = pd.Series(best[2].resid).iloc[d + 1:]
    k = best[1][0] + best[1][2]
    return {"order": best[1], "fit": best[2], "table": pd.DataFrame(rows).sort_values("aicc", ignore_index=True),
            "leftover_autocorr_p": float(acorr_ljungbox(e, lags=[k + 10], model_df=k)["lb_pvalue"].iloc[0]),
            "leftover_arch_p": float(acorr_ljungbox(e ** 2, lags=[10])["lb_pvalue"].iloc[0])}


def rolling_origin(y, models, horizon=1, initial=250, step=1, window=None, exog=None):
    """Refit on the past, forecast, move on. models: {name: f(y_past, h, exog, exog_future)}.
    Always include naive: for prices it is close to unbeatable. window=None expands."""
    y = pd.Series(y).astype(float)
    X = None if exog is None else np.asarray(pd.DataFrame(exog), float)
    rows = []
    for t in range(initial, len(y) - horizon + 1, step):
        lo = 0 if window is None else max(0, t - window)
        past, fut = (None, None) if X is None else (X[lo:t], X[t:t + horizon])
        rec = {"origin": y.index[t - 1], "actual": y.iloc[t + horizon - 1]}
        for nme, f in models.items():
            rec[nme] = np.asarray(f(y.iloc[lo:t], horizon, past, fut))[-1]
        rows.append(rec)
    return pd.DataFrame(rows).set_index("origin")


def compare_forecasts(table, benchmark="naive", horizon=1, step=1, loss="squared", nested=False):
    """Error of each model against the benchmark. Diebold-Mariano with the Harvey-Leybourne-Newbold
    small-sample fix; nested=True uses Clark-West, needed when the model CONTAINS the benchmark
    (AR against mean, model against random walk), where Diebold-Mariano is too pessimistic."""
    a = table["actual"].to_numpy(float)
    b = table[benchmark].to_numpy(float)
    L = (lambda e: e ** 2) if loss == "squared" else np.abs
    if nested and loss != "squared":
        raise ValueError("Clark-West is for squared error")
    k = int(np.ceil(horizon / step)) - 1
    rows = {}
    for m in table.columns.drop("actual"):
        f = table[m].to_numpy(float)
        r = {"rmse": np.sqrt(np.mean((a - f) ** 2)), "mae": np.abs(a - f).mean(), "skill": 1 - L(a - f).sum() / L(a - b).sum()}
        if m != benchmark:
            d = L(a - b) - L(a - f) + ((b - f) ** 2 if nested else 0)
            T, u = len(d), d - d.mean()
            lrv = u @ u / T + 2 * sum((u[j:] @ u[:-j]) / T * (1 - j / (k + 1)) for j in range(1, k + 1))
            t = d.mean() / np.sqrt(lrv / T) * np.sqrt((T + 1 - 2 * (k + 1) + (k + 1) * k / T) / T)
            r.update(t=t, p_better=stats.norm.sf(t) if nested else stats.t.sf(t, T - 1))
        rows[m] = r
    return pd.DataFrame(rows).T


# ---------- probabilities ----------
def brier(p, y, bins=10, conf=0.95):
    """Brier score with skill against always quoting the base rate, and Murphy's split:
    brier ~ reliability (miscalibration, lower better) - resolution (sorting power, higher better)
    + uncertainty (difficulty of the questions). Never compare raw Briers across question sets:
    0.05 is terrible when 2% of events happen. The table's lo/hi (at `conf`) assume independent rows: with
    several markets per event they are too narrow."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    if ((p < 0) | (p > 1)).any() or not np.isin(y, (0, 1)).all():
        raise ValueError("p in [0,1], y in {0,1}")
    bs, base = np.mean((p - y) ** 2), y.mean()
    g = pd.DataFrame({"p": p, "y": y}).groupby(pd.qcut(p, bins, duplicates="drop") if len(np.unique(p)) > bins else p, observed=True)
    t = g.agg(forecast=("p", "mean"), happened=("y", "mean"), n=("y", "size"))
    k = (t["happened"] * t["n"]).round()
    t["lo"] = np.where(k > 0, stats.beta.ppf(.5 - conf / 2, np.maximum(k, 1), t["n"] - k + 1), 0.0)
    t["hi"] = np.where(k < t["n"], stats.beta.ppf(.5 + conf / 2, k + 1, np.maximum(t["n"] - k, 1)), 1.0)
    q = np.clip(p, 1e-6, 1 - 1e-6)
    unc = base * (1 - base)
    return {"brier": bs, "skill": 1 - bs / unc if unc else np.nan, "log_loss": -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)),
            "reliability": (t["n"] * (t["forecast"] - t["happened"]) ** 2).sum() / len(p),
            "resolution": (t["n"] * (t["happened"] - base) ** 2).sum() / len(p), "uncertainty": unc, "table": t.reset_index(drop=True)}


def _logit_fit(X, y, offset, clusters):
    """Logistic regression with cluster-robust covariance (each row its own cluster if None)."""
    import statsmodels.api as sm
    c = np.arange(len(y)) if clusters is None else pd.factorize(np.asarray(clusters))[0]
    f = sm.GLM(y, X, family=sm.families.Binomial(), offset=offset).fit(cov_type="cluster", cov_kwds={"groups": c})
    return f, int(c.max() + 1)


def market_weight(p_model, p_market, y, clusters=None, conf=0.95):
    """How much is the model worth NEXT TO the market? Weight w in logit(p) = w*model +
    (1-w)*market. 0 = nothing beyond the price, 1 = ignore the price, negative = overshoots. Feed
    weight and se to stake_against_market() in quant-bet-sizing. p_market: the MID, not the ask."""
    m, q = (np.clip(np.asarray(v, float), 1e-6, 1 - 1e-6) for v in (p_model, p_market))
    m, q = np.log(m / (1 - m)), np.log(q / (1 - q))
    f, G = _logit_fit((m - q)[:, None], np.asarray(y, float), q, clusters)
    w, se, k = f.params[0], f.bse[0], stats.t.ppf(.5 + conf / 2, G - 1)
    return {"weight": float(w), "se": float(se), "ci": (float(w - k * se), float(w + k * se)), "p": float(2 * stats.t.sf(abs(w / se), G - 1)), "n_clusters": G}


def calibration_test(p, y, clusters=None, conf=0.95):
    """Logistic recalibration y ~ a + b logit(p): slope < 1 = overconfident, > 1 = too timid,
    a != 0 = biased. p tests both at once (a=0, b=1). recalibrate(p_new) says what a new forecast
    is worth after correcting for the past. clusters: markets that resolve together."""
    p, y = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6), np.asarray(y, float)
    z = np.log(p / (1 - p))
    f, G = _logit_fit(np.c_[np.ones(len(z)), z], y, None, clusters)
    d, V, k = f.params - np.array([0.0, 1.0]), f.cov_params(), stats.t.ppf(.5 + conf / 2, G - 1)
    if clusters is None:
        pv = stats.chi2.sf(max(2 * (f.llf - (y * np.log(p) + (1 - y) * np.log(1 - p)).sum()), 0), 2)
    else:
        pv = stats.f.sf(d @ np.linalg.solve(V, d) / 2, 2, G - 1)
    a, b = map(float, f.params)

    def recalibrate(q):
        q = np.asarray(q, float)
        return 1 / (1 + np.exp(-(a + b * np.log(q / (1 - q)))))
    return {"bias": a, "slope": b, "slope_ci": (b - k * f.bse[1], b + k * f.bse[1]), "p": float(pv), "recalibrate": recalibrate, "n_clusters": G}


def compare_probabilities(p1, p2, y, clusters=None, conf=0.95):
    """Is forecaster 1 better than forecaster 2 (say, the market price) on the SAME events? Paired
    Brier difference; negative = 1 is better. clusters: events that resolve together (one match,
    one election night) count as one."""
    p1, p2, y = (np.asarray(v, float) for v in (p1, p2, y))
    d = (p1 - y) ** 2 - (p2 - y) ** 2
    c = np.arange(len(d)) if clusters is None else pd.factorize(np.asarray(clusters))[0]
    G = c.max() + 1
    s = np.bincount(c, weights=d - d.mean(), minlength=G)
    se = np.sqrt(G / (G - 1) * (s ** 2).sum()) / len(d)
    t, k = d.mean() / se, stats.t.ppf(.5 + conf / 2, G - 1)
    return {"brier_diff": d.mean(), "ci": (d.mean() - k * se, d.mean() + k * se), "t": t, "p": 2 * stats.t.sf(abs(t), G - 1), "n_clusters": int(G)}


def crps(samples, actual):
    """Score of a whole predictive distribution given as draws (rows = forecasts). Same units as the
    variable; equals absolute error for a point forecast. Lower is better."""
    s, a = np.sort(np.atleast_2d(np.asarray(samples, float)), axis=1), np.asarray(actual, float).reshape(-1)
    m = s.shape[1]
    spread = (s * (2 * np.arange(1, m + 1) - m - 1)).sum(1) / (m * (m - 1))     # unbiased E|X-X'|/2
    return np.abs(s - a[:, None]).mean(1) - spread


def pit_test(samples, actual, seed=0):
    """Are predictive distributions the right WIDTH? Rank of each actual among its draws should be
    uniform. U-shaped = overconfident, humped = too wide. 1-step forecasts only."""
    s, a = np.atleast_2d(np.asarray(samples, float)), np.asarray(actual, float)
    rng = np.random.default_rng(seed)
    u = ((s < a[:, None]).sum(1) + rng.random(len(a))) / (s.shape[1] + 1)
    return {"p": stats.kstest(u, "uniform").pvalue, "share_in_middle_80": np.mean((u > .1) & (u < .9)), "pit": u}
