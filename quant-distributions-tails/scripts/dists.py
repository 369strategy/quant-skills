"""Fit distributions, mix them, add them up, and model the extremes. Losses are POSITIVE in the
tail functions unless stated."""
import numpy as np
import pandas as pd
from scipy import optimize, stats

CANDIDATES = {"normal": stats.norm, "student_t": stats.t, "laplace": stats.laplace, "skew_normal": stats.skewnorm,
              "johnson_su": stats.johnsonsu, "nig": stats.norminvgauss}
POSITIVE = {"lognormal": stats.lognorm, "gamma": stats.gamma, "weibull": stats.weibull_min, "exponential": stats.expon,
            "inverse_gaussian": stats.invgauss}


def _fit(d, x, positive):
    if positive:
        return d.fit(x, floc=0)
    m, s = np.median(x), x.std()                 # standardise: optimisers stall on 1e-3 sized returns
    p = list(d.fit((x - m) / s))
    p[-2], p[-1] = p[-2] * s + m, p[-1] * s
    return tuple(p)


def fit_distributions(x, names=None, positive=False, gof_reps=0, seed=0):
    """Maximum likelihood for several families, ranked by AIC. Lowest AIC is the best of the
    list, not necessarily a good fit: set gof_reps (200+) for a bootstrap KS p-value on the
    winner. The textbook KS p-value is wrong once parameters were estimated from the data."""
    x = pd.Series(x).dropna().to_numpy(float)
    pool = POSITIVE if positive else CANDIDATES
    if positive and (x <= 0).any():
        raise ValueError("positive=True needs strictly positive data")
    rows = []
    for n in names or pool:
        try:
            p = _fit(pool[n], x, positive)
            ll = pool[n].logpdf(x, *p).sum()
        except Exception:                        # a family that cannot be fitted is reported, not hidden
            rows.append({"name": n, "aic": np.nan, "bic": np.nan, "params": None})
            continue
        k = len(p) - positive
        rows.append({"name": n, "aic": 2 * k - 2 * ll, "bic": k * np.log(len(x)) - 2 * ll, "params": tuple(map(float, p))})
    t = pd.DataFrame(rows).sort_values("aic", ignore_index=True)
    out = {"table": t, "best": t["name"][0], "frozen": pool[t["name"][0]](*t["params"][0])}
    if gof_reps:
        out["gof"] = gof_bootstrap(x, pool[out["best"]], positive, gof_reps, seed)
    return out


def gof_bootstrap(x, dist, positive=False, reps=200, seed=0):
    """Parametric-bootstrap KS: refits on every simulated sample. Independent data assumed; with
    volatility clustering, test standardised residuals instead."""
    x, rng = np.asarray(x, float), np.random.default_rng(seed)
    p = _fit(dist, x, positive)
    i = np.arange(len(x) + 1) / len(x)

    def ks(v, q):
        c = dist.cdf(np.sort(v), *q)
        return max((i[1:] - c).max(), (c - i[:-1]).max())
    d = ks(x, p)
    sims = []
    for _ in range(reps):
        y = dist.rvs(*p, size=len(x), random_state=rng)
        sims.append(ks(y, _fit(dist, y, positive)))
    return {"ks": d, "p": (1 + np.sum(np.asarray(sims) >= d)) / (1 + reps)}


class Mixture:
    """Weighted mixture of frozen scipy distributions (calm/crash, hit/miss, regimes)."""

    def __init__(self, weights, parts):
        self.w, self.parts = np.asarray(weights, float), list(parts)
        if not np.isclose(self.w.sum(), 1) or (self.w < 0).any():
            raise ValueError("weights must be >= 0 and sum to 1")

    def pdf(self, x):
        return sum(w * d.pdf(x) for w, d in zip(self.w, self.parts))

    def cdf(self, x):
        return sum(w * d.cdf(x) for w, d in zip(self.w, self.parts))

    def mean(self):
        return float(sum(w * d.mean() for w, d in zip(self.w, self.parts)))

    def std(self):                               # includes the spread BETWEEN the means
        m = self.mean()
        return float(np.sqrt(sum(w * (d.var() + (d.mean() - m) ** 2) for w, d in zip(self.w, self.parts))))

    def ppf(self, q):
        lo = min(d.ppf(q) for d in self.parts)
        hi = max(d.ppf(q) for d in self.parts)
        return lo if np.isclose(lo, hi) else optimize.brentq(lambda v: self.cdf(v) - q, lo, hi)

    def rvs(self, size, seed=0):
        rng = np.random.default_rng(seed)
        z = rng.choice(len(self.w), size, p=self.w)
        out = np.empty(size)
        for i, d in enumerate(self.parts):
            out[z == i] = d.rvs(size=(z == i).sum(), random_state=rng)
        return out


def fit_mixture(x, max_k=3, test_reps=0, seed=0):
    """Gaussian mixture, number of components by BIC. test_reps > 0 adds a bootstrap test of k
    against k-1; the usual chi-square likelihood-ratio table does not apply to mixtures. Two
    components fitted to returns usually mean fat tails, not two real regimes."""
    from sklearn.mixture import GaussianMixture
    x = pd.Series(x).dropna().to_numpy(float)
    m, s = x.mean(), x.std()
    z = ((x - m) / s)[:, None]

    def fit(k, v):
        return GaussianMixture(k, n_init=4, reg_covar=1e-4, tol=1e-5, max_iter=500, random_state=seed).fit(v)
    fits = {k: fit(k, z) for k in range(1, max_k + 1)}
    bic = {k: f.bic(z) for k, f in fits.items()}
    k = min(bic, key=bic.get)
    f = fits[k]
    o = np.argsort(f.means_[:, 0])
    parts = [stats.norm(f.means_[i, 0] * s + m, np.sqrt(f.covariances_[i, 0, 0]) * s) for i in o]
    out = {"k": k, "bic": bic, "weights": f.weights_[o], "means": [p.mean() for p in parts], "sds": [p.std() for p in parts],
           "mixture": Mixture(f.weights_[o] / f.weights_.sum(), parts)}
    if test_reps and k > 1:
        lr = 2 * len(z) * (f.score(z) - fits[k - 1].score(z))
        sims = []
        for _ in range(test_reps):
            y = fits[k - 1].sample(len(z))[0]
            y = y[np.random.default_rng(seed).permutation(len(y))]
            sims.append(2 * len(y) * (fit(k, y).score(y) - fit(k - 1, y).score(y)))
        out["p_vs_fewer"] = (1 + np.sum(np.asarray(sims) >= lr)) / (1 + test_reps)
    return out


def sum_independent(parts, weights=None, n=2 ** 14, tail=1e-7):
    """Distribution of w1*X1 + w2*X2 + ... for INDEPENDENT frozen distributions, by FFT.
    Returns grid x, pdf, cdf and a quantile function. For dependent parts use copula_sample."""
    w = np.ones(len(parts)) if weights is None else np.asarray(weights, float)
    lo = [min(a * d.ppf(tail), a * d.ppf(1 - tail)) for a, d in zip(w, parts)]
    hi = [max(a * d.ppf(tail), a * d.ppf(1 - tail)) for a, d in zip(w, parts)]
    dx = (sum(hi) - sum(lo)) / (n - 1)
    f = np.ones(n // 2 + 1, complex)
    for a, d, l in zip(w, parts, lo):            # probability mass per cell: exact even if spiky
        e = l + (np.arange(n + 1) - 0.5) * dx
        c = d.cdf(e / a) if a > 0 else 1 - d.cdf(e / a)
        f *= np.fft.rfft(np.diff(c))
    p = np.clip(np.fft.irfft(f, n), 0, None)
    p /= p.sum()
    x = sum(lo) + np.arange(n) * dx
    cdf = p.cumsum()
    return {"x": x, "pdf": p / dx, "cdf": cdf, "mean": float(p @ x), "sd": float(np.sqrt(p @ x ** 2 - (p @ x) ** 2)),
            "quantile": lambda q: np.interp(q, cdf - p / 2, x)}


def copula_sample(parts, corr, n, df=None, seed=0):
    """Joint draws with the given marginals. df=None: Gaussian copula, which has NO joint extremes;
    df=3-6: t copula, where crashes arrive together. corr is that of the hidden normals:
    from Kendall's tau, corr = sin(pi/2 tau)."""
    rng = np.random.default_rng(seed)
    z = rng.multivariate_normal(np.zeros(len(parts)), np.asarray(corr, float), n)
    if df:
        z /= np.sqrt(rng.chisquare(df, n) / df)[:, None]
    u = stats.t.cdf(z, df) if df else stats.norm.cdf(z)
    return np.column_stack([d.ppf(u[:, i]) for i, d in enumerate(parts)])


def tail_dependence(x, y, q=0.05):
    """P(y in its worst q | x in its worst q), next to what a Gaussian with the same rank
    correlation would give. Well above Gaussian = diversification fails when you need it."""
    d = pd.DataFrame({"x": np.asarray(x, float), "y": np.asarray(y, float)}).dropna()
    r = d.rank(pct=True)
    both = ((r["x"] <= q) & (r["y"] <= q)).mean() / q
    rho = np.sin(np.pi / 2 * stats.kendalltau(d["x"], d["y"]).statistic)
    z = stats.norm.ppf(q)
    return {"observed": both, "gaussian": stats.multivariate_normal([0, 0], [[1, rho], [rho, 1]]).cdf([z, z]) / q,
            "n_joint": int(round(both * q * len(d)))}


# ---------- extremes ----------
def _gpd(ex):
    xi, _, b = stats.genpareto.fit(ex, floc=0)
    return xi, b


def threshold_table(losses, tails=(0.15, 0.125, 0.10, 0.075, 0.05, 0.035, 0.025)):
    """GPD shape at a range of cut-offs. Choose the LARGEST tail share where the shape has
    settled. If it never settles, extrapolating beyond the data is guesswork."""
    x = pd.Series(losses).dropna().to_numpy(float)
    rows = []
    for p in tails:
        u = np.quantile(x, 1 - p)
        ex = x[x > u] - u
        if len(ex) < 25:
            continue
        xi, b = _gpd(ex)
        rows.append({"tail": p, "threshold": u, "n": len(ex), "shape": xi, "shape_se": (1 + xi) / np.sqrt(len(ex)),
                     "mean_excess": ex.mean()})
    return pd.DataFrame(rows).set_index("tail")


def decluster(losses, threshold, run=5):
    """Peaks of clusters separated by `run` quiet periods, and the extremal index: 1 = extremes
    come alone; 0.3 = in groups of about three. Fit the GPD to peaks when they cluster."""
    x = np.asarray(losses, float)
    i = np.flatnonzero(x > threshold)
    if not len(i):
        raise ValueError("nothing above the threshold")
    c = np.r_[0, (np.diff(i) > run).cumsum()]
    return {"peaks": pd.Series(x[i]).groupby(c).max().to_numpy(), "extremal_index": (c[-1] + 1) / len(i), "n_clusters": int(c[-1] + 1)}


def tail_risk(losses, levels=(0.99, 0.999), tail=0.10, reps=300, conf=0.9, seed=0):
    """VaR and expected shortfall from a GPD tail, with bootstrap intervals. Read the interval,
    not the point: at 99.9% it is often a factor of two wide."""
    x = pd.Series(losses).dropna().to_numpy(float)

    def est(v, L):
        u = np.quantile(v, 1 - tail)
        ex = v[v > u] - u
        xi, b = _gpd(ex)
        r = (1 - L) / (len(ex) / len(v))
        q = u + (b * (r ** -xi - 1) / xi if abs(xi) > 1e-6 else -b * np.log(r))
        return q, (q + b - xi * u) / (1 - xi) if xi < 1 else np.inf, xi
    rng = np.random.default_rng(seed)
    bs = np.array([[est(s, L) for L in levels] for s in (x[rng.integers(0, len(x), len(x))] for _ in range(reps))])
    a = [(1 - conf) / 2, (1 + conf) / 2]
    rows = []
    for j, L in enumerate(levels):
        q, es, xi = est(x, L)
        rows.append({"level": L, "var": q, "var_ci": tuple(np.quantile(bs[:, j, 0], a)), "es": es,
                     "es_ci": tuple(np.quantile(bs[:, j, 1], a)), "beyond_data": (1 - L) * len(x) < 1})
    return {"shape": xi, "shape_ci": tuple(np.quantile(bs[:, 0, 2], a)), "table": pd.DataFrame(rows).set_index("level")}


def block_maxima(losses, block, return_blocks=(10, 50, 100)):
    """GEV fit to the worst loss per block (block=21 -> monthly) and return levels: the loss
    exceeded once every N blocks on average. Needs 30+ blocks."""
    x = np.asarray(losses, float)
    n = len(x) // block
    if n < 20:
        raise ValueError("fewer than 20 blocks")
    m = x[:n * block].reshape(n, block).max(1)
    c, loc, sc = stats.genextreme.fit(m)
    return {"shape": -c, "loc": loc, "scale": sc, "n_blocks": n,
            "return_levels": {N: float(stats.genextreme.ppf(1 - 1 / N, c, loc, sc)) for N in return_blocks}}


def hill(losses, k=None):
    """Tail index alpha from the k largest losses (default 5%). Moments above alpha do not exist:
    alpha < 4 means sample kurtosis is meaningless, alpha < 2 means variance is."""
    x = np.sort(np.asarray(losses, float))[::-1]
    k = k or max(int(0.05 * len(x)), 10)
    if x[k] <= 0:
        raise ValueError("k reaches non-positive losses")
    a = 1 / np.log(x[:k] / x[k]).mean()
    return {"alpha": a, "se": a / np.sqrt(k), "k": k}
