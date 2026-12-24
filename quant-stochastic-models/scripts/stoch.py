"""Brownian motion, OU, jumps, barriers, Poisson and Hawkes processes, Markov chains, control."""
import numpy as np
import pandas as pd
from scipy import integrate, optimize, stats


# ---------- diffusions ----------
def simulate_gbm(s0, mu, sigma, T, steps, paths, seed=0, jump_rate=0.0, jump_mean=0.0, jump_sd=0.0):
    """Exact GBM, plus Merton jumps if jump_rate > 0 (log jump sizes normal). mu is the growth
    rate of the EXPECTED price, jumps compensated: E[S_T] = s0 exp(mu T). The median path grows
    at mu - sigma^2/2 only."""
    rng, dt = np.random.default_rng(seed), T / steps
    comp = jump_rate * (np.exp(jump_mean + jump_sd ** 2 / 2) - 1)
    x = (mu - sigma ** 2 / 2 - comp) * dt + sigma * np.sqrt(dt) * rng.standard_normal((paths, steps))
    if jump_rate:
        n = rng.poisson(jump_rate * dt, x.shape)
        x += n * jump_mean + np.sqrt(n) * jump_sd * rng.standard_normal(x.shape)
    return s0 * np.exp(np.c_[np.zeros(paths), x.cumsum(1)])


def simulate_ou(x0, kappa, theta, sigma, T, steps, paths, seed=0):
    """Exact Ornstein-Uhlenbeck: any step size is right (an Euler step is not)."""
    rng, dt = np.random.default_rng(seed), T / steps
    a = np.exp(-kappa * dt)
    sd = sigma * np.sqrt((1 - a * a) / (2 * kappa))
    x = np.empty((paths, steps + 1))
    x[:, 0] = x0
    for i in range(steps):
        x[:, i + 1] = theta + (x[:, i] - theta) * a + sd * rng.standard_normal(paths)
    return x


def fit_gbm(prices, dt):
    """Volatility is learned from many points, drift only from elapsed TIME: its error is
    sigma/sqrt(years) however finely you sample."""
    r = np.diff(np.log(np.asarray(prices, float)))
    s = r.std(ddof=1) / np.sqrt(dt)
    T = len(r) * dt
    return {"sigma": s, "sigma_se": s / np.sqrt(2 * len(r)), "mu": r.mean() / dt + s * s / 2, "mu_se": s / np.sqrt(T)}


def fit_ou(x, dt):
    """Exact maximum likelihood by AR(1). kappa is biased UP (reversion looks too quick): get its
    uncertainty from half_life() in quant-timeseries-pairs before trading on it."""
    x = np.asarray(x, float)
    f = stats.linregress(x[:-1], x[1:])
    a = f.slope
    if not 0 < a < 1:
        return {"kappa": 0.0 if a >= 1 else np.inf, "theta": np.nan, "sigma": np.nan, "stationary_sd": np.nan}
    k = -np.log(a) / dt
    res = x[1:] - f.intercept - a * x[:-1]
    s = np.sqrt((res ** 2).mean() * 2 * k / (1 - a * a))
    return {"kappa": k, "theta": f.intercept / (1 - a), "sigma": s, "stationary_sd": s / np.sqrt(2 * k),
            "half_life": np.log(2) / k}


def ou_bands(kappa, sigma, cost):
    """Symmetric entry level that maximises profit per unit time for a mean-reverting spread
    (Bertram 2010): enter at -d, flip at +d, always in the market, paying `cost` (same units as
    the spread) per flip. Parameters are taken as known, so treat the profit as a ceiling."""
    sd = sigma / np.sqrt(2 * kappa)
    passage = lambda z: np.sqrt(2 * np.pi) * integrate.quad(lambda u: np.exp(u * u / 2) * stats.norm.cdf(u), -z, z)[0] / kappa
    rate = lambda z: (2 * z * sd - cost) / passage(z)
    z = optimize.minimize_scalar(lambda v: -rate(v), bounds=(max(cost / (2 * sd), 1e-4), 8 + cost / sd), method="bounded").x
    return {"entry_sd": z, "entry": z * sd, "profit_per_time": max(rate(z), 0.0), "time_per_trade": passage(z),
            "stationary_sd": sd}


def leveraged_return(leverage, underlying_return, realised_variance):
    """Continuously rebalanced L-times product: (1+R)^L exp(-(L^2-L)/2 * V). V = total (not
    annualised) realised variance of the underlying. Before fees, financing and tracking."""
    return (1 + underlying_return) ** leverage * np.exp(-(leverage ** 2 - leverage) / 2 * realised_variance) - 1


# ---------- barriers ----------
def touch_probability(s, barrier, sigma, T, mu=0.0, monitor_dt=None):
    """Probability a GBM touches `barrier` before T. mu = expected growth rate of the price.
    monitor_dt: touches checked only at these intervals (Broadie-Glasserman-Kou correction);
    discrete checking misses touches, by a lot when dt is not tiny."""
    b, v = np.log(barrier / s), mu - sigma ** 2 / 2
    if b == 0:
        return 1.0
    u = np.sign(b)
    if monitor_dt:
        b += u * 0.5826 * sigma * np.sqrt(monitor_dt)
    b, v = abs(b), u * v
    sT = sigma * np.sqrt(T)
    return float(stats.norm.cdf((v * T - b) / sT) + np.exp(2 * v * b / sigma ** 2 + stats.norm.logcdf((-b - v * T) / sT)))


def bridge_touch_probability(x0, x1, barrier, sigma, dt):
    """Probability the path crossed `barrier` BETWEEN two observed log prices on the same side."""
    if (x0 - barrier) * (x1 - barrier) <= 0:
        return 1.0
    return float(np.exp(-2 * (x0 - barrier) * (x1 - barrier) / (sigma ** 2 * dt)))


def exit_probabilities(take_profit, stop_loss, mu, sigma):
    """Which is hit first, and how long it takes. Distances are positive log moves; mu = drift of
    the LOG price. With mu = 0 the win rate is stop/(stop+target) for ANY levels: a 90% win rate
    from a tight target and a wide stop is arithmetic, not skill."""
    a, b = take_profit, stop_loss
    th = 2 * mu / sigma ** 2
    p = b / (a + b) if abs(th) * (a + b) < 1e-9 else np.expm1(-th * -b) / (np.expm1(th * b) - np.expm1(-th * a))
    t = a * b / sigma ** 2 if abs(th) * (a + b) < 1e-9 else (p * a - (1 - p) * b) / mu
    return {"p_target_first": float(p), "expected_time": float(t), "expected_log_pnl": float(p * a - (1 - p) * b)}


# ---------- event arrival ----------
def poisson_rate(n, exposure, conf=0.95):
    """Rate with an exact interval. n = 0 still gives a useful upper bound (about 3/exposure)."""
    a = (1 - conf) / 2
    return {"rate": n / exposure, "ci": ((stats.chi2.ppf(a, 2 * n) / 2 if n else 0.0) / exposure,
                                         stats.chi2.ppf(1 - a, 2 * n + 2) / 2 / exposure)}


def compare_rates(n1, t1, n2, t2):
    """Are two Poisson rates equal? Exact conditional test. Wrong for clustered events: check
    dispersion() first, and test events rather than fills."""
    return {"ratio": (n1 / t1) / (n2 / t2) if n2 else np.inf, "p": stats.binomtest(n1, n1 + n2, t1 / (t1 + t2)).pvalue}


def dispersion(counts):
    """Variance/mean of counts in equal bins. 1 = Poisson; above = clustered (trades always are)."""
    c = np.asarray(counts, float)
    d = c.var(ddof=1) / c.mean()
    return {"index": d, "p_overdispersed": stats.chi2.sf(d * (len(c) - 1), len(c) - 1)}


def simulate_hawkes(mu, alpha, beta, T, seed=0):
    """Times of a Hawkes process, intensity mu + sum alpha*beta*exp(-beta*(t-ti)). alpha = the
    branching ratio, must be < 1."""
    if alpha >= 1:
        raise ValueError("alpha >= 1 explodes")
    rng = np.random.default_rng(seed)
    gen = rng.uniform(0, T, rng.poisson(mu * T))
    out = [gen]
    while len(gen):
        k = rng.poisson(alpha, len(gen))
        gen = np.repeat(gen, k) + rng.exponential(1 / beta, k.sum())
        gen = gen[gen < T]
        out.append(gen)
    return np.sort(np.concatenate(out))


def _hawkes_kernel(t, beta):
    A = np.zeros(len(t))
    e = np.exp(-beta * np.diff(t))
    for i in range(1, len(t)):
        A[i] = e[i - 1] * (1 + A[i - 1])
    return A


def fit_hawkes(times, T=None, baseline_bins=1):
    """Self-exciting arrivals by maximum likelihood: which share of events is triggered by other
    events (branching ratio), and how quickly excitement fades.

    A baseline that varies through the day LOOKS like self-excitation: raise baseline_bins until
    the branching ratio settles. Duplicate timestamps (one order sweeping levels) also fake it:
    they must be merged first. gof_p: time-rescaling test; small = wrong shape, e.g. several
    time scales at once."""
    t = np.sort(np.asarray(times, float))
    t0 = t[0] if T is None else 0.0
    t = t - t0
    T = t[-1] if T is None else T
    if (np.diff(t) == 0).any():
        raise ValueError("duplicate times: merge simultaneous events first")
    n, m = len(t), baseline_bins
    w = T / m
    b = np.minimum((t / w).astype(int), m - 1)
    cnt = np.bincount(b, minlength=m)

    def unpack(p):
        return np.exp(p[:m]), 1 / (1 + np.exp(-p[m])), np.exp(p[m + 1])

    def nll(p):
        mu, a, be = unpack(p)
        lam = mu[b] + a * be * _hawkes_kernel(t, be)
        return -(np.log(lam).sum() - mu.sum() * w - a * (1 - np.exp(-be * (T - t))).sum())
    best = None
    for be0 in (0.3, 3, 30):
        x0 = np.r_[np.log(np.maximum(cnt / w, 0.1 / w) * 0.6), 0.0, np.log(be0 * n / T)]
        f = optimize.minimize(nll, x0, method="L-BFGS-B")
        best = f if best is None or f.fun < best.fun else best
    mu, a, be = unpack(best.x)
    ll0 = (cnt[cnt > 0] * np.log(cnt[cnt > 0] / w)).sum() - n
    lr = 2 * (-best.fun - ll0)
    A = _hawkes_kernel(t, be)
    cum = np.r_[0, mu.cumsum()][b] * w + mu[b] * (t - b * w)
    comp = cum + a * (np.arange(n) - A)
    gaps = np.diff(comp)
    return {"mu": mu if m > 1 else float(mu[0]), "branching": float(a), "beta": float(be), "half_life": float(np.log(2) / be),
            "vs_poisson_p": float(stats.chi2.sf(max(lr, 0), 2)), "gof_p": float(stats.kstest(gaps, "expon").pvalue), "n": n}


# ---------- Markov chains and control ----------
def markov_chain(states):
    """Transition matrix, long-run shares, and whether today's state tells you anything about the
    next one (chi-square against independence)."""
    s = pd.Series(np.asarray(states))
    c = pd.crosstab(s.shift().iloc[1:].astype(s.dtype), s.iloc[1:]).reindex(index=sorted(s.unique()), columns=sorted(s.unique()), fill_value=0)
    P = c.div(c.sum(axis=1), axis=0).fillna(0.0)
    vals, vecs = np.linalg.eig(P.to_numpy().T)
    pi = np.real(vecs[:, np.argmin(np.abs(vals - 1))])
    keep = c.loc[c.sum(axis=1) > 0, c.sum(axis=0) > 0]
    return {"P": P, "stationary": pd.Series(pi / pi.sum(), P.index), "counts": c,
            "independence_p": float(stats.chi2_contingency(keep, correction=False).pvalue)}


def hitting(P, targets):
    """Expected steps to reach any target state, from every state."""
    P = pd.DataFrame(P)
    rest = [s for s in P.index if s not in set(targets)]
    Q = P.loc[rest, rest].to_numpy(float)
    return pd.Series(np.linalg.solve(np.eye(len(rest)) - Q, np.ones(len(rest))), rest).reindex(P.index, fill_value=0.0)


def solve_mdp(P, R, discount, tol=1e-10):
    """Optimal policy of a finite control problem: the discretised form of an HJB equation.
    P: actions x states x states; R: actions x states expected reward. Put costs and risk
    penalties in R. Policy iteration, exact to linear-algebra precision."""
    P, R = np.asarray(P, float), np.asarray(R, float)
    if not np.allclose(P.sum(2), 1):
        raise ValueError("every row of P must sum to 1")
    n = R.shape[1]
    pol, idx = np.zeros(n, int), np.arange(n)
    for _ in range(10_000):
        V = np.linalg.solve(np.eye(n) - discount * P[pol, idx], R[pol, idx])
        Q = R + discount * P @ V
        new = np.where(Q.max(0) > Q[pol, idx] + tol, Q.argmax(0), pol)
        if (new == pol).all():
            return {"policy": pol, "value": V, "q": Q}
        pol = new
    raise RuntimeError("no convergence")
