"""Beyond Black-Scholes: American exercise, digitals, touches, barriers, Heston and jump models,
Monte Carlo for path-dependent payoffs. T in years, sigma annual, r and q continuous."""
import numpy as np
from scipy import optimize, stats

from options import black_scholes, implied_vol

N, n = stats.norm.cdf, stats.norm.pdf


def _tree(S, K, T, sigma, r, q, e, steps, divs):
    """Binomial with Black-Scholes in the last step (Broadie-Detemple): smooth in steps."""
    dt = T / steps
    pv = lambda t: sum(a * np.exp(-r * (s - t)) for s, a in divs if t < s <= T)
    s0 = S - pv(0.0)
    if s0 <= 0:
        raise ValueError("dividends are worth more than the stock")
    u = np.exp(sigma * np.sqrt(dt))
    p, df = (np.exp((r - q) * dt) - 1 / u) / (u - 1 / u), np.exp(-r * dt)
    if not 0 < p < 1:
        raise ValueError("volatility too small for this many steps: use more steps")
    node = lambda i: s0 * u ** (2.0 * np.arange(i + 1) - i)
    x = node(steps - 1)
    v = np.maximum(black_scholes(x, K, dt, sigma, r, q, "call" if e > 0 else "put")["price"], e * (x + pv((steps - 1) * dt) - K))
    keep = {steps - 1: v}
    for i in range(steps - 2, -1, -1):
        v = np.maximum(df * (p * v[1:] + (1 - p) * v[:-1]), e * (node(i) + pv(i * dt) - K))
        if i < 3:
            keep[i] = v
    a, b = keep[1], keep[2]
    x1, x2 = node(1), node(2)
    d_up, d_dn = (b[2] - b[1]) / (x2[2] - x2[1]), (b[1] - b[0]) / (x2[1] - x2[0])
    return np.array([keep[0][0], (a[1] - a[0]) / (x1[1] - x1[0]), (d_up - d_dn) / ((x2[2] - x2[0]) / 2), (b[1] - keep[0][0]) / (2 * dt)])


def american(S, K, T, sigma, r=0.0, q=0.0, kind="put", dividends=(), steps=200):
    """American option (US single stocks and ETFs). dividends: [(years from now, cash)]; use q for
    a yield. early_exercise_value is what Black-Scholes misses: about 0 for calls without a
    dividend, real for in-the-money puts and for calls just before a dividend."""
    e, divs = {"call": 1, "put": -1}[kind], list(dividends)
    v = 2 * _tree(S, K, T, sigma, r, q, e, steps, divs) - _tree(S, K, T, sigma, r, q, e, steps // 2, divs)
    pv = sum(a * np.exp(-r * s) for s, a in divs if 0 < s <= T)
    eu, intr = float(black_scholes(S - pv, K, T, sigma, r, q, kind)["price"]), max(e * (S - K), 0.0)
    price = max(float(v[0]), eu, intr)
    return {"price": price, "delta": float(v[1]), "gamma": float(v[2]), "theta": float(v[3]), "european": eu,
            "early_exercise_value": price - eu, "exercise_now": bool(intr > 0 and price - intr < 1e-6 * K)}


def american_implied_vol(price, S, K, T, r=0.0, q=0.0, kind="put", dividends=(), steps=100):
    """Implied vol of an American price. NaN if at or below what immediate exercise pays."""
    e = 1 if kind == "call" else -1
    if price <= max(e * (S - K), 0) + 1e-9 * S:
        return np.nan
    f = lambda v: american(S, K, T, v, r, q, kind, dividends, steps)["price"] - price
    lo = max(0.01, 1.5 * abs(r - q) * np.sqrt(T / (steps // 2)))
    if f(lo) > 0 or f(5.0) < 0:
        return np.nan
    return float(optimize.brentq(f, lo, 5.0, xtol=1e-7))


def digital(S, K, T, sigma, r=0.0, q=0.0, kind="call", dvol_dK=0.0):
    """Pays 1 if it FINISHES beyond K. dvol_dK: slope of the smile at K, worth several points of
    price; with a fitted smile use prob_above() instead. gamma explodes near K close to expiry:
    traders hedge it as a narrow call spread, whose width is the real cost."""
    e = 1 if kind == "call" else -1
    sT = sigma * np.sqrt(T)
    d2 = (np.log(S / K) + (r - q) * T) / sT - sT / 2
    df = np.exp(-r * T)
    vega = black_scholes(S, K, T, sigma, r, q)["vega"]
    return {"price": float(df * N(e * d2) - e * vega * dvol_dK), "delta": float(e * df * n(d2) / (S * sT)),
            "gamma": float(-e * df * n(d2) * (d2 + sT) / (S * sT) ** 2), "vega": float(-e * df * n(d2) * (d2 / sigma + np.sqrt(T)))}


def _shift(S, H, sigma, monitor_dt):
    return H * np.exp(np.sign(H - S) * 0.5826 * sigma * np.sqrt(monitor_dt)) if monitor_dt else H


def touch(S, H, T, sigma, r=0.0, q=0.0, pay_at="hit", monitor_dt=None):
    """Pays 1 if H is TOUCHED before T, at the hit or at expiry. no_touch pays 1 at expiry if it is
    not. monitor_dt: the price is only checked at these intervals, which makes a touch rarer.
    One flat vol: with a smile the market price can differ by several points."""
    H = _shift(S, H, sigma, monitor_dt)
    df, sT = np.exp(-r * T), sigma * np.sqrt(T)
    if H == S:
        return {"price": 1.0 if pay_at == "hit" else float(df), "probability": 1.0, "no_touch": 0.0}
    u, h = np.sign(H - S), np.log(H / S)
    nu = r - q - sigma ** 2 / 2
    leg = lambda m, c: np.exp(h * (nu + c * m) / sigma ** 2 + stats.norm.logcdf(-u * (h + c * m * T) / sT))
    p = float(leg(abs(nu), 1) + leg(abs(nu), -1))
    m = np.sqrt(nu ** 2 + 2 * r * sigma ** 2)
    at_hit = float(leg(m, 1) + leg(m, -1))
    return {"price": at_hit if pay_at == "hit" else float(df * p), "probability": p, "no_touch": float(df * (1 - p))}


def stay_inside(S, low, high, T, sigma, r=0.0, q=0.0, monitor_dt=None):
    """Pays 1 at expiry if the price never leaves (low, high): a double no-touch, or a range bet."""
    if not low < S < high:
        return {"price": 0.0, "probability": 0.0}
    lo, hi = np.log(_shift(S, low, sigma, monitor_dt) / S), np.log(_shift(S, high, sigma, monitor_dt) / S)
    L, nu, v = hi - lo, r - q - sigma ** 2 / 2, sigma ** 2 * T
    a = nu / sigma ** 2
    k = np.arange(-(int(6 * np.sqrt(v) / L) + 3), int(6 * np.sqrt(v) / L) + 4)
    F = lambda c: np.exp(a * c) * (N((hi - c - nu * T) / np.sqrt(v)) - N((lo - c - nu * T) / np.sqrt(v)))
    p = float(np.clip((F(2 * k * L) - F(2 * hi - 2 * k * L)).sum(), 0, 1))         # images of both walls
    return {"price": float(np.exp(-r * T) * p), "probability": p}


def barrier(S, K, H, T, sigma, r=0.0, q=0.0, kind="call", knock="out", monitor_dt=None):
    """Knock-in / knock-out call or put, no rebate (Reiner-Rubinstein). H below S is a down
    barrier, above S an up barrier. in + out = plain option. An up-and-out call close to its
    barrier has a delta that flips sign: hedging cost there is far above the formula."""
    if knock not in ("in", "out"):
        raise ValueError("knock is 'in' or 'out'")
    full = float(black_scholes(S, K, T, sigma, r, q, kind)["price"])
    if H == S:
        return full if knock == "in" else 0.0
    down, H = H < S, _shift(S, H, sigma, monitor_dt)
    f, e, sT = (1 if kind == "call" else -1), (1 if down else -1), sigma * np.sqrt(T)
    mu = (r - q) / sigma ** 2 - 0.5
    dq, dr = S * np.exp(-q * T), K * np.exp(-r * T)

    def part(x, z, power):
        a = np.log(x) / sT + (1 + mu) * sT
        P = (H / S) ** (2 * mu) if power else 1.0
        return f * dq * P * ((H / S) ** 2 if power else 1.0) * N(z * a) - f * dr * P * N(z * (a - sT))
    A, B, C, D = part(S / K, f, 0), part(S / H, f, 0), part(H * H / (S * K), e, 1), part(H / S, e, 1)
    if kind == "call":
        v = (C if K >= H else A - B + D) if down else (A if K >= H else B - C + D)
    else:
        v = (B - C + D if K >= H else A) if down else (A - B + D if K >= H else C)
    v = min(max(float(v), 0.0), full)
    return v if knock == "in" else full - v


def _cf(u, T, p):
    """Characteristic function of ln(S_T / forward)."""
    iu = 1j * u
    if "v0" in p:
        k, x, b = p["kappa"], p["xi"], p["kappa"] - p["rho"] * p["xi"] * iu
        d = np.sqrt(b * b + x * x * (iu + u * u))
        g, ed = (b - d) / (b + d), np.exp(-d * T)
        out = k * p["theta"] / x ** 2 * ((b - d) * T - 2 * np.log((1 - g * ed) / (1 - g))) + (b - d) / x ** 2 * (1 - ed) / (1 - g * ed) * p["v0"]
    else:
        out = -0.5 * p["sigma"] ** 2 * T * (iu + u * u)
    if p.get("jump_rate", 0.0):
        m, s = p["jump_mean"], p["jump_sd"]
        out = out + p["jump_rate"] * T * (np.exp(iu * m - s * s * u * u / 2) - 1 - iu * (np.exp(m + s * s / 2) - 1))
    return np.exp(out)


_GL = np.polynomial.legendre.leggauss(48)


def model_price(S, K, T, params, r=0.0, q=0.0, kind="call"):
    """Option price under jumps and/or random volatility, by Fourier integral (Lewis). params:
    Merton {sigma, jump_rate, jump_mean, jump_sd}; Heston {v0, kappa, theta, xi, rho} (variances,
    not vols); both sets together = Bates. Jump sizes are in logs, jump_rate per year."""
    K = np.atleast_1d(np.asarray(K, float))
    k = np.log(S / K) + (r - q) * T
    var = (min(params["v0"], params["theta"]) if "v0" in params else params["sigma"] ** 2)
    top = max(100.0, 40 / np.sqrt(var * T))
    edges = [0.0, 0.5]
    while edges[-1] < top:
        edges.append(min(edges[-1] * 2, edges[-1] + 60 / max(np.abs(k).max(), 1e-3), top))
    e = np.array(edges)
    u = ((e[1:] + e[:-1])[:, None] / 2 + np.diff(e)[:, None] / 2 * _GL[0]).ravel()
    w = (np.diff(e)[:, None] / 2 * _GL[1]).ravel()
    I = (np.exp(1j * np.outer(k, u)) * _cf(u - 0.5j, T, params) / (u * u + 0.25)).real @ w
    c = S * np.exp(-q * T) - np.sqrt(S * K) * np.exp(-(r + q) * T / 2) / np.pi * I
    if kind == "put":
        c = c - S * np.exp(-q * T) + K * np.exp(-r * T)
    c = np.maximum(c, 0.0)
    return float(c[0]) if len(c) == 1 else c


_BOX = {"sigma": (.01, 5), "v0": (1e-4, 9), "kappa": (.05, 30), "theta": (1e-4, 9), "xi": (.02, 10), "rho": (-.99, .99),
        "jump_rate": (0, 60), "jump_mean": (-.6, .4), "jump_sd": (.005, .6)}


def calibrate_model(strikes, expiries, vols, S, model="heston", r=0.0, q=0.0):
    """Fit 'merton', 'heston' or 'bates' to implied vols (one row per quote: strike, T, vol).
    rmse_vol in vol units: compare it with half the bid-ask in vol. at_bounds lists parameters the
    quotes do not pin down; kappa and xi trade off against each other, so never read them alone."""
    K, T, V = (np.asarray(x, float) for x in (strikes, expiries, vols))
    names = {"merton": ["sigma"], "heston": ["v0", "kappa", "theta", "xi", "rho"], "bates": ["v0", "kappa", "theta", "xi", "rho"]}[model]
    names = names + (["jump_rate", "jump_mean", "jump_sd"] if model != "heston" else [])
    if len(V) < len(names) + 2:
        raise ValueError(f"{model} has {len(names)} parameters: too few quotes")
    b = black_scholes(S, K, T, V, r, q)
    vega = np.maximum(b["vega"], 0.05 * b["vega"].max())
    lo, hi = np.array([_BOX[x] for x in names]).T
    dv = np.median(V)

    def err(z):
        p, out = dict(zip(names, z)), np.empty(len(V))
        for t in np.unique(T):
            i = T == t
            out[i] = (model_price(S, K[i], t, p, r, q) - b["price"][i]) / vega[i]
        return np.nan_to_num(out, nan=1.0, posinf=1.0, neginf=-1.0)
    best = None
    for rho, jm in ((-.6, -.1), (0.0, 0.0), (.4, .05)):
        g = {"sigma": dv * .8, "v0": dv ** 2, "kappa": 3.0, "theta": dv ** 2, "xi": 2 * dv, "rho": rho, "jump_rate": 1.0, "jump_mean": jm, "jump_sd": .1}
        f = optimize.least_squares(err, np.clip([g[x] for x in names], lo + 1e-6, hi - 1e-6), bounds=(lo, hi), x_scale=np.maximum(np.abs([g[x] for x in names]), .05), max_nfev=200)
        best = f if best is None or f.cost < best.cost else best
    p = dict(zip(names, map(float, best.x)))
    return {"params": p, "rmse_vol": float(np.sqrt(np.mean(best.fun ** 2))), "worst_vol": float(np.abs(best.fun).max()),
            "at_bounds": [x for x, z, a, c in zip(names, best.x, lo, hi) if min(z - a, c - z) < 1e-3 * (c - a) and x != "v0" and x != "theta"]}


def monte_carlo(payoff, S, T, sigma, steps, r=0.0, q=0.0, paths=100_000, seed=0):
    """Price any path-dependent payoff in a Black-Scholes world. payoff(paths) gets an array paths x
    (steps+1), first column S, and returns one number per path. Antithetic, with the final price as
    control variate. Report se. Barriers checked at grid times only: use touch() or barrier()."""
    rng, dt = np.random.default_rng(seed), T / steps
    z = rng.standard_normal((paths // 2, steps))
    df, out, ctl = np.exp(-r * T), [], []
    for s in (1, -1):
        x = S * np.exp(np.cumsum((r - q - sigma ** 2 / 2) * dt + s * sigma * np.sqrt(dt) * z, axis=1))
        x = np.column_stack([np.full(len(x), float(S)), x])
        out.append(np.asarray(payoff(x), float))
        ctl.append(x[:, -1])
    y, c = (out[0] + out[1]) / 2 * df, (ctl[0] + ctl[1]) / 2
    C = np.cov(y, c)
    y = y - (C[0, 1] / C[1, 1] if C[1, 1] > 0 else 0.0) * (c - S * np.exp((r - q) * T))
    return {"price": float(y.mean()), "se": float(y.std(ddof=1) / np.sqrt(len(y)))}
