"""How much to bet: Kelly and its safer variants, drawdown limits, volatility targeting.

Kelly maximises long-run growth IF the probabilities are right. Over-betting is worse than
under-betting: at twice Kelly growth is zero, beyond it you go broke with a winning edge.
"""
import numpy as np
import pandas as pd
from scipy import optimize, stats


def kelly_binary(p, price, fee=0.0, no_price=None):
    """Fraction of bankroll for a contract paying 1 if it happens, bought at `price` (0-1). fee per
    contract. The NO side is considered only when you give its real ask as no_price: 1 - price is
    the YES bid side, not a price you can buy NO at."""
    def f(q, c):
        return max((q - c) / (1 - c), 0.0) if 0 < c < 1 else 0.0
    y, n = f(p, price + fee), 0.0 if no_price is None else f(1 - p, no_price + fee)
    s, k, q, c = ("yes", y, p, price + fee) if y >= n else ("no", n, 1 - p, no_price + fee)
    if k == 0:
        return {"side": None, "full": 0.0, "half": 0.0, "edge_per_dollar": 0.0, "growth": 0.0}
    return {"side": s, "full": k, "half": k / 2, "edge_per_dollar": q / c - 1,
            "growth": q * np.log(1 - k + k / c) + (1 - q) * np.log(1 - k) if k < 1 else np.inf}


def kelly_odds(p, win, loss=1.0):
    """Win `win` per unit with probability p, else lose `loss` per unit."""
    return max(p / loss - (1 - p) / win, 0.0)


def shrunk_probability(p_model, p_market, weight):
    """Blend with the market (its MID) in log-odds before sizing: 1 = model only, 0 = market only.
    Get the weight from market_weight() in quant-forecasting, not from a feeling."""
    L = lambda q: np.log(q / (1 - q))
    z = weight * L(np.asarray(p_model, float)) + (1 - weight) * L(np.asarray(p_market, float))
    return 1 / (1 + np.exp(-z))


def kelly_uncertain(p, p_se, price, fee=0.0, draws=20000, seed=0):
    """Kelly when p is itself an estimate (Baker-McHale): bet the shrink*Kelly rule whose growth is
    best on average over p's error. Falls to zero as the error approaches the edge."""
    v = p_se ** 2
    if v >= p * (1 - p):
        raise ValueError("p_se is too large for a probability")
    m = p * (1 - p) / v - 1
    est = np.random.default_rng(seed).beta(p * m, (1 - p) * m, draws)         # what we might have estimated
    c = price + fee
    k = np.clip((est - c) / (1 - c), 0, None)                                  # stake we would then place
    g = lambda s: -(p * np.log(1 - s * k + s * k / c) + (1 - p) * np.log(np.maximum(1 - s * k, 1e-300))).mean()
    s = optimize.minimize_scalar(g, bounds=(0, 1), method="bounded").x if p > c else 0.0
    full = max((p - c) / (1 - c), 0.0)
    return {"full": full, "shrink": float(s), "fraction": float(s * full)}


def stake_against_market(p_model, p_mid, price, weight, weight_se, fee=0.0, conf=0.95):
    """Stake on a new contract at `price` (the ask), given what history says the model is worth next
    to the market: weight and weight_se from market_weight(). proven=False means the weight is not
    clearly above zero at the certainty `conf` and the stake is 0; if_true is then the size IF the estimate were right."""
    L = lambda q: np.log(q / (1 - q))
    p = float(shrunk_probability(p_model, p_mid, np.clip(weight, 0, 1)))
    se = abs(L(p_model) - L(p_mid)) * weight_se * p * (1 - p)
    k = kelly_uncertain(p, max(se, 1e-4), price, fee)["fraction"]
    ok = bool(weight > stats.norm.ppf(.5 + conf / 2) * weight_se)
    return {"fraction": k if ok else 0.0, "proven": ok, "p": p, "p_se": se, "if_true": k}


def kelly_outcomes(probs, prices, budget=1.0):
    """One event, several mutually exclusive outcomes (election winner, price bucket): joint optimum.
    Sizing each alone over-bets. Buys can be right even on an outcome with no edge, as a hedge.
    probs must sum to 1 (add an 'other' outcome priced at 1 if needed)."""
    p, c = np.asarray(probs, float), np.asarray(prices, float)
    if not np.isclose(p.sum(), 1):
        raise ValueError("probs must sum to 1")
    n = len(p)
    f = lambda x: -(p * np.log(np.maximum(1 - x.sum() + x / c, 1e-12))).sum()
    r = optimize.minimize(f, np.full(n, .5 * budget / n), bounds=[(0, budget)] * n, method="SLSQP",
                          constraints=[{"type": "ineq", "fun": lambda x: min(budget, 1 - 1e-9) - x.sum()}], options={"ftol": 1e-14, "maxiter": 1000})
    x = np.where(r.x < 1e-6, 0, r.x)
    return {"fractions": x, "growth": -f(x), "total": x.sum()}


def kelly_empirical(r, clusters=None, reps=2000, seed=0, conf=0.95):
    """Growth-optimal fraction from observed returns per unit staked (fat tails included).
    full: treats the sample as the truth. cautious: 20th percentile over resamples, and 0 unless
    the mean is positive at the certainty `conf` (two-sided, cluster t-test). clusters: bets that resolve
    together. Losses worse than any seen are not in here, so full is a ceiling."""
    s0 = pd.Series(np.asarray(r, float))
    ids = np.arange(len(s0)) if clusters is None else pd.factorize(np.asarray(clusters))[0]
    x, ids = s0[s0.notna()].to_numpy(), pd.factorize(ids[s0.notna().to_numpy()])[0]
    groups = np.split(np.argsort(ids, kind="stable"), np.cumsum(np.bincount(ids))[:-1])
    G = len(groups)
    e = np.bincount(ids, weights=x - x.mean())
    se = np.sqrt(G / (G - 1) * (e ** 2).sum()) / len(x) if G > 1 else np.inf
    proven = bool(x.mean() > stats.t.ppf(.5 + conf / 2, G - 1) * se) if G > 1 else False

    def best(s):
        if s.mean() <= 0:
            return 0.0
        if s.min() >= 0:
            return np.inf
        g = lambda f: (s / (1 + f * s)).mean()
        hi = -1 / s.min() * (1 - 1e-9)
        return optimize.brentq(g, 0, hi) if g(hi) < 0 else hi
    rng = np.random.default_rng(seed)
    bs = [best(x[np.concatenate([groups[i] for i in rng.integers(0, G, G)])]) for _ in range(reps)] if proven else [0.0]
    f = best(x)
    return {"full": f, "half": f / 2, "cautious": float(np.quantile(bs, 0.2, method="lower")), "proven": proven, "n": len(x), "n_clusters": G}


def kelly_portfolio(scenarios, max_gross=None, long_only=False):
    """Joint Kelly for simultaneous bets from return scenarios (rows = joint outcomes, columns =
    bets). Handles correlation: ten correlated bets are not ten bets. Shrink expected returns
    first; optimising raw sample means mostly sizes up the noise."""
    R = np.asarray(pd.DataFrame(scenarios), float)
    n = R.shape[1]
    f = lambda w: -np.log(np.maximum(1 + R @ w, 1e-12)).mean()
    j = lambda w: -(R / np.maximum(1 + R @ w, 1e-12)[:, None]).mean(0)
    # split into long and short parts so that the gross limit is linear
    J = lambda z: np.r_[j(z[:n] - z[n:]), -j(z[:n] - z[n:])]
    cons = [{"type": "ineq", "fun": lambda z: 1 + R @ (z[:n] - z[n:]) - 1e-6}] if len(R) <= 2000 else []
    if max_gross:
        cons.append({"type": "ineq", "fun": lambda z: max_gross - z.sum()})
    r = optimize.minimize(lambda z: f(z[:n] - z[n:]), np.zeros(2 * n), jac=J, method="SLSQP", constraints=cons,
                          bounds=[(0, None)] * n + [(0, 0 if long_only else None)] * n, options={"ftol": 1e-12, "maxiter": 1000})
    w = r.x[:n] - r.x[n:]
    return {"weights": w, "growth": -f(w), "worst_scenario": float((R @ w).min()), "ok": bool(r.success)}


def drawdown_limited(r, max_drawdown, probability, reps=0):
    """Largest fraction, at most Kelly, for which P(ever losing `max_drawdown` from the START) is
    bounded by `probability` (Busseti, Ryu & Boyd 2016): E[(1+f r)^-lam] <= 1 with
    lam = ln(probability)/ln(1-max_drawdown). r: independent bet returns."""
    x = pd.Series(r).dropna().to_numpy(float)
    full = kelly_empirical(x, reps=1)["full"]
    if full == 0 or not np.isfinite(full):
        return {"fraction": full, "kelly": full}
    lam = np.log(probability) / np.log(1 - max_drawdown)
    top = min(full, -1 / x.min() * (1 - 1e-6))
    h = lambda f: np.mean((1 + f * x) ** -lam) - 1
    f = top if h(top) <= 0 else optimize.brentq(h, 1e-9 * top, top) if h(1e-9 * top) < 0 else 0.0
    return {"fraction": float(f), "kelly": float(full), "share_of_kelly": float(f / full)}


def drawdown_distribution(r, horizon=None, block=20, reps=5000, seed=0):
    """Max drawdowns the same returns could have produced in another order (blocks keep vol
    clustering). A backtest shows ONE draw; plan for the 95th percentile."""
    x = pd.Series(r).dropna().to_numpy(float)
    H, rng = horizon or len(x), np.random.default_rng(seed)
    k = int(np.ceil(H / block))
    idx = (rng.integers(0, len(x), (reps, k))[:, :, None] + np.arange(block)).reshape(reps, -1)[:, :H] % len(x)
    eq = np.cumprod(1 + x[idx], axis=1)
    peak = np.maximum.accumulate(np.maximum(eq, 1.0), axis=1)
    dd = -(eq / peak - 1).min(1)
    real = np.r_[1.0, np.cumprod(1 + x)]
    return {"realised": float(-(real / np.maximum.accumulate(real) - 1).min()), "median": float(np.median(dd)),
            "p95": float(np.quantile(dd, 0.95)), "p99": float(np.quantile(dd, 0.99))}


def vol_target(returns, target_ann, periods_per_year, halflife=30, cap=2.0):
    """Leverage for each date from volatility known the period before."""
    v = np.sqrt((pd.Series(returns) ** 2).ewm(halflife=halflife).mean().shift() * periods_per_year)
    return (target_ann / v).clip(upper=cap)
