"""Black-Scholes and Black-76, implied volatility, smiles, implied probabilities, hedging.

T in years, sigma annual, r and q continuously compounded. Options on futures/perps: pass the
futures price as S and q = r (that is Black-76). Array inputs broadcast.
"""
import numpy as np
import pandas as pd
from scipy import optimize, stats

N, n = stats.norm.cdf, stats.norm.pdf


def black_scholes(S, K, T, sigma, r=0.0, q=0.0, kind="call"):
    """Price and Greeks. vega per 1.00 of vol (divide by 100 for a vol point), theta per YEAR
    (divide by 365), gamma per 1.00 of spot."""
    S, K, T, sigma = (np.asarray(v, float) for v in (S, K, T, sigma))
    e = 1 if kind == "call" else -1
    if kind not in ("call", "put"):
        raise ValueError("kind is 'call' or 'put'")
    sT = np.maximum(sigma * np.sqrt(T), 1e-12)
    d1 = (np.log(S / K) + (r - q) * T) / sT + sT / 2
    d2 = d1 - sT
    dq, dr = np.exp(-q * T), np.exp(-r * T)
    vega = S * dq * n(d1) * np.sqrt(T)
    return {"price": e * (S * dq * N(e * d1) - K * dr * N(e * d2)), "delta": e * dq * N(e * d1),
            "gamma": dq * n(d1) / (S * sT), "vega": vega,
            "theta": -S * dq * n(d1) * sigma / (2 * np.sqrt(np.maximum(T, 1e-12))) - e * r * K * dr * N(e * d2) + e * q * S * dq * N(e * d1),
            "rho": e * K * T * dr * N(e * d2), "vanna": -dq * n(d1) * d2 / np.maximum(sigma, 1e-12),
            "volga": vega * d1 * d2 / np.maximum(sigma, 1e-12), "prob_itm": N(e * d2)}


def implied_vol(price, S, K, T, r=0.0, q=0.0, kind="call"):
    """NaN when the price breaks no-arbitrage bounds (stale quote, wrong forward) or carries no
    time value to invert. Use bid and ask separately: for deep options the vol gap is huge."""
    e = 1 if kind == "call" else -1
    fwd, df = S * np.exp(-q * T), np.exp(-r * T)
    lo, hi = max(e * (fwd - K * df), 0.0), fwd if kind == "call" else K * df
    if T <= 0 or not lo + 1e-12 * S < price < hi:
        return np.nan
    f = lambda v: float(black_scholes(S, K, T, v, r, q, kind)["price"]) - price
    top = 1.0
    while f(top) < 0:
        top *= 2
        if top > 1e4:
            return np.nan
    return optimize.brentq(f, 1e-9, top, xtol=1e-12)


def implied_forward(strikes, calls, puts, T, r=None):
    """Forward (and discount factor) from put-call parity across strikes, by robust line fit. Do
    this first: a wrong forward shows up as a fake gap between call and put vols."""
    K, y = np.asarray(strikes, float), np.asarray(calls, float) - np.asarray(puts, float)
    if r is not None:
        F = np.median(y * np.exp(r * T) + K)
        return {"forward": float(F), "discount": float(np.exp(-r * T)), "worst_gap": float(np.abs(y - np.exp(-r * T) * (F - K)).max())}
    slope, icpt = stats.theilslopes(y, K)[:2]
    return {"forward": float(-icpt / slope), "discount": float(-slope), "worst_gap": float(np.abs(y - icpt - slope * K).max())}


def check_arbitrage(strikes, call_prices, discount=1.0, tol=1e-9):
    """Static arbitrage in one expiry: calls must fall with strike, by at most the discount factor
    per unit, and be convex. On mid prices small violations are noise; on executable bid/ask they
    are trades or, far more often, bad data."""
    o = np.argsort(strikes)
    K, C = np.asarray(strikes, float)[o], np.asarray(call_prices, float)[o]
    s = np.diff(C) / np.diff(K)
    bad = [("spread", K[i], K[i + 1]) for i in np.flatnonzero((s > tol) | (s < -discount - tol))]
    bad += [("butterfly", K[i], K[i + 2]) for i in np.flatnonzero(np.diff(s) < -tol)]
    return {"clean": not bad, "violations": bad}


def _svi(k, a, b, rho, m, s):
    return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + s * s))


def fit_smile(strikes, vols, F, T, weights=None):
    """Raw SVI (Gatheral) on total variance, with a density check. Returns vol(K) and arb_free:
    False means the fitted curve implies negative probabilities somewhere, so prob_above() and
    density() cannot be trusted there. Needs 5+ strikes, ideally both sides of the forward."""
    k, w = np.log(np.asarray(strikes, float) / F), np.asarray(vols, float) ** 2 * T
    if len(k) < 5:
        raise ValueError("SVI has 5 parameters: need 5+ strikes")
    ww = np.ones(len(k)) if weights is None else np.sqrt(np.asarray(weights, float))
    sc, span = w.mean(), max(np.ptp(k), 1e-3)
    best = None
    for rho in (-0.5, 0.0, 0.5):
        for m in (k.min() / 2, 0.0, k.max() / 2):
            f = optimize.least_squares(lambda p: ww * (_svi(k, p[0] * sc, p[1] * sc / span, p[2], p[3] * span, p[4] * span) - w) / sc,
                                       [0.5, 0.5, rho, m / span, 0.3], bounds=([-5, 0, -.999, -3, 1e-3], [5, 50, .999, 3, 10]))
            best = f if best is None or f.cost < best.cost else best
    p = best.x * [sc, sc / span, 1, span, span]
    vol = lambda K: np.sqrt(np.maximum(_svi(np.log(np.asarray(K, float) / F), *p), 1e-12) / T)
    out = {"params": dict(zip(("a", "b", "rho", "m", "sigma"), map(float, p))), "vol": vol, "F": F, "T": T,
           "rmse_vol": float(np.sqrt(np.mean((vol(strikes) - np.asarray(vols, float)) ** 2)))}
    g = np.linspace(k.min() - 0.5 * span, k.max() + 0.5 * span, 400)
    out["arb_free"] = bool((density(out, F * np.exp(g)) >= -1e-9).all())
    return out


def _smile_call(sm, K):
    return black_scholes(sm["F"], K, sm["T"], sm["vol"](K))["price"]          # undiscounted


def prob_above(sm, K):
    """Risk-neutral P(S_T > K) INCLUDING the smile slope: -dC/dK. N(d2) at the strike's vol misses
    the slope: nothing where the smile is flat, several points where it is steep. Compare with prediction-market prices, remembering it is
    a pricing probability (contains a risk premium) at the option's expiry time, not midnight."""
    K = np.asarray(K, float)
    h = K * 1e-4
    return (_smile_call(sm, K - h) - _smile_call(sm, K + h)) / (2 * h)


def density(sm, K):
    """Risk-neutral density of S_T: d2C/dK2 (Breeden-Litzenberger). Beyond the listed strikes it is
    the SVI formula talking, not the market."""
    K = np.asarray(K, float)
    h = K * 1e-3
    return (_smile_call(sm, K - h) - 2 * _smile_call(sm, K) + _smile_call(sm, K + h)) / h ** 2


def smile_delta(sm, K, kind="call", rule="sticky_moneyness"):
    """Forward delta allowing for the smile to move with the price. sticky_strike: each strike
    keeps its vol (plain delta). sticky_moneyness: the smile travels with the price, so with a
    falling skew the delta is larger. Which one holds is an empirical question for your market."""
    if rule not in ("sticky_strike", "sticky_moneyness"):
        raise ValueError("rule is 'sticky_strike' or 'sticky_moneyness'")
    g = black_scholes(sm["F"], K, sm["T"], sm["vol"](K), kind=kind)
    slope = (sm["vol"](K * 1.0001) - sm["vol"](K * 0.9999)) / (K * 2e-4)
    return g["delta"] - (g["vega"] * slope * K / sm["F"] if rule == "sticky_moneyness" else 0.0)


def calendar_check(smiles, width=1.0, points=41):
    """Do several fit_smile() results fit together? Total variance at the same moneyness must not
    fall with expiry. width: how far to look, in standard deviations of the FIRST expiry."""
    sm = sorted(smiles, key=lambda x: x["T"])
    bad = []
    for a, b in zip(sm, sm[1:]):
        k = np.linspace(-width, width, points) * float(a["vol"](a["F"])) * np.sqrt(sm[0]["T"])
        gap = b["vol"](b["F"] * np.exp(k)) ** 2 * b["T"] - a["vol"](a["F"] * np.exp(k)) ** 2 * a["T"]
        if gap.min() < -1e-10:
            bad.append({"T1": a["T"], "T2": b["T"], "worst_strike": float(b["F"] * np.exp(k[gap.argmin()])), "variance_gap": float(gap.min())})
    return {"clean": not bad, "violations": bad}


def smile_at(smiles, T):
    """Smile for an expiry BETWEEN listed ones: total variance interpolated at equal moneyness,
    forward log-linear. Works with prob_above() and density(). It spreads variance evenly over
    time: wrong when a scheduled event sits on one side of T."""
    sm = sorted(smiles, key=lambda x: x["T"])
    if not sm[0]["T"] <= T <= sm[-1]["T"]:
        raise ValueError("T is outside the listed expiries: that would be extrapolation")
    j = min(max(int(np.searchsorted([x["T"] for x in sm], T)), 1), len(sm) - 1)
    a, b = sm[j - 1], sm[j]
    u = (T - a["T"]) / (b["T"] - a["T"])
    F = float(np.exp((1 - u) * np.log(a["F"]) + u * np.log(b["F"])))

    def vol(K):
        m = np.asarray(K, float) / F
        return np.sqrt(((1 - u) * a["vol"](a["F"] * m) ** 2 * a["T"] + u * b["vol"](b["F"] * m) ** 2 * b["T"]) / T)
    return {"F": F, "T": T, "vol": vol}


def forward_vol(T1, vol1, T2, vol2):
    """Volatility the market prices BETWEEN two expiries (same moneyness). NaN: the variance in
    between would be negative, so quotes are stale or not comparable."""
    v = (vol2 ** 2 * T2 - vol1 ** 2 * T1) / (T2 - T1)
    return float(np.sqrt(v)) if v >= 0 else np.nan


def event_move(T, vol, base_vol, event_days=1.0):
    """Move priced in for one scheduled event (earnings, data, an unlock) inside an expiry. vol:
    at-the-money implied of the expiry that contains it; base_vol: vol of an ordinary day, from
    expiries without the event. Very sensitive to base_vol: try two values."""
    v = vol ** 2 * T - base_vol ** 2 * (T - event_days / 365)
    sd = np.sqrt(v) if v >= 0 else np.nan
    return {"sd": float(sd), "expected_abs_move": float(sd * np.sqrt(2 / np.pi))}


def coin_settled(S, K, T, sigma, kind="call"):
    """Inverse options (premium and payoff in the coin, as on the large crypto venues). S is the
    FORWARD for that expiry. delta_usd: hedge if you count in dollars; delta_coin: hedge if you
    count in coins (delta minus the premium in coins). Mixing them up is the usual hedging error."""
    g = black_scholes(S, K, T, sigma, kind=kind)
    c = g["price"] / S
    return {"price_coin": c, "price_usd": g["price"], "delta_usd": g["delta"], "delta_coin": g["delta"] - c,
            "gamma": g["gamma"], "vega_usd": g["vega"], "theta_usd": g["theta"]}


def model_free_vol(strikes, otm_prices, F, T, discount=1.0):
    """VIX-style volatility from out-of-the-money prices (puts below F, calls above). Truncated
    strike range biases it DOWN; `tail_gap` shows how much price is left at the edges."""
    o = np.argsort(strikes)
    K, Q = np.asarray(strikes, float)[o], np.asarray(otm_prices, float)[o]
    dK = np.gradient(K)
    dK[0], dK[-1] = K[1] - K[0], K[-1] - K[-2]
    K0 = K[K <= F].max()
    v = 2 / T * (dK / K ** 2 * Q / discount).sum() - (F / K0 - 1) ** 2 / T
    return {"vol": float(np.sqrt(v)), "tail_gap": float(max(Q[0], Q[-1]) / Q.max())}


def delta_hedge(path, K, T, hedge_vol, price_received, r=0.0, kind="call", cost_bps=0.0, every=1):
    """P&L of SELLING one option at price_received and delta-hedging along `path` (T/(len-1)
    apart), closing at expiry. Averages about vega*(implied - realised), but path matters: the
    same realised vol hurts most when it happens near the strike late on."""
    s = np.asarray(path, float)
    m = len(s) - 1
    dt = T / m
    cash, pos, paid = price_received, 0.0, 0.0
    delta = black_scholes(s[:-1], K, T - np.arange(m) * dt, hedge_vol, r, 0.0, kind)["delta"]
    for i in range(m):
        if i % every == 0:
            d = float(delta[i])
            c = abs(d - pos) * s[i] * cost_bps / 1e4
            cash -= (d - pos) * s[i] + c
            paid += c
            pos = d
        cash *= np.exp(r * dt)
    c = abs(pos) * s[-1] * cost_bps / 1e4
    pay = max(s[-1] - K, 0) if kind == "call" else max(K - s[-1], 0)
    return {"pnl": cash + pos * s[-1] - c - pay, "hedge_cost": paid + c,
            "realised_vol": float(np.diff(np.log(s)).std() / np.sqrt(dt))}
