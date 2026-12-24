"""Optimal quotes and optimal execution. Pure formulas and simulators: nothing here talks to a venue.

Units must agree: prices and distances in price units, sigma in price units per sqrt(time unit),
fill intensity A per time unit, k per price unit, q in lots.
"""
import numpy as np
import pandas as pd


# ---------- quoting ----------
def fit_fill_intensity(distance, exposure, fills):
    """lambda(d) = A exp(-k d) by Poisson likelihood. One row per distance bucket: time (in your
    time unit) a quote rested at that distance from mid, and fills it got. dispersion >> 1:
    fills come in bursts and the errors are too small. Check `table`: real books often need a
    different curve at the touch (queue) than deeper."""
    import statsmodels.api as sm
    d, e, n = (np.asarray(v, float) for v in (distance, exposure, fills))
    f = sm.GLM(n, sm.add_constant(d), family=sm.families.Poisson(), offset=np.log(e)).fit()
    return {"A": np.exp(f.params[0]), "k": -f.params[1], "k_se": f.bse[1],
            "dispersion": f.pearson_chi2 / f.df_resid if f.df_resid else np.nan,
            "table": pd.DataFrame({"distance": d, "observed": n / e, "fitted": f.fittedvalues / e})}


def avellaneda_stoikov(mid, q, sigma, gamma, k, time_left):
    """Avellaneda-Stoikov (2008) approximate quotes, finite horizon. For 24/7 markets there is no
    terminal time: use glft_quotes. Ignores fees, tick size, queue, drift, adverse selection."""
    r = mid - q * gamma * sigma ** 2 * time_left
    half = gamma * sigma ** 2 * time_left / 2 + np.log(1 + gamma / k) / gamma
    return {"reservation": r, "bid": r - half, "ask": r + half, "spread": 2 * half}


def glft_quotes(mid, q, sigma, gamma, k, A, maker_fee=0.0, drift=0.0, adverse=0.0):
    """Gueant-Lehalle-Fernandez-Tapia (2013) steady-state quotes, for markets that never close.
    maker_fee (price units, negative = rebate) and `adverse` (expected move against you after a
    fill, from markouts) widen both sides; drift = short-term alpha in price units per time."""
    base = np.log(1 + gamma / k) / gamma + maker_fee + adverse
    c = np.sqrt(sigma ** 2 * gamma / (2 * k * A) * (1 + gamma / k) ** (1 + k / gamma))
    m = drift / (gamma * sigma ** 2) if drift else 0.0      # drift acts as a target inventory
    db = base + (2 * (q - m) + 1) / 2 * c
    da = base - (2 * (q - m) - 1) / 2 * c
    return {"bid": mid - db, "ask": mid + da, "skew_per_lot": c, "bid_distance": db, "ask_distance": da}


def simulate_quoting(quote_fn, mid0, sigma, A, k, T, dt, paths=1000, q_max=None, seed=0):
    """Test bench for a quoting rule in the model's OWN world (Brownian mid, fills independent of
    the next move). It flatters every rule, because nobody is informed. Use to compare rules and
    catch sign errors, never to forecast P&L.
    quote_fn(mid array, q array, time_left) -> (bid array, ask array)."""
    rng = np.random.default_rng(seed)
    s, q, cash = np.full(paths, float(mid0)), np.zeros(paths), np.zeros(paths)
    n, absq = int(round(T / dt)), 0.0
    for i in range(n):
        b, a = quote_fn(s, q, T - i * dt)
        hit = lambda d: rng.random(paths) < 1 - np.exp(-A * np.exp(-k * d) * dt)
        fb, fa = hit(s - b), hit(a - s)
        if q_max is not None:
            fb, fa = fb & (q < q_max), fa & (q > -q_max)
        cash += fa * a - fb * b
        q += fb.astype(float) - fa
        s = s + sigma * np.sqrt(dt) * rng.choice([-1.0, 1.0], paths)
        absq += np.abs(q).mean() / n
    pnl = cash + q * s
    return {"mean": pnl.mean(), "sd": pnl.std(), "final_q_sd": q.std(), "mean_abs_q": absq, "pnl": pnl}


def maker_edge_bp(half_spread_bp, maker_fee_bp, adverse_bp, funding_bp=0.0, hedge_cost_bp=0.0, share_hedged=0.0):
    """Expected net bp per filled dollar. adverse_bp comes from YOUR fills' markout, not from the
    market's average trade: queue position means you are filled more when you are wrong."""
    return half_spread_bp - maker_fee_bp - adverse_bp + funding_bp - hedge_cost_bp * share_hedged


# ---------- execution ----------
def almgren_chriss(X, T, N, sigma, eta, gamma=0.0, risk_aversion=1e-6, epsilon=0.0):
    """Optimal liquidation trading cost against risk (Almgren & Chriss 2000, linear impact).
    eta: temporary impact, price per (share/time); gamma: permanent, price per share; epsilon:
    fixed cost per share (half-spread + fee). risk_aversion 0 = equal slices (TWAP)."""
    tau = T / N
    et = eta - gamma * tau / 2
    if et <= 0:
        raise ValueError("eta must exceed gamma*tau/2: use larger slices or check the estimates")
    t = np.arange(N + 1) * tau
    k2 = risk_aversion * sigma ** 2 / et
    kappa = np.arccosh(k2 * tau ** 2 / 2 + 1) / tau
    kT = kappa * T
    if kT < 1e-6:
        x = X * (1 - t / T)
    else:                                               # sinh ratio without overflow
        x = X * np.exp(-kappa * t) * (1 - np.exp(-2 * kappa * (T - t))) / (1 - np.exp(-2 * kT))
    x[-1] = 0.0
    n = -np.diff(x)
    cost = gamma * X ** 2 / 2 + epsilon * abs(X) + et / tau * (n ** 2).sum()
    return {"holdings": x, "trades": n, "expected_cost": cost, "sd": sigma * np.sqrt(tau * (x[1:] ** 2).sum()),
            "kappa": kappa, "half_life": 1 / kappa if kappa else np.inf}


def obizhaeva_wang(X, T, resilience, N=None):
    """Optimal schedule when the book REFILLS at rate `resilience` after each trade (Obizhaeva &
    Wang 2013): a block now, a steady rate, a block at the end. With no N: the closed form. With
    N: exact weights for N equally spaced trades. Independent of book depth."""
    rt = resilience * T
    out = {"first_block": X / (rt + 2), "last_block": X / (rt + 2), "rate": resilience * X / (rt + 2)}
    if N:
        t = np.linspace(0, T, N)
        w = np.linalg.solve(np.exp(-resilience * np.abs(t[:, None] - t)), np.ones(N))
        out.update(times=t, trades=X * w / w.sum())
    return out


def transient_cost(trades, times, resilience, impact, permanent=0.0):
    """Impact cost of ANY schedule in the Obizhaeva-Wang book. impact: price move per unit that
    decays away; compare TWAP, your bot's schedule and the optimum on the same footing."""
    n, t = np.asarray(trades, float), np.asarray(times, float)
    G = np.exp(-resilience * np.abs(t[:, None] - t))
    return float(impact / 2 * n @ G @ n + permanent / 2 * n.sum() ** 2)


def sqrt_impact_bp(order_usd, daily_volume_usd, daily_vol, coef=1.0):
    """Square-root law: impact ~ coef * daily vol * sqrt(size/ADV), bp. coef about 0.5-1.5 in
    liquid markets; order-of-magnitude for sizing until you have own fills to fit."""
    return coef * daily_vol * np.sqrt(order_usd / daily_volume_usd) * 1e4


def implementation_shortfall(side, decision_mid, fills, qty_wanted, end_mid, fees=0.0):
    """Perold: cost against the mid when you DECIDED, unfilled quantity included. fills:
    [(price, qty)]. side +1 buy. Positive = cost. A maker strategy with great fill prices and a
    large missed part is often worse than crossing the spread."""
    f = np.asarray(fills, float).reshape(-1, 2)
    done = f[:, 1].sum()
    ex = side * ((f[:, 0] - decision_mid) * f[:, 1]).sum()
    miss = side * (end_mid - decision_mid) * (qty_wanted - done)
    n = decision_mid * qty_wanted / 1e4
    return {"execution_bp": ex / n, "missed_bp": miss / n, "fees_bp": fees / n, "total_bp": (ex + miss + fees) / n,
            "fill_rate": done / qty_wanted}
