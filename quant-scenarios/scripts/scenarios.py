"""What if? Crashes on a book of positions, perps with leverage, and which input a result hangs on.

positions: Series asset -> dollars, negative for shorts. Moves are fractions: -0.3 is a 30% fall.
returns: DataFrame of simple returns, dates x assets. Losses are negative numbers."""
import numpy as np
import pandas as pd


def _book(positions, equity):
    p = pd.Series(positions, dtype=float).dropna()
    p = p[p != 0]
    if p.empty:
        raise ValueError("no positions")
    e = float(p.abs().sum() if equity is None else equity)
    if e <= 0:
        raise ValueError("equity must be positive")
    return p, e


def _market(returns, p, market):
    """Market series, and per position its beta and its volatility against the market."""
    R = returns.reindex(columns=p.index).astype(float)
    m = (returns.mean(axis=1) if market is None else pd.Series(market, dtype=float).reindex(R.index)).astype(float)
    beta, ratio, short = {}, {}, []
    for c in p.index:
        d = pd.concat([R[c], m], axis=1).dropna()
        if len(d) < 60 or d.iloc[:, 1].std() == 0:
            short.append(c)
            continue
        beta[c] = d.iloc[:, 0].cov(d.iloc[:, 1]) / d.iloc[:, 1].var()
        ratio[c] = d.iloc[:, 0].std() / d.iloc[:, 1].std()
    if short:
        raise ValueError(f"fewer than 60 returns for {short}: use the history of a similar asset, or give your own moves to stress()")
    return R, m, pd.Series(beta), pd.Series(ratio)


def stress(positions, moves, equity=None):
    """Your own scenarios. moves: {name: one move for all, or {asset: move}}; an asset left out of a
    scenario is an error, not a zero. No position can lose more than a fall of 100%."""
    p, e = _book(positions, equity)
    rows = {}
    for name, mv in moves.items():
        if np.isscalar(mv):
            m = pd.Series(float(mv), p.index)
        else:
            m = pd.Series(mv, dtype=float).reindex(p.index)
            if m.isna().any():
                raise ValueError(f"scenario '{name}' says nothing about {list(m.index[m.isna()])}")
        x = p * m.clip(lower=-1)
        rows[name] = (x.sum(), x.sum() / e, x.idxmin(), x.min())
    return pd.DataFrame.from_dict(rows, orient="index", columns=["pnl", "of_equity", "worst_position", "its_pnl"])


def crash_cases(positions, returns, move=-0.3, market=None, equity=None):
    """The market moves by `move`; what does the book do under four assumptions about the links?
    as usual: each asset by its beta. all together: correlation 1, each asset by its volatility; a hedge
    looks perfect here. hedge fails: longs fall, shorts stay put. squeeze: shorts jump up by the same
    size, longs stay put. market: Series of index returns; default the equal-weight mean of `returns`."""
    p, e = _book(positions, equity)
    _, _, beta, ratio = _market(returns, p, market)
    long, down = p > 0, -abs(move)
    return stress(p, {"as usual": beta * move, "all together": ratio * move, "hedge fails": (ratio * down).where(long, 0.0),
                      "squeeze": (ratio * -down).where(~long, 0.0)}, e)


def replay(positions, returns, days=(1, 5, 20), top=3, market=None, equity=None):
    """Today's positions, held unchanged through the worst stretches in the data (not overlapping).
    Where an asset did not exist yet its beta times the market is used; estimated: share of the book
    filled in that way. Stretches are counted in rows of `returns`."""
    p, e = _book(positions, equity)
    R, m, beta, _ = _market(returns, p, market)
    miss = R.isna()
    full = R.where(~miss, np.outer(m, beta.reindex(p.index)))
    full, miss = full[m.notna()], miss[m.notna()]
    grow, rows = np.log1p(full.clip(lower=-.999999)).cumsum(), []
    for h in days:
        if h >= len(grow):
            continue
        g = grow.to_numpy()
        x = np.expm1(g[h:] - g[:-h]) if h < len(g) else None
        first = np.expm1(g[h - 1:h])                                  # the stretch that starts in the first row
        x = np.vstack([first, x])
        pnl = x @ p.to_numpy()
        used = np.zeros(len(pnl), bool)
        for i in np.argsort(pnl):
            if used[i]:
                continue
            used[max(0, i - h + 1):i + h] = True
            est = float((miss.iloc[i:i + h].mean() * p.abs()).sum() / p.abs().sum())
            rows.append((h, full.index[i], full.index[i + h - 1], pnl[i], pnl[i] / e, p.index[int(np.argmin(x[i] * p.to_numpy()))], est))
            if sum(r[0] == h for r in rows) == top:
                break
    return pd.DataFrame(rows, columns=["length", "start", "end", "pnl", "of_equity", "worst_position", "estimated"])


def reverse_stress(positions, loss, returns, days=1):
    """What would it take to lose `loss` dollars? moves: the most plausible joint move over `days` rows,
    given how the assets move together. sigmas: how far out that is; do not turn it into a probability,
    real tails are fatter. seen: share of past stretches that lost as much; worst_seen: the worst of
    them. same_move: the equal move of every asset that does it, nan for a nearly neutral book."""
    p, _ = _book(positions, None)
    loss = abs(float(loss))
    R = returns.reindex(columns=p.index).dropna().astype(float)
    if len(R) < max(60, 5 * len(p)):
        raise ValueError(f"only {len(R)} complete rows for {len(p)} assets: too few to say how they move together")
    C = R.cov().to_numpy() * days
    sd = float(np.sqrt(p @ C @ p))
    x = pd.Series(-loss * (C @ p.to_numpy()) / sd ** 2, p.index)
    g = np.vstack([np.zeros(len(p)), np.log1p(R.clip(lower=-.999999)).cumsum().to_numpy()])
    past = np.expm1(g[days:] - g[:-days]) @ p.to_numpy()
    net, gross = p.sum(), p.abs().sum()
    return {"moves": x, "sigmas": loss / sd, "seen": float((past <= -loss).mean()), "worst_seen": float(past.min()),
            "same_move": float(-loss / net) if abs(net) > .05 * gross else np.nan, "possible": bool((x >= -1).all())}


# ---------- perps and leverage

def liquidation_price(entry, side, leverage=None, margin_per_unit=None, maintenance=0.005):
    """Price at which one position is closed by force. side +1 long, -1 short. Isolated margin: give
    leverage. Otherwise margin_per_unit: money behind each unit, after losses and funding paid.
    maintenance: rate for THIS size from the exchange's table; it rises with size."""
    if (leverage is None) == (margin_per_unit is None):
        raise ValueError("give leverage or margin_per_unit")
    m = entry / leverage if margin_per_unit is None else margin_per_unit
    return max(float((entry - side * m) / (1 - side * maintenance)), 0.0)


def margin_stress(positions, equity, moves, maintenance=0.005, funding=0.0):
    """A perp account with one shared margin (cross). moves as in stress(). funding: rate paid by longs
    to shorts over the scenario in total, one number or per asset (0.003 = 0.3%); negative: shorts pay.
    cushion: equity left above the maintenance margin; below 0 the account is liquidated."""
    p, e = _book(positions, equity)
    mm = pd.Series(maintenance, p.index, dtype=float) if np.isscalar(maintenance) else pd.Series(maintenance, dtype=float).reindex(p.index)
    f = pd.Series(funding, p.index, dtype=float) if np.isscalar(funding) else pd.Series(funding, dtype=float).reindex(p.index)
    if mm.isna().any() or f.isna().any():
        raise ValueError("maintenance and funding need a value for every position")
    s, rows = stress(p, moves, e), {}
    for name, mv in moves.items():
        m = (pd.Series(float(mv), p.index) if np.isscalar(mv) else pd.Series(mv, dtype=float).reindex(p.index)).clip(lower=-1)
        pay = float((p * f).sum())
        left, need = e + s.loc[name, "pnl"] - pay, float((p.abs() * (1 + m) * mm).sum())
        rows[name] = (s.loc[name, "pnl"], pay, left, need, left - need, bool(left <= need))
    return pd.DataFrame.from_dict(rows, orient="index", columns=["pnl", "funding_paid", "equity_left", "maintenance", "cushion", "liquidated"])


def liquidation_move(positions, equity, maintenance=0.005, betas=None):
    """The market move that liquidates a cross account: nan when no fall under 100% (or no rise at all)
    does it. A hedged book often gives nan and is still not safe: test the hedge failing in
    margin_stress(). betas: move of each asset per unit of market move, default 1."""
    p, e = _book(positions, equity)
    b = pd.Series(1.0, p.index) if betas is None else pd.Series(betas, dtype=float).reindex(p.index)
    if b.isna().any():
        raise ValueError(f"no beta for {list(b.index[b.isna()])}")
    if e <= maintenance * p.abs().sum():
        return 0.0
    slope = float((p * b).sum() - maintenance * (p.abs() * b).sum())
    if slope == 0:
        return np.nan
    m = (maintenance * p.abs().sum() - e) / slope
    return float(m) if m * b.max() > -1 else np.nan


def liquidation_chance(returns, side, leverages, periods, maintenance=0.005, funding=0.0, worst=None, jumps=None,
                       block=None, reps=4000, seed=0):
    """Chance that an isolated position is closed by force within `periods` bars, from the asset's own
    history shuffled in blocks, with its trend removed. block: bars kept in one piece; default the whole
    holding period (at most 1/20 of the history), because short blocks cut wild spells apart and made low
    leverage look 2-3 times too safe on Bitcoin. funding: rate per bar
    paid by longs. worst: lowest (long) or highest (short) price inside each bar against the previous
    close, as a move; without it dips inside a bar are missed and the chance is too low. jumps: (how many
    per 1000 bars, move) for shocks the history does not contain, e.g. (0.1, -0.4)."""
    r = pd.Series(returns, dtype=float)
    w = r if worst is None else pd.Series(worst, dtype=float).reindex(r.index)
    ok = r.notna() & w.notna()
    r, w = r[ok].to_numpy(), w[ok].to_numpy()
    if len(r) < 200:
        raise ValueError(f"{len(r)} bars are too few")
    block = max(min(periods, len(r) // 20), 1) if block is None else int(block)
    lr, lw = np.log1p(r), np.log1p(np.maximum(w, -.999999))
    drift = lr.mean()
    rng = np.random.default_rng(seed)
    start = rng.integers(0, len(r), (reps, int(np.ceil(periods / block))))
    i = ((start[:, :, None] + np.arange(block)) % len(r)).reshape(reps, -1)[:, :periods]
    step, low = lr[i] - drift, lw[i] - drift
    if jumps is not None:
        j = np.log1p(jumps[1]) * rng.poisson(jumps[0] / 1000, i.shape)
        step = step + j
        low = low + j
    price = np.exp(np.cumsum(step, axis=1))
    before = np.hstack([np.ones((reps, 1)), price[:, :-1]])
    extreme = before * np.exp(low)
    paid = np.cumsum(funding * side * before, axis=1)
    rows = []
    for lev in np.atleast_1d(leverages):
        dead = np.zeros((reps, periods), bool)
        for q in (extreme, price):
            dead |= 1 / lev + side * (q - 1) - paid <= maintenance * q
        hit = dead.any(axis=1)
        c = hit.mean()
        rows.append((lev, liquidation_price(1.0, side, leverage=lev, maintenance=maintenance) - 1, c, np.sqrt(c * (1 - c) / reps), np.median(dead.argmax(axis=1)[hit] + 1) if hit.any() else np.nan))
    return pd.DataFrame(rows, columns=["leverage", "distance", "chance", "sim_error", "median_bars"]).set_index("leverage")


# ---------- which input does the result hang on?

def tornado(run_fn, base, ranges):
    """Every input to its low and high end, one at a time, biggest swing first. run_fn(dict of inputs)
    -> one number, higher is better. ranges: {input: (low, high)}, ends you find REALISTIC, not +-10% for
    all: the ranking depends on them. flips: the sign of the result changes. all_bad: every input at its
    worse end at once, usually worse than the separate drops added up suggest."""
    b, rows = float(run_fn(dict(base))), []
    for k, (lo, hi) in ranges.items():
        if k not in base:
            raise ValueError(f"'{k}' is not an input of base")
        x, y = float(run_fn({**base, k: lo})), float(run_fn({**base, k: hi}))
        rows.append((k, base[k], lo, hi, x, y, max(x, y, b) - min(x, y, b), min(x, y) - b, bool(min(x, y, b) < 0 < max(x, y, b))))
    t = pd.DataFrame(rows, columns=["input", "base", "low", "high", "at_low", "at_high", "swing", "worst_change", "flips"]).set_index("input")
    bad = {k: (r.low if r.at_low <= r.at_high else r.high) for k, r in t.iterrows()}
    return {"base": b, "table": t.sort_values("swing", ascending=False), "all_bad": float(run_fn({**base, **bad})), "bad_inputs": bad}


def two_way(run_fn, base, **values):
    """Table of results for two inputs together, e.g. two_way(f, base, cost_bps=[2, 5, 10], delay=[1, 2]):
    first input in rows, second in columns."""
    if len(values) != 2 or set(values) - set(base):
        raise ValueError("give exactly two inputs that are in base")
    (a, x), (b, y) = values.items()
    return pd.DataFrame([[float(run_fn({**base, a: i, b: j})) for j in y] for i in x], index=pd.Index(x, name=a), columns=pd.Index(y, name=b))


def break_even(run_fn, base, name, low, high, steps=20):
    """Value of one input at which the result reaches zero, the one nearest to the base value; nan if
    it keeps its sign from low to high."""
    if name not in base:
        raise ValueError(f"'{name}' is not an input of base")
    x = np.linspace(low, high, steps + 1)
    f = lambda v: float(run_fn({**base, name: v}))
    y = np.array([f(v) for v in x])
    out = [float(x[i]) for i in np.flatnonzero(y == 0)]
    for i in np.flatnonzero(y[:-1] * y[1:] < 0):
        a, b, ya = x[i], x[i + 1], y[i]
        for _ in range(40):
            c = (a + b) / 2
            yc = f(c)
            a, b, ya = (c, b, yc) if ya * yc > 0 else (a, c, ya)
        out.append((a + b) / 2)
    return min(out, key=lambda v: abs(v - base[name])) if out else np.nan


def cases(run_fn, base, changes, chances=None):
    """Best, normal, worst: several inputs changed together. changes: {"worst": {input: value, ...}, ...};
    "normal" is the base. chances: {case: probability}, adding up to 1 with normal as the rest; they are
    OPINIONS, so the expected value is one too."""
    for n, c in changes.items():
        if set(c) - set(base):
            raise ValueError(f"case '{n}' changes unknown inputs {sorted(set(c) - set(base))}")
    r = {"normal": float(run_fn(dict(base))), **{n: float(run_fn({**base, **c})) for n, c in changes.items()}}
    out = {"results": pd.Series(r).sort_values()}
    if chances is not None:
        q = {"normal": 1 - sum(v for k, v in chances.items() if k != "normal"), **{k: v for k, v in chances.items() if k != "normal"}}
        if set(q) != set(r) or min(q.values()) < -1e-9 or abs(sum(q.values()) - 1) > 1e-9 or abs(chances.get("normal", q["normal"]) - q["normal"]) > 1e-9:
            raise ValueError("chances need one number per case, adding up to 1")
        out["expected"] = float(sum(q[k] * r[k] for k in r))
    return out
