"""One call that runs every bias check and statistical test the inputs allow, and says what it
could not check. A skipped check is shown, never silently passed."""
import pathlib
import sys
import numpy as np
import pandas as pd

for _s in ("quant-backtest-validation", "quant-stat-tests", "quant-scenarios"):
    _p = str(pathlib.Path(__file__).resolve().parents[2] / _s / "scripts")
    if _p not in sys.path:
        sys.path.append(_p)
import backtest_checks as bt
import scenarios as sc
import stat_tests as st

ESSENTIAL = ("bad prices", "survivorship", "look-ahead", "costs", "against holding", "luck", "number of tries")
NEEDS = {"bad prices": "prices", "survivorship": "membership (asset, start, end as it was at the time)", "look-ahead": "signal_fn and its data",
         "same-bar trading": "net, weights and returns", "late execution": "weights and returns", "costs": "weights, returns and cost_bps: ASK for fees, median and average spread, or measure them (costs-first.md in quant-microstructure)",
         "against holding": "returns of the assets traded", "luck": "net or trades", "number of tries": "trial_returns (every variant tried) or n_trials",
         "timing": "weights and returns", "stable over time": "two years of net", "few big winners": "trades, or 24 months of net",
         "parameters": "param_fn and params", "after tuning": "tuned_until", "groups": "trades and by",
         "stress test": "weights and returns: what does a crash do to the positions? (quant-scenarios)"}


def trade_events(entry, exit):
    """Independent-event ids for trades: overlapping trades share one. When they chain into fewer
    than 10 events, time blocks of 5 long holding periods instead. Returns ids, description."""
    a, b = pd.Series(np.asarray(entry)), pd.Series(np.asarray(exit))
    if not pd.api.types.is_numeric_dtype(a):
        a, b = (pd.to_datetime(v, utc=True).astype("datetime64[ns, UTC]").astype("int64") / 1e9 for v in (a, b))
    a, b = a.to_numpy(float), b.to_numpy(float)
    if not (np.isfinite(a).all() and np.isfinite(b).all()) or (b < a).any():
        raise ValueError("every trade needs an entry and an exit, exit not before entry")
    o = np.argsort(a, kind="stable")
    new = np.r_[True, a[o][1:] > np.maximum.accumulate(b[o])[:-1]]
    ids = np.empty(len(a), int)
    ids[o] = new.cumsum()
    if new.sum() >= 10 or new.sum() == len(a):
        return ids, "overlapping trades merged"
    width = 5 * np.quantile(b - a, .95)
    blocks = ((a - a.min()) // width).astype(int) if width > 0 else ids
    if len(np.unique(blocks)) <= new.sum():          # a short list: blocks would only lump real events together
        return ids, "overlapping trades merged"
    return blocks, "blocks of 5 holding periods, because the trades overlap in a chain"


def full_review(periods_per_year, net=None, weights=None, returns=None, prices=None, cost_bps=None, funding=None, delay=1,
                trades=None, by=(), membership=None, signal_fn=None, data=None, run_fn=None, n_listed=None,
                trial_returns=None, n_trials=None, param_fn=None, params=None, tuned_until=None, stated=None, conf=None):
    """Pass everything you have; each input unlocks checks.

    net: strategy return per period after costs. weights, returns: dates x assets; weights.loc[t] is
    decided at the end of t and held from t+delay. prices: dates x assets. cost_bps: one way, all in.
    trades: DataFrame with pnl, entry, exit (pnl as a return on equal stakes, not dollars of growing size);
    by: its columns to compare, such as "coin" or "weekday". signal_fn(data) -> signal; data defaults to
    prices. run_fn(prices) -> net, a Series dated by period end; n_listed: see survivor_placebo.
    trial_returns: a column per variant tried, winner included. param_fn(params) -> one number.
    tuned_until: last date used to choose rules. stated: {"check name": "reason"} for a check that does
    not apply, e.g. {"survivorship": "BTC and ETH only, fixed before the test"}; shown as STATED.

    conf: how certain the user wants to be, one level or several: .95 or [.90, .95, .99]. ASK; without it .95 is
    used and the result says so. Several levels give one verdict each; report all of them, chosen before looking.
    It moves "against holding", "luck", "number of tries" and "groups"; warnings about weaknesses keep a fixed 5%.

    Returns verdict, table (check, status, finding), not_checked and limits (pass these on), verdicts and statuses (one per level). FAIL = a flaw that breaks the
    result. NOT PROVEN = could be luck, market exposure or selection. WARN = look at it."""
    if net is None and trades is None and (weights is None or (returns is None and prices is None)):
        raise ValueError("give net, trades, or weights with returns or prices")
    levels = sorted({float(c) / 100 if c > 1 else float(c) for c in np.atleast_1d(.95 if conf is None else conf)})
    if not levels or levels[0] < .5 or levels[-1] >= 1:
        raise ValueError("conf: levels between .5 and 1, such as .95 or [.9, .99]")
    top, pct = levels[-1], lambda c: f"{c * 100:g}%"
    rows, stated, k = {}, dict(stated or {}), np.sqrt(periods_per_year)
    unknown = set(stated) - set(NEEDS)
    if unknown:
        raise ValueError(f"stated: unknown check {sorted(unknown)}; names are {list(NEEDS)}")

    def put(name, status, finding):                   # status: a word, or a function of the certainty
        rows[name] = (status if callable(status) else lambda c, s=status: s, finding)

    def attempt(name, fn):
        try:
            fn()
        except Exception as e:                       # one broken check must not hide the others, nor count as passed
            put(name, "ERROR", f"{type(e).__name__}: {e}"[:300])

    if returns is None and prices is not None:
        returns = prices.pct_change(fill_method=None)
    if isinstance(weights, pd.Series):
        weights = weights.to_frame(returns.columns[0] if returns is not None and returns.shape[1] == 1 else weights.name)

    # ---------- data
    def bad_prices():
        try:
            bt._no_bad_jumps(returns if prices is None else prices.pct_change(fill_method=None), False)
        except ValueError as e:
            return put("bad prices", "FAIL", str(e).split(". Look")[0])
        if prices is None:
            return put("bad prices", "WARN", "no impossible jumps in returns; frozen prices and holes need the prices themselves")
        a = bt.audit_prices(prices)
        c = a["issue"].value_counts()
        hard = [i for i in c.index if i in ("index duplicated or unsorted", "non-positive price")]
        put("bad prices", "FAIL" if hard else "WARN" if len(c) else "OK",
            "; ".join(f"{i}: {n} ({', '.join(map(str, a.loc[a.issue == i, 'asset'].unique()[:4]))})" for i, n in c.items()) or "nothing suspicious")
    if prices is not None or returns is not None:
        attempt("bad prices", bad_prices)

    pnl = None
    if weights is not None and returns is not None:
        try:
            pnl = bt.pnl_from_weights(weights, returns, cost_bps=cost_bps or 0.0, funding=funding, delay=delay, allow_jumps=True)
        except Exception as e:
            put("same-bar trading", "ERROR", f"cannot rebuild the P&L: {e}"[:300])
    rebuilt = net is None and pnl is not None
    if rebuilt:
        net = pnl["net"]
    if net is not None:
        net = pd.Series(net).astype(float).dropna()
        on = np.flatnonzero(net.to_numpy() != 0)
        net = net.iloc[on[0]:] if len(on) else net   # warm-up is not evidence

    # ---------- timing of information
    if signal_fn is not None and (data is not None or prices is not None):
        def look():
            r = bt.lookahead_test(signal_fn, prices if data is None else data)
            v = r["violations"]
            put("look-ahead", "OK" if r["clean"] else "FAIL", f"signal unchanged at {r['checked']} dates with the future deleted" if r["clean"] else
                f"signal changes at {len(v)} of {r['checked']} dates when the future is deleted, e.g. {v[0]['column']} at {v[0]['time']}")
        attempt("look-ahead", look)
    if pnl is not None and not rebuilt:
        def same_bar():
            W, R = weights.reindex(returns.index).fillna(0.0), returns.reindex(columns=weights.columns).fillna(0.0)
            d = pd.concat([net.rename("net"), pnl["net"].rename("ok"), (W * R).sum(axis=1).rename("same")], axis=1).dropna()
            c0, c1 = d["net"].corr(d["same"]), d["net"].corr(d["ok"])
            gap = abs(d["net"].mean() - d["ok"].mean())
            if c0 > .95 and c0 > c1 + .02:
                put("same-bar trading", "FAIL", f"reported returns match trading on the bar that gave the signal (correlation {c0:.2f}, against {c1:.2f} one bar later)")
            elif c1 < .98 or gap > max(.1 * abs(d["ok"].mean()), 2e-6):
                put("same-bar trading", "FAIL", f"reported returns are not what the weights earn: correlation {c1:.2f}, {d['net'].mean() * periods_per_year:+.1%} a year reported, {d['ok'].mean() * periods_per_year:+.1%} rebuilt")
            else:
                put("same-bar trading", "OK", "reported returns rebuilt from weights with the stated delay")
        attempt("same-bar trading", same_bar)
    elif rebuilt:
        put("same-bar trading", "OK", f"returns computed here with a delay of {delay}")
    if pnl is not None:
        def late():
            c = bt.delay_curve(weights, returns, periods_per_year, delays=(delay, delay + 1), cost_bps=cost_bps or 0.0, funding=funding, allow_jumps=True)
            a, b = c.iloc[0], c.iloc[1]
            put("late execution", "WARN" if a > 0 and b < .5 * a else "OK", f"Sharpe {a:.2f}, one bar later {b:.2f}")
        attempt("late execution", late)

    # ---------- market exposure, luck
    hold = beta = None
    if net is not None and returns is not None:
        def against():
            nonlocal hold, beta
            v = bt.versus_holding(net, returns, periods_per_year, allow_jumps=True)
            hold, beta = returns.mean(axis=1), v["beta"]
            put("against holding", lambda c: "OK" if v["alpha_ann"] > 0 and v["alpha_p"] < 1 - c else "NOT PROVEN", f"Sharpe {v['sharpe']:.2f}, just holding {v['sharpe_holding']:.2f}; extra return {v['alpha_ann']:+.1%} a year after market exposure, p = {v['alpha_p']:.3f}")
        if "bad prices" in rows and rows["bad prices"][0](top) == "FAIL":
            put("against holding", "ERROR", "not computed: the prices contain impossible jumps")
        else:
            attempt("against holding", against)
    own = net if hold is None else (net - beta * hold.reindex(net.index)).dropna()      # what is not market exposure

    tr = ids = None
    if trades is not None:
        def prepare():
            nonlocal tr, ids, how
            tr = trades.dropna(subset=["pnl"]).reset_index(drop=True)
            ids, how = trade_events(tr["entry"], tr["exit"])
        how = ""
        attempt("luck", prepare)

    def luck():
        if ids is not None:
            x = tr["pnl"].to_numpy(float)
            G, naive = len(np.unique(ids)), st.mean_test(x)["p"]
            if G < 6:
                return put("luck", "NOT PROVEN", f"{len(x)} trades are only {G} independent events: too few for any test")
            m = st.mean_test(x, clusters=ids)
            p = m["p_signflip"] if G < 30 else m["p"]
            what = f"{len(x)} trades = {G} independent events ({how}); mean {m['mean']:+.4g} per trade, p = {p:.3f} (plain t-test: {naive:.3f})"
            sd_eff = m["se"] * np.sqrt(G)
            more = f"; smallest mean this data could show: {st.min_detectable_mean(sd_eff, G, alpha=1 - top):.4g}"
        else:
            if len(net) < 30:
                return put("luck", "NOT PROVEN", f"{len(net)} periods: too few for any test")
            m = st.mean_test(net, serial=True)
            s = st.sharpe_test(net, periods_per_year)
            p, sr = m["p"], s["sharpe_ann"]
            ranges = ", ".join("{} range {:.2f} to {:.2f}".format(pct(c), *st.sharpe_test(net, periods_per_year, conf=c)["ci_ann"]) for c in levels)
            what = f"{s['years']:.1f} years, Sharpe {sr:.2f}, {ranges}, p = {p:.3f} (plain t-test: {st.mean_test(net)['p']:.3f})"
            more = f"; a true Sharpe of {sr:.2f} needs about {st.years_needed(sr, alpha=1 - top):.0f} years to show at {pct(top)}" if sr > .05 else ""
        put("luck", "FAIL" if m["mean"] <= 0 else (lambda c: "OK" if p < 1 - c else "NOT PROVEN"), ("loses money: " if m["mean"] <= 0 else "") + what + (more if m["mean"] > 0 and p >= 1 - top else ""))
    if "luck" not in rows and (net is not None or ids is not None):
        attempt("luck", luck)

    # ---------- selection
    def tries():
        if trial_returns is not None:
            X = pd.DataFrame(trial_returns).dropna()
            if X.shape[1] < 2:
                raise ValueError("trial_returns has one column; pass every variant tried")
            if hold is not None:
                h = hold.reindex(X.index)
                X = X.loc[h.notna()]
                h = h.loc[X.index]
                X = X - np.outer(h, [np.cov(X[c], h)[0, 1] / h.var() for c in X])
            rc = bt.reality_check(X, reps=1000)
            pb = bt.pbo(X, blocks=10)["pbo"] if len(X) >= 100 else np.nan
            return put("number of tries", lambda c: "NOT PROVEN" if rc["p"] > 1 - c or pb > .5 else "WARN" if pb > .2 else "OK",
                       f"best of {X.shape[1]} variants: p = {rc['p']:.3f} after allowing for all of them; chance the choice is overfitted {pb:.0%}")
        if n_trials == 1:
            return put("number of tries", "STATED", "one rule, tried once")
        d = bt.deflated_sharpe(own if ids is None else tr["pnl"].groupby(ids).sum(), n_trials=n_trials)
        put("number of tries", lambda c: "OK" if d["dsr"] > c else "NOT PROVEN", f"best of {n_trials} tries: luck alone gives Sharpe {d['luck_sharpe'] * k:.2f}, found {d['sharpe'] * k:.2f}; chance it is real {d['dsr']:.0%}" if ids is None else
            f"best of {n_trials} tries, by event: chance it is real {d['dsr']:.0%}")
    if (trial_returns is not None or n_trials) and (net is not None or ids is not None or trial_returns is not None):
        attempt("number of tries", tries)

    def survivors():
        if membership is not None:
            u = bt.audit_universe(membership, prices)
            return put("survivorship", "OK" if u["verdict"].startswith("leavers covered") else "FAIL", f"{u['verdict']}; {u['n_leavers']} leavers, {u['coverage_of_leavers']:.0%} of their data present, {u['coverage']:.0%} overall")
        w = bt.winners_removed(run_fn, prices)
        a = w.iloc[0]
        gone = [s for s in w.index[1:] if w.loc[s, "alpha"] <= 0 or w.loc[s, "alpha_p"] > .05]
        txt = f"no membership list. Extra return {a['alpha'] * periods_per_year:+.0%} a year (p = {a['alpha_p']:.2f}); without the top 5% risers {w.loc[.05, 'alpha'] * periods_per_year:+.0%} (p = {w.loc[.05, 'alpha_p']:.2f})"
        if n_listed:
            q = bt.survivor_placebo(run_fn, prices, n_listed, reps=60)
            txt += f"; made-up survivors reach this Sharpe with p = {q['p_selection_alone']:.2f}"
        put("survivorship", "NOT PROVEN", txt + ("; it hangs on the biggest risers" if gone and gone[0] <= .05 else "") + ". Only the list as it was at each date can clear this")
    if prices is not None and (membership is not None or run_fn is not None):
        attempt("survivorship", survivors)

    # ---------- costs
    if pnl is not None:
        def costs():
            be = bt.breakeven_cost_bps(pnl, None if hold is None else beta * hold)
            if not np.isfinite(be):
                return put("costs", "OK", "no turnover")
            if cost_bps is None:
                return put("costs", "NOT RUN", f"no costs given. Edge is gone at {be:.1f} bp one way: ASK for fees, median and average spread, or measure them (costs-first.md in quant-microstructure)")
            if cost_bps == 0 and be > 0:
                return put("costs", "NOT PROVEN", f"costs set to zero; edge is gone at {be:.1f} bp one way. Use the real fee plus slippage")
            put("costs", "FAIL" if be < cost_bps else "WARN" if be < 2 * cost_bps else "OK", f"edge is gone at {be:.1f} bp one way; assumed {cost_bps:g} bp; turnover {pnl['turnover'].mean() * periods_per_year:.0f}x a year")
        attempt("costs", costs)
    elif tr is not None:
        m = float(tr["pnl"].mean())
        put("costs", "FAIL" if m <= 0 else "NOT RUN", ("loses money before any further cost" if m <= 0 else f"the edge is gone when entry and exit together cost {m:.4g} per trade, in the unit of pnl") +
            ("; cost_bps was NOT used, because a trade list has no turnover: subtract costs from pnl first and say so in stated" if cost_bps is not None else "; ASK for fees, median and average spread, and whether pnl already contains them"))

    # ---------- robustness
    if pnl is not None and not returns.reindex(columns=weights.columns).isna().iloc[1:].to_numpy().any():
        def timing():
            p = bt.shift_placebo(weights, returns.fillna(0.0), delay=delay)["p"]
            put("timing", "OK" if p < .05 else "WARN", f"same book at random dates does as well with p = {p:.3f}" + ("" if p < .05 else ": the result is what was held, not when"))
        attempt("timing", timing)
    if net is not None and isinstance(net.index, pd.DatetimeIndex):
        yr = own.index.year.to_numpy()
        n = pd.Series(yr).value_counts()
        keep = np.isin(yr, n.index[n >= 30])
        if (n >= 30).sum() >= 2:
            def stable():
                x, y = own.to_numpy()[keep], yr[keep]
                p = st.group_test(x, y, serial=True)["p"]
                m = pd.Series(x).groupby(y).mean()
                put("stable over time", "WARN" if p < .05 or (m > 0).mean() < .5 else "OK", f"positive in {(m > 0).sum()} of {len(m)} years" + (" after market exposure" if hold is not None else "") + f"; years differ with p = {p:.2f}")
            attempt("stable over time", stable)
    if ids is not None or (net is not None and isinstance(net.index, pd.DatetimeIndex) and net.index.to_period("M").nunique() >= 24):
        def few():
            c = bt.concentration(tr["pnl"], events=ids) if ids is not None else bt.concentration(own, events=own.index.strftime("%Y-%m"))
            left = c.get("total_without_top3", np.nan)
            u = "events" if ids is not None else "months"
            put("few big winners", "WARN" if c["total"] > 0 and not left > 0 else "OK", f"total {c['total']:+.4g}; without the best 3 {u} {left:+.4g}")
        attempt("few big winners", few)
    if pnl is not None:
        def crash():
            W = weights.fillna(0.0)
            W = W[W.abs().sum(axis=1) > 0]
            if W.empty:
                return put("stress test", "OK", "no positions")
            now = W.iloc[-1]
            now = now[now != 0]
            c = sc.crash_cases(now, returns, move=-.3, equity=1.0)["of_equity"]
            h = sc.replay(now, returns, days=tuple(d for d in (1, 5, 20) if d < len(returns) // 3), top=1, equity=1.0).sort_values("pnl").iloc[0]
            curve = (1 + net.clip(lower=-.99)).cumprod()
            seen, worst = float((curve / curve.cummax().clip(lower=1) - 1).min()), min(c.min(), h.of_equity)
            put("stress test", "WARN" if worst < -.25 or worst < 2 * seen else "OK",
                f"last positions in a 30% market fall: {c['as usual']:+.0%} as usual, {c['hedge fails']:+.0%} if hedges fail, {c['squeeze']:+.0%} if shorts jump instead; worst {h.length} periods in the data: {h.of_equity:+.0%}. Deepest fall in the test: {seen:+.0%}")
        attempt("stress test", crash)
    if param_fn is not None and params:
        def par():
            s = bt.sensitivity(param_fn, params, joint=40)
            put("parameters", "WARN" if s["joint_median"] < .5 * s["base"] or s["base_percentile"] > 95 else "OK", f"result {s['base']:.3g}; with settings moved up to 20% the median is {s['joint_median']:.3g}, the worst 5% {s['joint_p5']:.3g}")
        attempt("parameters", par)
    if tuned_until is not None and net is not None:
        def after():
            a, b = own.loc[:tuned_until], own.loc[own.index > pd.Timestamp(tuned_until)] if isinstance(own.index, pd.DatetimeIndex) else own.loc[own.index > tuned_until]
            if len(b) < 30:
                return put("after tuning", "WARN", f"only {len(b)} periods after the rules were chosen")
            f = lambda v: v.mean() / v.std() * k
            put("after tuning", "NOT PROVEN" if b.mean() <= 0 else "WARN" if f(b) < .5 * f(a) else "OK", f"Sharpe {f(a):.2f} while tuning, {f(b):.2f} afterwards ({len(b)} periods, p = {st.mean_test(b, serial=True)['p']:.2f})")
        attempt("after tuning", after)
    if ids is not None and len(by):
        def groups():
            out, ps = [], []
            for c in ([by] if isinstance(by, str) else by):
                g = st.group_test(tr["pnl"], tr[c], clusters=ids)
                ps.append(g["p"])
                out.append(f"{c}: p = {g['p']:.3f}")
            put("groups", lambda c: "WARN" if min(ps) < 1 - c else "OK", "; ".join(out) + (". Do not keep only the best group: that is a new try" if min(ps) < 1 - levels[0] else ". No proven difference, so do not pick the best one"))
        attempt("groups", groups)

    for name, why in stated.items():
        if name not in rows:
            put(name, "STATED", why)
    for name, need in NEEDS.items():
        if name not in rows:
            extra = ""
            if name == "survivorship" and returns is not None and returns.shape[1] >= 10 and returns.iloc[-5:].notna().any().all():
                extra = f" (none of the {returns.shape[1]} assets ever stops trading, typical of today's list used backwards)"
            put(name, "NOT RUN", f"needs {need}{extra}")
    at = pd.DataFrame({pct(c): [rows[n][0](c) for n in NEEDS] for c in levels}, index=pd.Index(NEEDS, name="check"))
    differ = {n: "; ".join(f"{c}: {v}" for c, v in at.loc[n].items()) for n in NEEDS if at.loc[n].nunique() > 1}
    t = pd.DataFrame([(n, at.loc[n].iloc[-1], rows[n][1] + (f" [{differ[n]}]" if n in differ else "")) for n in NEEDS], columns=["check", "status", "finding"])

    def judge(col):
        of = lambda s: [n for n in NEEDS if col[n] == s]
        skipped = [c for c in ESSENTIAL if col[c] in ("NOT RUN", "ERROR")]
        if of("FAIL"):
            return "DOES NOT HOLD: " + ", ".join(of("FAIL"))
        if of("NOT PROVEN"):
            return "NOT PROVEN: " + ", ".join(of("NOT PROVEN"))
        if skipped:
            return "NOT CLEARED: no flaw found, but these were not checked: " + ", ".join(skipped)
        return "HOLDS on this data; fills, size and the future are still untested"
    verdicts = {c: judge(at[c]) for c in at}
    verdict = verdicts[pct(top)] if len(set(verdicts.values())) == 1 else " | ".join(f"at {c}: {v}" for c, v in verdicts.items())
    if net is not None and len(net) > 30 and net.std() > 0 and net.mean() / net.std() * k > 4:
        verdict += ". Sharpe above 4: look for the bug before believing it"
    limits = ["not tested here: real fills, order size and latency (ask, or measure: latency-first.md in quant-microstructure), liquidation and margin, other markets, other rebalance days"]
    if conf is None:
        limits.insert(0, "nobody chose the certainty: 95% was used. ASK the user which level or levels they want")
    yrs = len(net) / periods_per_year if net is not None else np.nan
    if yrs < 5:
        limits.append(f"{yrs:.1f} years of data: few kinds of market, so it may not hold in the others")
    if hold is not None:
        limits.append("extra return is measured against an equal-weight hold of the assets passed in; momentum, size or carry can still look like skill")
    if ids is not None:
        limits.append("trades that do not overlap in time count as independent, even if one market mood drove them all")
    if n_trials or trial_returns is not None:
        limits.append("the number of tries is taken on trust; forgotten variants make the result look better than it is")
    return {"verdict": verdict, "verdicts": verdicts, "statuses": at, "table": t, "limits": limits, "not_checked": t.loc[t.status.isin(["NOT RUN", "ERROR"]), ["check", "finding"]]}


def show(result):
    """Print the whole review, problems first. Returns nothing."""
    order = ["FAIL", "NOT PROVEN", "ERROR", "WARN", "NOT RUN", "STATED", "OK"]
    t = result["table"]
    t = t.iloc[np.argsort([order.index(s) for s in t.status], kind="stable")]
    print("CERTAINTY: " + ", ".join(result["verdicts"]), "VERDICT: " + result["verdict"], *(f"  {s:<10} {c:<18} {f}" for c, s, f in t.itertuples(index=False)),
          "LIMITS:", *(f"  - {x}" for x in result["limits"]), sep="\n")
