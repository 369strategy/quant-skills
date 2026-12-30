"""full_review: planted flaws must be named, noise must not pass, skipped checks must show"""
import numpy as np, pandas as pd, pytest
import review as V
N, IX = 12, pd.bdate_range("2021", periods=1001)
def book(s, q=4): return (s.rank(axis=1) > N - q).astype(float) / q
def case(seed, edge=0., drift=.0004, cost=2):
    g = np.random.default_rng(seed); s = pd.DataFrame(g.normal(size=(1001, N)), IX, range(N)).ewm(span=10).mean() * 3
    r = g.normal(drift, .01, (1001, 1)) + g.standard_t(4, (1001, N)) * .014 + edge * s.shift(1).fillna(0).to_numpy()
    P = 100 * (1 + pd.DataFrame(r, IX, range(N)).clip(lower=-.5)).cumprod()
    return P, s, dict(prices=P, weights=book(s), cost_bps=cost, signal_fn=lambda d: book(s.loc[d.index]), n_trials=1, stated={"survivorship": "simulated"})
def status(r): return dict(zip(r["table"].check, r["table"].status))
def go(kw): r = V.full_review(252, **kw); assert "ERROR" not in set(r["table"].status), r["table"]; return r, status(r)

def test_noise_rarely_holds_and_edge_does():
    noise = [go(case(i, drift=.001)[2])[0]["verdict"] for i in range(120)]; edge = [go(case(i, .0025)[2])[0]["verdict"] for i in range(25)]
    a, b = np.mean([v.startswith("HOLDS") for v in noise]), np.mean([v.startswith("HOLDS") for v in edge]); print("@ full review: noise / real edge that HOLDS", a, b); assert a <= .05 and b > .8

def test_planted_flaws():
    P, s, k = case(1, .0035); R = P.pct_change(fill_method=None); good, st0 = go(k); assert good["verdict"].startswith("HOLDS")
    peek = lambda d: book(d.pct_change().shift(-1).fillna(0)); assert go({**k, "weights": peek(P), "signal_fn": peek})[1]["look-ahead"] == "FAIL"
    now = book(R.fillna(0)); x = go({**k, "weights": now, "net": (now * R).sum(axis=1).iloc[1:], "signal_fn": lambda d: book(d.pct_change().fillna(0))}); assert x[1]["same-bar trading"] == "FAIL" and "bar that gave the signal" in x[0]["table"].set_index("check").finding["same-bar trading"]
    honest = (k["weights"].shift(1) * R).sum(axis=1).iloc[1:]; assert go({**k, "cost_bps": 0, "net": honest})[1]["same-bar trading"] == "OK" and go({**k, "cost_bps": 0, "net": honest + .002})[1]["same-bar trading"] == "FAIL"
    assert go({**k, "cost_bps": 100})[1]["costs"] == "FAIL"
    m = pd.DataFrame({"asset": range(N), "start": IX[0], "end": pd.NaT}); assert go({**k, "membership": m})[1]["survivorship"] == "FAIL"
    m2 = pd.concat([m, pd.DataFrame({"asset": ["dead"] * 5, "start": IX[0], "end": IX[500]})]); assert go({**k, "membership": m2})[1]["survivorship"] == "FAIL"
    B = P.copy(); B.iloc[500, 3] *= 200; r = V.full_review(252, **{**k, "prices": B}); assert status(r)["bad prices"] == "FAIL" and status(r)["against holding"] == "ERROR" and r["verdict"].startswith("DOES NOT HOLD")
    q = (honest - honest.mean()) * 1.0; q.loc[:"2022-12-31"] += .003; q.loc["2023-01-01":] -= .001; r = V.full_review(252, net=q, tuned_until="2022-12-31"); assert status(r)["after tuning"] == "NOT PROVEN"

def test_market_exposure_is_not_skill():
    g = np.random.default_rng(3); P = 100 * np.exp(pd.DataFrame(g.normal(.0012, .01, (1001, 1)) + g.normal(0, .003, (1001, N)), IX, range(N)).cumsum()); w = pd.DataFrame(1 / N, IX, range(N)); w[0] += .01
    r, t = go(dict(prices=P, weights=w, cost_bps=0, n_trials=1)); assert t["luck"] == "OK" and t["against holding"] == "NOT PROVEN" and "against holding" in r["verdict"]

def test_best_of_many():
    P, _, k = case(5); R = P.pct_change(fill_method=None); g = np.random.default_rng(5); W = [book(pd.DataFrame(g.normal(size=P.shape), IX, range(N)).ewm(span=10).mean()) for _ in range(40)]
    X = pd.DataFrame({i: (w.shift(1) * R).sum(axis=1).iloc[1:] for i, w in enumerate(W)}); b = (X.mean() / X.std()).idxmax()
    t = go({**{a: v for a, v in k.items() if a != "n_trials"}, "weights": W[b], "signal_fn": lambda d: W[b].loc[d.index], "trial_returns": X})[1]; assert t["number of tries"] == "NOT PROVEN"

def test_missing_inputs_are_shown():
    r = V.full_review(252, net=pd.Series(np.random.default_rng(0).normal(.002, .01, 800), IX[:800])); t = status(r)
    assert r["verdict"].startswith("NOT CLEARED") and all(c in r["verdict"] for c in ("survivorship", "look-ahead", "number of tries", "costs")) and t["survivorship"] == "NOT RUN" and set(r["not_checked"].check) >= {"survivorship", "costs"}
    r = V.full_review(252, prices=case(1)[0], weights=case(1)[2]["weights"], signal_fn=lambda d: 1 / 0); assert status(r)["look-ahead"] == "ERROR" and "HOLDS" not in r["verdict"]
    with pytest.raises(ValueError, match="unknown check"): V.full_review(252, net=pd.Series([0.] * 40), stated={"surivorship": "x"})
    with pytest.raises(ValueError, match="give net"): V.full_review(252)

def test_trades(capsys):
    def one(i, mu=0., dense=False):
        g = np.random.default_rng(i); p = np.cumsum(g.normal(0, 1, (6000, 1)) + g.normal(0, 1, (6000, 6)), 0); n = 3000 if dense else 480
        a = g.integers(0, 5900, n) if dense else np.concatenate([t + g.integers(0, 5, 8) for t in g.choice(5900, 60, replace=False)]); h = g.integers(20, 50, n); c = g.integers(0, 6, n)
        return pd.DataFrame({"pnl": p[a + h, c] - p[a, c] + mu, "entry": a, "exit": a + h, "coin": c})
    for dense in (False, True):
        fp = np.mean([status(V.full_review(8760, trades=one(i, 0, dense)))["luck"] == "OK" for i in range(200)]); print("@ full review, trades with no edge judged real (want under .025), dense", dense, fp); assert fp <= .05
    r = V.full_review(8760, trades=one(1, 6), by="coin", n_trials=5); t = status(r); assert t["luck"] == "OK" and t["groups"] == "OK" and t["number of tries"] == "OK"; V.show(r); x = capsys.readouterr().out; assert "VERDICT" in x and "LIMITS" in x and any("overlap" in l for l in r["limits"])
    i, how = V.trade_events([0, 2, 10, 11], [5, 3, 12, 20]); assert i.tolist() == [1, 1, 2, 2]
    i, _ = V.trade_events(pd.to_datetime(["2024-01-05", "2024-01-01"]), pd.to_datetime(["2024-01-06", "2024-01-02"])); assert i.tolist() == [2, 1]
    with pytest.raises(ValueError, match="exit"): V.trade_events([5], [4])

def test_costs_of_a_trade_list():
    g = np.random.default_rng(0); t = pd.DataFrame({"pnl": g.normal(.3, 1, 200), "entry": IX[:200], "exit": IX[:200]}); f = lambda r: r["table"].set_index("check").loc["costs"]
    a = V.full_review(252, trades=t, n_trials=1); assert f(a).status == "NOT RUN" and "ASK" in f(a).finding and f"{t.pnl.mean():.4g}" in f(a).finding and "costs" in a["verdict"] + str(set(a["not_checked"].check))
    assert "NOT used" in f(V.full_review(252, trades=t, n_trials=1, cost_bps=5)).finding and f(V.full_review(252, trades=t.assign(pnl=t.pnl - 1), n_trials=1)).status == "FAIL"
