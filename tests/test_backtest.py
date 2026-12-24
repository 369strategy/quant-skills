"""Known answers + simulations for backtest_checks.py"""
import numpy as np, pandas as pd, pytest
import backtest_checks as B
RNG = lambda s=0: np.random.default_rng(s)
def D(x):
    d = pd.DataFrame(x); d.index = pd.date_range("2020", periods=len(d)); return d

def test_deflated_sharpe_published():
    """Bailey & Lopez de Prado (2014) worked example: ann SR 2.5, 5y daily, N=100, V=1/2, skew -3, kurt 10"""
    a = B._dsr(2.5 / np.sqrt(250), 1250, -3, 10, 100, np.sqrt(.5 / 250))
    print(a); assert abs(a["luck_sharpe"] - .1132) < 5e-4 and abs(a["dsr"] - .9004) < 5e-4

def test_expected_max():
    for n in (10, 100, 1000):
        sim = RNG(n).normal(size=(20000, n)).max(1).mean()
        assert abs(B.expected_max_sharpe(n, 1) / sim - 1) < .03

def test_deflated_size_and_power():
    def best(i, edge):
        x = RNG(i).normal(size=(1000, 50)); x[:, 0] += edge
        s = x.mean(0) / x.std(0); return B.deflated_sharpe(x[:, s.argmax()], s)["dsr"] > .95
    fp = np.mean([best(i, 0) for i in range(1000)]); pw = np.mean([best(i, .25) for i in range(300)])
    print("@ DSR false positive / power", fp, pw); assert fp < .07 and pw > .9

def test_pnl_by_hand():
    w = D({"a": [1., 0, 0], "b": [0., 1, 0]}); r = D({"a": [.5, .1, .1], "b": [.5, .2, .2]})
    p = B.pnl_from_weights(w, r, cost_bps=100)
    assert np.allclose(p["gross"], [0, .1, .2]) and np.allclose(p["turnover"], [0, 1, 2]) and np.allclose(p["net"], [0, .09, .18])
    f = B.pnl_from_weights(w, r, funding=D({"a": [.01] * 3, "b": [.01] * 3}))
    assert np.allclose(f["funding"], [0, -.01, -.01])
    assert np.isclose(B.breakeven_cost_bps(p), .3 / 3 * 1e4)
    hold = B.pnl_from_weights(D({"a": [.5] * 3, "b": [.5] * 3}), r)      # rebalancing after drift
    assert np.isclose(hold["turnover"].iloc[2], 2 * abs(.5 - .5 * 1.1 / 1.15))

def test_pnl_guards():
    w = D({"a": [1.] * 4}); r = D({"a": [.1, .1, np.nan, .1]})
    with pytest.raises(ValueError, match="no return"): B.pnl_from_weights(w, r)
    with pytest.raises(ValueError): B.pnl_from_weights(w, r.fillna(0), delay=0)

def test_performance():
    p = B.performance([.1, -.5, .2, .1], 1)
    assert np.isclose(p["max_drawdown"], -.5) and np.isclose(p["total"], 1.1 * .5 * 1.2 * 1.1 - 1)
    assert np.isclose(B.performance([-.2, .1], 1)["max_drawdown"], -.2)   # loss from day one counts
    assert B.performance([.1, -1.2], 1)["ruined"]

def test_lookahead():
    x = pd.Series(RNG().normal(size=400).cumsum(), pd.date_range("2020", periods=400))
    good = lambda s: (s - s.rolling(20).mean()) / s.rolling(20).std()
    assert B.lookahead_test(good, x)["clean"]
    assert B.lookahead_test(lambda s: good(s).dropna(), x)["clean"]
    for bad in (lambda s: (s - s.mean()) / s.std(), lambda s: s.rolling(5, center=True).mean(), lambda s: s.shift(-1)):
        assert not B.lookahead_test(bad, x)["clean"]

def test_delay_curve():
    r = D(RNG(1).normal(0, .01, (1000, 3)))
    c = B.delay_curve(np.sign(r.shift(-1)).fillna(0), r, 252)       # perfect foresight, one bar deep
    assert c[1] > 20 and abs(c[2]) < 2

def test_limit_fill():
    f = B.limit_fill
    assert f(95, 101, 94, 100, "buy") == 95 and f(102, 103, 100, 100, "buy") is None and f(102, 103, 99, 100, "buy") == 100
    assert f(105, 106, 99, 100, "sell") == 105 and f(98, 100, 97, 100, "sell") is None
    assert f(102, 103, 99.95, 100, "buy", trade_through=.001) is None

def test_pbo():
    noise = np.mean([B.pbo(RNG(i).normal(size=(800, 20)), 10)["pbo"] for i in range(60)])
    x = RNG(1).normal(size=(800, 20)); x[:, 3] += .3
    edge = B.pbo(x, 10)["pbo"]; print("@ PBO noise/edge", noise, edge)
    assert .4 < noise < .6 and edge < .02

def test_reality_check():
    def p(i, e):
        r = RNG(i); m = r.normal(size=(500, 1)); x = .7 * m + r.normal(size=(500, 20)); x[:, 0] += e
        return B.reality_check(x, reps=300, block=5)
    fp = np.mean([p(i, 0)["p"] < .05 for i in range(200)]); a = p(1, .4)
    print("@ SPA size", fp); assert fp < .1 and a["p"] < .05 and "0" in a["survivors_5pct"]

def test_walk_forward():
    s = B.walk_forward_splits(100, 50, 20, gap=5)
    assert all(tr.max() + 5 < te.min() and len(tr) == 50 for tr, te in s)
    assert np.concatenate([t for _, t in s]).tolist() == list(range(55, 100))
    w = B.walk_forward_select(D(RNG().normal(size=(3000, 30))), 250, 50)["oos"]
    assert abs(w.mean() / w.std() * np.sqrt(len(w))) < 3 and w.index.is_unique

def test_purged_kfold():
    s = np.arange(100); e = s + 5
    for tr, te in B.purged_kfold(s, e, 5, embargo=3):
        assert all(e[i] < s[te].min() or s[i] > e[te].max() + 3 for i in tr)

def test_shift_placebo():
    def p(i, skill):
        r = RNG(i); R = r.normal(.0005, .01, (600, 4)); nxt = np.vstack([R[1:], R[:1]])
        w = pd.DataFrame((skill * nxt / .01 + r.normal(size=R.shape))).rolling(3, min_periods=1).mean() + .5
        return B.shift_placebo(w, pd.DataFrame(R), n=500)["p"]
    fp = np.mean([p(i, 0) < .05 for i in range(1000)]); pw = np.mean([p(i, .3) < .05 for i in range(100)])
    print("@ placebo size/power", fp, pw); assert .03 < fp < .07 and pw > .9
    r = D(RNG(3).normal(.002, .01, (500, 2)))
    assert B.shift_placebo(D(np.ones((500, 2))), r)["p"] > .3     # always long a bull market: no timing
    # FFT equals brute force
    w = RNG(5).normal(size=(50, 2)); a = B.shift_placebo(pd.DataFrame(w), pd.DataFrame(r.to_numpy()[:50]), n=10**9)
    H = np.vstack([np.zeros((1, 2)), w[:-1]]); R = r.to_numpy()[:50]
    q = [(np.roll(H, k, 0) * R).sum() / 50 for k in range(1, 50)]
    assert np.isclose(a["mean_placebo"], np.mean(q)) and np.isclose(a["mean_actual"], (H * R).sum() / 50)

def test_sensitivity():
    seen = []
    def f(p): seen.append(p); return -(p["x"] - 10) ** 2 + p["n"] * 0
    a = B.sensitivity(f, {"x": 10.0, "n": 2, "flag": True, "name": "z"}, joint=50)
    assert a["base_percentile"] == 100 and set(a["one_at_a_time"]["param"]) == {"x", "n"}
    assert all(isinstance(p["n"], int) and p["flag"] is True for p in seen) and {1, 3} <= {p["n"] for p in seen}

def test_concentration():
    a = B.concentration([10, 1, -2, 3], drop=(1, 2)); assert a["total_without_top1"] == 2 and np.isclose(a["top1_share"], 10 / 12)
    assert B.concentration([5, 5, 1], ["c", "c", "d"])["n"] == 2


def _dip(p):                                                     # causal long-only dip buyer, no edge in random data
    r = p.pct_change(); z = (p / p.shift(3) - 1).rank(axis=1); w = (z <= p.shape[1] // 2).astype(float); w = w.div(w.sum(axis=1), axis=0).where(z.notna().all(axis=1), 0.)
    return (w.shift(1) * r).sum(axis=1).iloc[5:]

def test_versus_holding():
    ps = []
    for i in range(400):
        g = np.random.default_rng(i); R = pd.DataFrame(g.normal(.002, .02, (500, 1)) + g.normal(0, .02, (500, 10))); w = pd.DataFrame(g.random((500, 10))); w = w.div(w.sum(axis=1), axis=0)
        ps.append(B.versus_holding((w.shift(1) * R).sum(axis=1).iloc[1:], R, 365)["alpha_p"])
    h = B.versus_holding((w.shift(1) * R).sum(axis=1).iloc[1:] + .003, R, 365); s = np.mean(np.array(ps) < .05); print("@ versus holding size", s); assert .02 < s < .08 and h["alpha_p"] < .01 and abs(h["beta"] - 1) < .1 and h["sharpe_holding"] > 1

def test_survivor_placebo():
    g = np.random.default_rng(3); R = g.normal(0, .02, (500, 1)) + g.normal(0, .04, (500, 200)) - .001; L = np.exp(np.vstack([np.zeros(200), R.cumsum(0)])); keep = np.argsort(L[-1])[-20:]; idx = pd.date_range("2023", periods=501)
    a = B.survivor_placebo(_dip, pd.DataFrame(L[:, keep], idx), 200, reps=60); b = B.survivor_placebo(_dip, pd.DataFrame(L[:, :20], idx), 21, reps=60); print("@ survivor placebo Sharpe (annual) winners/all", a["sharpe_placebo_mean"] * 365 ** .5, b["sharpe_placebo_mean"] * 365 ** .5, a["p_selection_alone"])
    assert a["sharpe_placebo_mean"] * 365 ** .5 > 1.2 and abs(b["sharpe_placebo_mean"]) * 365 ** .5 < .5 and a["verdict"].startswith("FAIL")

def test_annualised_trials_rejected():
    r = np.random.default_rng(1).normal(.001, .01, 500)
    with pytest.raises(ValueError): B.deflated_sharpe(r, trial_sharpes=[1.9, .5, 1.1])

def test_breakeven_against_holding():
    i = range(4); p = pd.DataFrame({"gross": [.01] * 4, "funding": 0., "turnover": [1.] * 4}, i); assert np.isclose(B.breakeven_cost_bps(p), 100) and np.isclose(B.breakeven_cost_bps(p, pd.Series(.009, i)), 10)

def test_placebo_never_passes():                                 # a genuine, tradable edge (prices really do trend) still only gets "not proven"
    g = np.random.default_rng(5); R = g.normal(0, .02, (400, 20)) + np.repeat(g.normal(0, .012, (8, 20)), 50, axis=0); P = pd.DataFrame(100 * np.exp(np.vstack([np.zeros(20), R.cumsum(0)])), pd.date_range("2023", periods=401))
    def mom(p): w = (p.pct_change(10).rank(axis=1, ascending=False) <= 4).astype(float) / 4; return (w.shift(1) * p.pct_change()).sum(axis=1).iloc[15:]
    a = B.survivor_placebo(mom, P, 60, reps=60); print("@ placebo on a real edge", a); assert a["p_selection_alone"] < .05 and a["verdict"].startswith("NOT PROVEN")

def test_winners_removed():
    g = np.random.default_rng(6); R = g.normal(0, .01, (600, 1)) + g.normal(0, .015, (600, 60)); few = R.copy(); few[:, :3] += .012; broad = R + np.repeat(g.normal(0, .004, (6, 60)), 100, axis=0); ix = pd.date_range("2023", periods=601)
    def mom(p): z = p.pct_change(40).rank(axis=1, ascending=False); w = (z <= 6).astype(float) / 6; return (w.shift(1) * p.pct_change()).sum(axis=1).iloc[45:]
    P = lambda R: pd.DataFrame(100 * np.exp(np.vstack([np.zeros(60), R.cumsum(0)])), ix); a, b = B.winners_removed(mom, P(few)), B.winners_removed(mom, P(broad)); print("@ winners removed: alpha p three stars/broad edge", a["alpha_p"].round(3).tolist(), b["alpha_p"].round(3).tolist())
    assert a.loc[0, "alpha_p"] < .01 and a.loc[.05, "alpha_p"] > .05 and a.loc[.05, "removed"] == 3 and (b["alpha_p"] < .05).all() and set(a.loc[.05, "names"].split(", ")) == {"0", "1", "2"}
    with pytest.raises(ValueError, match="dated"): B.winners_removed(lambda p: pd.Series(np.zeros(20)), P(few))

def test_bad_prices_stop():
    g = np.random.default_rng(7); R = pd.DataFrame(g.standard_t(3, (400, 30)) * .03, columns=[f"a{i}" for i in range(30)]).clip(-.6); net = R.mean(axis=1); B.versus_holding(net, R, 365)
    for bad in ([33999., -.99997], [-.9, 9.2], [25., 0.]):
        X = R.copy(); X.iloc[100:102, 4] = bad
        with pytest.raises(ValueError, match="a4"): B.versus_holding(net, X, 365)
        assert B.versus_holding(net, X, 365, allow_jumps=True)["total_holding"] is not None
        w = pd.DataFrame(0., X.index, X.columns); w["a1"] = 1.; B.pnl_from_weights(w, X); w["a4"] = .5     # only held assets matter
        with pytest.raises(ValueError, match="a4"): B.pnl_from_weights(w, X)
    X = R.copy(); X.iloc[100, 4] = -.97; X.iloc[200, 5] = 4.; X.iloc[201:206, 5] = 0.; B.versus_holding(net, X, 365)          # a real collapse and a jump that stays are allowed
