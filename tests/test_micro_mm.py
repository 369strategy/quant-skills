"""Known answers + simulations for micro.py and mm_exec.py"""
import numpy as np, pandas as pd, pytest
from scipy import optimize
import micro as M, mm_exec as X
RNG = lambda s=0: np.random.default_rng(s)

def test_asof():
    assert M.asof([1, 2, 3], [10, 20, 30], [0, 2, 2.5, 9], max_age=5).tolist()[1:3] == [20, 20]
    a = M.asof([1, 2, 3], [10, 20, 30], [0, 2, 9], strict=True, max_age=5); assert np.isnan(a[[0, 2]]).all() and a[1] == 10
    t = pd.to_datetime(["2025-01-01 00:00:01", "2025-01-01 00:00:02"]); assert M.asof(t, [1, 2], t + pd.Timedelta("500ms")).tolist() == [1, 2]

def test_markouts():
    r = RNG(); n = 20000; qt = np.arange(n) * 1.0; s = r.choice([-1, 1], n)
    mid = 100 + np.r_[0, np.cumsum(s * .004 + r.normal(0, .003, n))[:-1]]          # each buy moves the mid +0.4 cent within 1 s
    m = M.markouts(qt + .5, mid + s * .01, s, qt, mid, None, horizons=(1, 5)); print("@ markouts\n", m)
    assert abs(m.loc[1, "effective_bp"] - 1) < .02 and abs(m.loc[1, "impact_bp"] - .4) < .02 and abs(m.loc[1, "realised_bp"] - .6) < .02
    late = M.markouts([5000.5], [100], [1], [0, 1, 10000], [100, 100, 101], None, horizons=(1,)); assert late.empty   # stale mid: dropped, not scored

def test_roll():
    r = RNG(1); v = np.cumsum(r.normal(0, .02, 50000)); a = M.roll_spread(100 + v + r.choice([-.05, .05], 50000))
    assert abs(a["spread"] - .1) < .004 and abs(a["efficient_vol_per_trade"] - .02) < .004
    assert np.isnan(M.roll_spread(np.cumsum(np.convolve(r.normal(size=5000), [1, 1])))["spread"])

def test_kyle():
    k = M.kyle_equilibrium(2, 5); r = RNG(2); v, u = r.normal(0, 2, 200000), r.normal(0, 5, 200000)
    x = k["insider_aggressiveness"] * v; y = x + u; p = k["lambda"] * y
    assert abs(np.polyfit(y, v, 1)[0] - k["lambda"]) < .003 and abs(((v - p) * x).mean() - k["insider_profit"]) < .05   # efficient price, insider profit
    best = max(np.linspace(.5, 5, 91), key=lambda b: ((v - k["lambda"] * (b * v + u)) * b * v).mean()); assert abs(best - 2.5) < .1
    q = r.normal(size=5000); dp = .3 * q - .1 * np.r_[0, q[:-1]] + r.normal(size=5000)
    a = M.kyle_lambda(dp, q); assert abs(a["lambda"] - .3) < .05 and abs(a["lambda_long_run"] - .2) < .1

def test_glosten_milgrom():
    g = M.glosten_milgrom(.6, 110, 90, .3); r = RNG(3); n = 400000
    hi = r.random(n) < .6; inf = r.random(n) < .3; buy = np.where(inf, hi, r.random(n) < .5); v = np.where(hi, 110, 90)
    assert abs((g["ask"] - v[buy]).mean()) < .06 and abs((v[~buy] - g["bid"]).mean()) < .06      # zero profit on each side
    s = M.glosten_milgrom(.5, 1, -1, .3); assert np.isclose(M.max_informed_share(s["ask"], 1), .3)

def test_ofi_and_classify():
    assert M.order_flow_imbalance([10, 10, 11, 10], [5, 8, 2, 4], [12, 12, 12, 11], [5, 5, 3, 6]).tolist() == [0, 3, 2 + 2, -2 - 6]
    assert M.classify_trades([10.1, 9.9, 10, 10.05], [10, 10, 10, 10.05]).tolist() == [1, -1, 1, 1]

def test_lead_lag():
    r = RNG(4); g = np.arange(0, 20000, .05); p = np.exp(np.cumsum(r.normal(0, 1e-4, len(g))))
    ta, tb = np.sort(r.uniform(5, 19990, 40000)), np.sort(r.uniform(5, 19990, 8000))
    pa, pb = p[np.searchsorted(g, ta)], p[np.searchsorted(g, tb - .5)]                          # B repeats A half a second later
    a = M.lead_lag(ta, pa, tb, pb, np.round(np.arange(-2, 2.1, .25), 2)); print("@ lead-lag", a["best_lag"], a["best_corr"])
    assert a["best_lag"] == .5 and a["lead_ratio_a"] > 1.4      # sparse ticks smear the lead, so the ratio is modest
    z = M.lead_lag(ta, pa, tb, p[np.searchsorted(g, tb)], np.round(np.arange(-2, 2.1, .25), 2)); assert z["best_lag"] == 0   # busier feed gets no false lead

def test_price_discovery():
    def sim(l1, l2, n=30000):
        r = RNG(5); m = np.cumsum(r.normal(0, 1e-3, n)); lag = lambda k: np.r_[np.zeros(k), m[:n - k]] if k else m
        return np.exp(lag(l1) + r.normal(0, 2e-4, n)), np.exp(lag(l2) + r.normal(0, 2e-4, n))
    a, b = M.price_discovery(*sim(0, 1)), M.price_discovery(*sim(0, 0))
    print("@ info share leader/equal", a["info_share_1"], b["info_share_1_mid"]); assert a["info_share_1_mid"] > .9 and a["component_share_1"] > .8 and abs(b["info_share_1_mid"] - .5) < .1

def test_hasbrouck():
    r = RNG(6); x = r.normal(size=50000); ret = .5 * x - .2 * np.r_[0, x[:-1]] + r.normal(size=50000)
    h = M.hasbrouck_impact(ret, x); assert abs(h["immediate"] - .5) < .02 and abs(h["permanent"] - .3) < .05

def test_avellaneda_stoikov():
    """setting of the 2008 paper: sigma 2, A 140, k 1.5, gamma .1 -> average spread 1.49, and far lower P&L risk than quoting symmetrically"""
    kw = dict(sigma=2, gamma=.1, k=1.5); sp = np.mean([X.avellaneda_stoikov(100, 0, time_left=t, **kw)["spread"] for t in np.linspace(0, 1, 101)])
    inv = lambda s, q, t: (lambda a: (a["bid"], a["ask"]))(X.avellaneda_stoikov(s, q, time_left=t, **kw))
    a = X.simulate_quoting(inv, 100, 2, 140, 1.5, 1, .005); b = X.simulate_quoting(lambda s, q, t: (s - sp / 2, s + sp / 2), 100, 2, 140, 1.5, 1, .005)
    print("@ A-S spread, inventory mean/sd, symmetric mean/sd", sp, a["mean"], a["sd"], b["mean"], b["sd"])
    assert abs(sp - 1.49) < .01 and 55 < a["mean"] < 72 and a["sd"] < .65 * b["sd"] and a["final_q_sd"] < .5 * b["final_q_sd"]

@pytest.mark.parametrize("drift", [0, .002])
def test_glft_against_exact_eigenvector(drift):
    s, g, k, A, Q = .3, .01, .3, .9, 40                                    # parameters of the GLFT paper
    al, be, et = k / 2 * g * s ** 2, k * drift, A * (1 + g / k) ** -(1 + k / g); q = np.arange(-Q, Q + 1)
    w, v = np.linalg.eigh(np.diag(al * q ** 2 - be * q) - et * (np.eye(2 * Q + 1, k=1) + np.eye(2 * Q + 1, k=-1))); f = np.abs(v[:, 0])
    for i in (-3, 0, 3):
        a = X.glft_quotes(100, i, s, g, k, A, drift=drift); j = i + Q; base = np.log(1 + g / k) / g
        eb, ea = np.log(f[j] / f[j + 1]) / k + base, np.log(f[j] / f[j - 1]) / k + base
        assert abs(a["bid_distance"] / eb - 1) < .02 and abs(a["ask_distance"] / ea - 1) < .02

def test_fill_intensity():
    d = np.arange(1, 9) * .1; n = RNG(7).poisson(140 * np.exp(-1.5 * d) * 20); f = X.fit_fill_intensity(d, np.full(8, 20.), n)
    assert abs(f["k"] - 1.5) < 3 * f["k_se"] and abs(f["A"] / 140 - 1) < .05

def test_almgren_chriss():
    kw = dict(X=1e6, T=5, N=5, sigma=.95, eta=2.5e-6, gamma=2.5e-7, epsilon=.0625); a = X.almgren_chriss(risk_aversion=1e-6, **kw)
    print("@ A-C kappa, half-life", a["kappa"], a["half_life"]); assert abs(a["kappa"] - .61) < .01 and abs(a["half_life"] - 1.6) < .1   # paper's example
    def obj(n): x = 1e6 - np.cumsum(np.r_[0, n, 1e6 - n.sum()]); t = -np.diff(x); return .5 * 2.5e-7 * 1e12 + .0625 * 1e6 + (2.5e-6 - 1.25e-7) * (t ** 2).sum() + 1e-6 * .95 ** 2 * (x[1:] ** 2).sum()
    o = optimize.minimize(lambda z: obj(z * 1e6) / 1e6, np.full(4, .2)); assert np.allclose(a["trades"][:4], o.x * 1e6, rtol=.01)
    assert np.allclose(X.almgren_chriss(risk_aversion=0, **kw)["trades"], 2e5)
    assert np.isfinite(X.almgren_chriss(1e6, 5, 500, 100, 1e-6, risk_aversion=1)["holdings"]).all()

def test_obizhaeva_wang():
    o = X.obizhaeva_wang(100, 2, 1.5, N=2001); assert abs(o["first_block"] - 20) < 1e-9 and abs(o["trades"][0] - 20) < .1 and abs(2 * o["first_block"] + 2 * o["rate"] - 100) < 1e-9
    o = X.obizhaeva_wang(100, 2, 1.5, N=6); c = lambda n: X.transient_cost(n, o["times"], 1.5, .01)
    z = optimize.minimize(lambda v: c(np.r_[v, 100 - v.sum()]), np.full(5, 100 / 6)).fun; assert abs(c(o["trades"]) / z - 1) < 1e-4 and z < c(np.full(6, 100 / 6))

def test_shortfall():
    a = X.implementation_shortfall(1, 100, [(100.1, 5)], 10, 101, fees=.5); assert np.isclose(a["execution_bp"], 5) and np.isclose(a["missed_bp"], 50) and np.isclose(a["total_bp"], 60)
    assert np.isclose(X.sqrt_impact_bp(1e4, 1e6, .02), 20)

def test_markout_weighting():
    """small trades harmless, large ones informed: equal weight says makers earn, money weight says they lose"""
    r = RNG(9); n = 20000; qt = np.arange(n) * 2.; s = r.choice([-1, 1], n); big = r.random(n) < .2; mid = 100 + np.r_[0, np.cumsum(s * big * .03)[:-1]]
    m = M.markouts(qt + .5, mid + s * .01, s, qt, mid, np.where(big, 50, 2), horizons=(3,)).loc[3]; assert m["realised_equal_bp"] > .2 and m["realised_bp"] < -1

def test_stale_quotes_flagged():
    """same trades, three feeds: every change, only-on-change with quiet spells, and a 12-second snapshot"""
    import warnings
    r = RNG(11); n = 40000; tt = np.arange(n) * .5 + .25; quiet = (np.arange(n) // 2000) % 2; mv = r.normal(0, .008, n) * (1 - .97 * quiet) * (r.random(n) < .5); mid = 100 + np.cumsum(mv); qt = np.arange(n) * .5; s = r.choice([-1, 1], n); px = mid + s * .01; ch = np.r_[True, mv[1:] != 0]
    with warnings.catch_warnings():
        warnings.simplefilter("error"); a = M.markouts(tt, px, s, qt, mid, np.ones(n), horizons=(5,)); b = M.markouts(tt, px, s, qt[ch], mid[ch], np.ones(n), horizons=(5,), max_age=15)
    assert a["stale_mid"].iloc[0] == b["stale_mid"].iloc[0] == 0 and abs(a["effective_bp"].iloc[0] - 1) < .02
    with pytest.warns(UserWarning, match="too slow"): c = M.markouts(tt, px, s, qt[::24], mid[::24], np.ones(n), horizons=(15,), max_age=15)
    assert c["stale_mid"].iloc[0] == 1
    with pytest.warns(UserWarning, match="too slow"): M.markouts(tt, px, s, qt[::24], mid[::24], np.ones(n), horizons=(15,), max_age=5)       # most trades have no mid
