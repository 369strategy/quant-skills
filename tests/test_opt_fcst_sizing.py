"""Known answers + simulations for options.py, forecast.py and the newer parts of sizing.py"""
import numpy as np, pandas as pd, pytest
from scipy import stats
from scipy.signal import lfilter
import options as O, forecast as C, sizing as Z
RNG = lambda s=0: np.random.default_rng(s)

def test_bs_textbook():
    a, b = O.black_scholes(42, 40, .5, .2, .1), O.black_scholes(42, 40, .5, .2, .1, kind="put"); assert abs(a["price"] - 4.76) < .005 and abs(b["price"] - .81) < .005    # Hull
    base = dict(S=100., K=110., T=.7, sigma=.45, r=.04, q=.02)
    for kind in ("call", "put"):
        g = O.black_scholes(**base, kind=kind)
        def d(k, h, f="price"): return (O.black_scholes(**{**base, k: base[k] + h}, kind=kind)[f] - O.black_scholes(**{**base, k: base[k] - h}, kind=kind)[f]) / (2 * h)
        for n, v in (("delta", d("S", .01)), ("gamma", d("S", .01, "delta")), ("vega", d("sigma", 1e-4)), ("theta", -d("T", 1e-4)), ("rho", d("r", 1e-5)), ("vanna", d("sigma", 1e-4, "delta")), ("volga", d("sigma", 1e-4, "vega"))):
            assert np.isclose(g[n], v, rtol=1e-4), (kind, n)

def test_implied_vol():
    for K in (40, 100, 300):
        for v in (.05, .6, 3):
            k = "call" if K > 90 else "put"; p = float(O.black_scholes(100, K, .3, v, .03, .01, k)["price"]); iv = O.implied_vol(p, 100, K, .3, .03, .01, k); assert np.isnan(iv) if p < 1e-9 else abs(iv - v) < 1e-4
    assert np.isnan(O.implied_vol(5, 100, 90, .5)) and np.isnan(O.implied_vol(101, 100, 90, .5))

def test_forward_and_arbitrage():
    K = np.arange(70, 140, 5.); c, p = (O.black_scholes(100, K, .5, .5, .05, .02, k)["price"] for k in ("call", "put")); f = O.implied_forward(K, c, p, .5)
    assert abs(f["forward"] - 100 * np.exp(.015)) < 1e-6 and abs(f["discount"] - np.exp(-.025)) < 1e-9 and O.check_arbitrage(K, c)["clean"]
    c[5] += 2; assert {v[0] for v in O.check_arbitrage(K, c)["violations"]} >= {"butterfly"}

def test_smile():
    K = np.arange(60, 161, 5.); F, T = 100., .25; k = np.log(K / F); true = np.sqrt((.02 + .1 * (-.4 * (k - .02) + np.sqrt((k - .02) ** 2 + .04))) / T)
    s = O.fit_smile(K, true, F, T); assert s["rmse_vol"] < 1e-4 and s["arb_free"]
    g = np.linspace(5, 600, 6000); q = O.density(s, g); dx = g[1] - g[0]; assert abs(q.sum() * dx - 1) < .005 and abs((q * g).sum() * dx - F) < .5
    assert abs(O.prob_above(s, 110.) - q[g > 110].sum() * dx) < .003
    naive = O.black_scholes(F, 90., T, s["vol"](90.))["prob_itm"]; p90 = O.prob_above(s, 90.); print("@ P(>90) smile vs N(d2), numerical truth", p90, naive, q[g > 90].sum() * dx); assert abs(naive - p90) > .03 and abs(p90 - q[g > 90].sum() * dx) < .003
    fl = O.fit_smile(K, np.full(len(K), .5), F, T); assert abs(O.prob_above(fl, 120.) - O.black_scholes(F, 120., T, .5)["prob_itm"]) < 1e-3

def test_model_free_vol():
    K = np.arange(20, 400, 1.); q = np.where(K < 100, O.black_scholes(100, K, .25, .6, kind="put")["price"], O.black_scholes(100, K, .25, .6)["price"]); assert abs(O.model_free_vol(K, q, 100, .25)["vol"] - .6) < .003

def test_delta_hedge():
    r = RNG(1); s = 100 * np.exp(np.c_[np.zeros(1500), np.cumsum(r.normal(-.5 * .16 / 252, .4 / np.sqrt(252), (1500, 63)), 1)]); p = float(O.black_scholes(100, 100, .25, .4)["price"])
    a = np.array([O.delta_hedge(x, 100, .25, .4, p)["pnl"] for x in s]); hi = float(O.black_scholes(100, 100, .25, .5)["price"]); b = np.array([O.delta_hedge(x, 100, .25, .4, hi)["pnl"] for x in s])
    assert abs(a.mean()) < .15 and a.std() < .2 * p and abs(b.mean() - (hi - p)) < .15 and O.delta_hedge(s[0], 100, .25, .4, p, cost_bps=10)["pnl"] < a[0]

def test_rolling_origin_sees_only_past():
    y = pd.Series(np.arange(300.)); seen = []
    def f(p, h, e, ef): seen.append((p.iloc[-1], len(p))); return np.full(h, p.iloc[-1])
    t = C.rolling_origin(y, {"f": f, "drift": C.drift}, horizon=3, initial=100, step=7, window=50); assert (t["actual"] - t["f"] == 3).all() and np.allclose(t["drift"], t["actual"]) and {n for _, n in seen} == {50}
    assert C.seasonal_naive(3)(pd.Series([1, 2, 3, 4, 5, 6]), 5).tolist() == [4, 5, 6, 4, 5]

def test_forecast_comparison_size():
    def dm(i, h):
        r = RNG(i); e = lambda: np.convolve(r.normal(size=200 + h - 1), np.ones(h), "valid"); c = e(); return pd.DataFrame({"actual": c * 0, "naive": c + e(), "m": c + e()})
    for h in (1, 4): s = np.mean([C.compare_forecasts(dm(i, h), horizon=h).loc["m", "p_better"] < .05 for i in range(2000)]); print("@ DM size h", h, s); assert .02 < s < .08
    def cw(i):                                               # truth is noise; the bigger model estimates a useless slope
        r = RNG(i); y, x = r.normal(size=300), r.normal(size=300); f = np.array([x[t] * (x[t - 100:t] @ y[t - 100:t]) / (x[t - 100:t] @ x[t - 100:t]) for t in range(100, 300)]); return pd.DataFrame({"actual": y[100:], "naive": np.zeros(200), "m": f})
    T = [cw(i) for i in range(1500)]; a, b = (np.mean([C.compare_forecasts(t, nested=n).loc["m", "p_better"] < .05 for t in T]) for n in (True, False)); print("@ Clark-West size, DM on nested", a, b); assert .02 < a < .08 and b < .02

def test_sarimax():
    y = lfilter([1], [1, -.6], RNG(2).normal(size=700))[100:]; s = C.select_sarimax(y, 2, 1); print("@ SARIMAX order", s["order"], s["leftover_autocorr_p"]); assert s["order"][0] >= 1 and s["leftover_autocorr_p"] > .01
    t = C.rolling_origin(pd.Series(y), {"naive": C.naive, "mean": C.historical_mean, "ar": C.sarimax((1, 0, 0), trend="c")}, initial=300, step=3); c = C.compare_forecasts(t); assert c.loc["ar", "rmse"] < c.loc["mean", "rmse"] and c.loc["ar", "p_better"] < .05

def test_brier():
    p = RNG(3).choice([.1, .3, .5, .8], 5000); y = (RNG(4).random(5000) < p).astype(float); b = C.brier(p, y); assert np.isclose(b["brier"], b["reliability"] - b["resolution"] + b["uncertainty"]) and b["reliability"] < .001 and ((b["table"]["lo95"] < b["table"]["forecast"]) & (b["table"]["forecast"] < b["table"]["hi95"])).sum() >= 3
    assert np.isclose(C.brier([.9, .1], [1, 0])["brier"], .01) and np.isclose(C.brier([.5] * 4, [1, 0, 1, 0])["skill"], 0)

def test_calibration():
    def one(i, k): r = RNG(i); z = r.normal(0, 1.2, 600); y = r.random(600) < 1 / (1 + np.exp(-z)); return C.calibration_test(1 / (1 + np.exp(-k * z)), y)
    s = np.mean([one(i, 1)["p"] < .05 for i in range(800)]); o = one(1, 2); print("@ calibration size", s, "overconfident slope", o["slope"]); assert .03 < s < .075 and o["p"] < .01 and o["slope"] < .7

def test_compare_probabilities():
    def one(i): r = RNG(i); q = r.uniform(.1, .9, 100); y = np.repeat(r.random(100) < q, 4); n = lambda: np.repeat(np.clip(q + r.normal(0, .1, 100), .01, .99), 4); return C.compare_probabilities(n(), n(), y, np.repeat(np.arange(100), 4))["p"]
    s = np.mean([one(i) < .05 for i in range(1500)]); print("@ paired Brier size", s); assert .03 < s < .07

def test_crps_pit():
    s = RNG(5).normal(size=(1, 200000)); y = .7; assert abs(C.crps(s, [y])[0] - (y * (2 * stats.norm.cdf(y) - 1) + 2 * stats.norm.pdf(y) - 1 / np.sqrt(np.pi))) < .003 and np.isclose(C.crps([[3, 3]], [5])[0], 2)
    r = RNG(6); a = r.normal(size=500); assert C.pit_test(r.normal(size=(500, 400)), a)["p"] > .01 and C.pit_test(r.normal(0, .6, (500, 400)), a)["p"] < .001

def test_kelly_binary():
    a = Z.kelly_binary(.6, .5); assert np.isclose(a["full"], .2) and np.isclose(a["growth"], .6 * np.log(1.2) + .4 * np.log(.8)) and Z.kelly_binary(.3, .5)["side"] is None and Z.kelly_binary(.3, .52, no_price=.5)["side"] == "no" and Z.kelly_binary(.3, .5)["half"] == 0 and Z.kelly_binary(.52, .5, .03)["side"] is None
    assert np.isclose(Z.kelly_odds(.6, 1), .2) and np.isclose(Z.shrunk_probability(.8, .5, 0), .5)

def test_kelly_uncertain():
    a, b = Z.kelly_uncertain(.6, .02, .5), Z.kelly_uncertain(.6, .1, .5); r = RNG(7); e = r.beta(.6 * 23, .4 * 23, 100000); k = np.clip((e - .5) / .5, 0, None); g = lambda s: (.6 * np.log(1 + s * k) + .4 * np.log(np.maximum(1 - s * k, 1e-300))).mean()
    print("@ Baker-McHale shrink se .02/.1", a["shrink"], b["shrink"]); assert .93 < a["shrink"] < 1 and .4 < b["shrink"] < .8 and g(b["shrink"]) > g(1) and Z.kelly_uncertain(.45, .05, .5)["fraction"] == 0

def test_kelly_outcomes():
    p, c = np.array([.5, .3, .2]), np.array([.4, .35, .25]); a = Z.kelly_outcomes(p, c); assert abs(a["growth"] - (p * np.log(p / c)).sum()) < 1e-5     # fair book: growth = KL divergence
    b = Z.kelly_outcomes([.6, .4], [.5, 1.]); assert abs(b["fractions"][0] - .2) < 1e-3 and b["fractions"][1] == 0

def test_kelly_portfolio():
    one = Z.kelly_portfolio([[1.]] * 6 + [[-1.]] * 4); assert abs(one["weights"][0] - .2) < 1e-4
    dup = Z.kelly_portfolio([[1., 1.]] * 6 + [[-1., -1.]] * 4); assert abs(dup["weights"].sum() - .2) < 1e-3
    ind = [[a, b] for a in [1.] * 6 + [-1.] * 4 for b in [1.] * 6 + [-1.] * 4]; w = Z.kelly_portfolio(ind)["weights"]; assert .18 < w[0] < .2 and np.isclose(w[0], w[1], atol=1e-3) and np.abs(Z.kelly_portfolio(ind, max_gross=.1)["weights"]).sum() < .1001
    assert Z.kelly_portfolio([[-1.]] * 6 + [[1.]] * 4)["weights"][0] < -.19

def test_drawdown_limited():
    x = np.r_[np.ones(60), -np.ones(40)]; a = Z.drawdown_limited(x, .3, .1); r = RNG(8).choice(x, (20000, 1500)); low = np.cumprod(1 + a["fraction"] * r, 1).min(1); full = np.cumprod(1 + a["kelly"] * r, 1).min(1)
    print("@ P(lose 30%): limited, full Kelly", (low < .7).mean(), (full < .7).mean(), "share of Kelly", a["share_of_kelly"]); assert .04 < (low < .7).mean() <= .1 and (full < .7).mean() > .4

def _bets(i, w, G=60, m=4):
    r = RNG(i); mk = np.repeat(r.normal(0, 1, G), m) + r.normal(0, .3, G * m); sig = r.normal(0, .8, G * m); y = r.random(G * m) < 1 / (1 + np.exp(-(mk + w * sig))); f = lambda z: 1 / (1 + np.exp(-z)); return f(mk + sig), f(mk), y.astype(float), np.repeat(np.arange(G), m)

def test_market_weight():
    a = [C.market_weight(*_bets(i, 0)) for i in range(400)]; b = [C.market_weight(*_bets(i, .5)) for i in range(200)]; s = np.mean([x["ci"][0] > 0 or x["ci"][1] < 0 for x in a]); c = np.mean([x["ci"][0] < .5 < x["ci"][1] for x in b])
    print("@ market weight: size, mean at true .5, coverage", s, np.mean([x["weight"] for x in b]), c); assert s < .085 and abs(np.mean([x["weight"] for x in b]) - .5) < .05 and c > .91

def test_stake_against_market():
    assert Z.stake_against_market(.7, .59, .6, -.05, .19)["fraction"] == 0; a = Z.stake_against_market(.7, .59, .6, .9, .1); assert a["proven"] and 0 < a["fraction"] < Z.kelly_binary(.7, .6)["full"]
    assert Z.stake_against_market(.7, .59, .6, .2, .15)["if_true"] >= 0

def test_calibration_clusters():
    def one(i): r = RNG(i); z = np.repeat(r.normal(0, 1.2, 100), 5); u = np.repeat(r.random(100), 5); y = (u < 1 / (1 + np.exp(-z))).astype(float); return C.calibration_test(1 / (1 + np.exp(-z)), y, np.repeat(np.arange(100), 5))["p"], C.calibration_test(1 / (1 + np.exp(-z)), y)["p"]
    P = np.array([one(i) for i in range(400)]); s = (P < .05).mean(0); print("@ calibration, 5 identical rows per event: size clustered/naive", s); assert s[0] < .1 and s[1] > .25

def test_kelly_empirical_unproven():
    def one(i): r = RNG(i); e = np.repeat(r.random(25) < .6, 4); x = np.where(e, 2 / 3, -1.); return Z.kelly_empirical(x, np.repeat(np.arange(25), 4), reps=100)["cautious"] > 0
    s = np.mean([one(i) for i in range(500)]); print("@ cautious stake on zero edge", s); assert s < .06
    x = np.r_[np.ones(600), -np.ones(400)]; assert Z.kelly_empirical(x)["cautious"] > .1
