"""New option tools against published values, independent integrals and simulation"""
import numpy as np, pandas as pd, pytest
from scipy import stats
from scipy.integrate import quad
import options as op, option_models as om, option_book as ob, tsa

def _crr(S, K, T, v, r, m):
    dt = T / m; u = np.exp(v * np.sqrt(dt)); p = (np.exp(r * dt) - 1 / u) / (u - 1 / u); x = S * u ** (2. * np.arange(m + 1) - m); w = np.maximum(K - x, 0)
    for _ in range(m): x = x[1:] / u; w = np.maximum(np.exp(-r * dt) * (p * w[1:] + (1 - p) * w[:-1]), K - x)
    return w[0]

def test_american_published():
    # Longstaff & Schwartz (2001) table 1, K=40, r=6%: exercise 50 times a year, so within a cent; and a plain 4000-step tree
    for S, v, T, x in ((36, .2, 1, 4.478), (36, .2, 2, 4.840), (40, .4, 1, 5.312), (40, .4, 2, 6.920), (44, .4, 2, 5.652), (44, .2, 1, 1.110)):
        a = om.american(S, 40, T, v, .06)["price"]; assert abs(a - x) < .012 and abs(a - (_crr(S, 40, T, v, .06, 4000) + _crr(S, 40, T, v, .06, 4001)) / 2) < .001, (S, v, T)

def test_american_limits_and_greeks():
    a = om.american(100, 95, .5, .3, .05, 0, "call"); b = op.black_scholes(100, 95, .5, .3, .05)
    assert abs(a["price"] - b["price"]) < 2e-3 and a["early_exercise_value"] < 2e-3 and not a["exercise_now"]
    for k in ("delta", "gamma", "theta"): assert abs(a[k] / b[k] - 1) < .01, k
    assert om.american(50, 100, 1, .2, .05)["exercise_now"]
    f = lambda s: om.american(s, 100, 1, .3, .04)["price"]; assert abs(om.american(95, 100, 1, .3, .04)["delta"] - (f(95.5) - f(94.5))) < 1e-3
    # big dividend just before expiry: exercise the call the moment before, i.e. a call expiring then
    d = om.american(110, 100, .5, .2, .03, 0, "call", [(.49, 8.0)]); assert d["early_exercise_value"] > 1 and d["price"] > 10
    v = om.american_implied_vol(om.american(95, 100, 1, .33, .04)["price"], 95, 100, 1, .04); assert abs(v - .33) < 2e-3
    assert np.isnan(om.american_implied_vol(5.0, 95, 100, 1, .04))

def test_american_dividend_against_grid():
    # independent: backward induction by quadrature on the stock without the dividend's present value
    S, K, T, v, r, D, t1 = 100, 95, .5, .25, .05, 5.0, .25
    s0 = S - D * np.exp(-r * t1); z, w = np.polynomial.hermite_e.hermegauss(120); w = w / w.sum()
    x = s0 * np.exp((r - v * v / 2) * t1 + v * np.sqrt(t1) * z)
    c = np.exp(-r * t1) * (w * np.maximum(op.black_scholes(x, K, T - t1, v, r)["price"], x + D - K)).sum()
    assert abs(om.american(S, K, T, v, r, 0, "call", [(t1, D)], steps=400)["price"] - c) < .02

def _bridge(S, H, T, v, r, q, pay):
    """integral over the final price, times the exact chance the bridge misses H"""
    nu = r - q - v * v / 2; h = np.log(H / S)
    def f(x):
        if (x - h) * (0 - h) <= 0: return 0.0
        return pay(S * np.exp(x)) * (1 - np.exp(-2 * h * (h - x) / (v * v * T))) * stats.norm.pdf(x, nu * T, v * np.sqrt(T))
    a, b = nu * T - 9 * v * np.sqrt(T), nu * T + 9 * v * np.sqrt(T); a, b = (max(a, h), b) if H < S else (a, min(b, h))
    return np.exp(-r * T) * quad(f, a, b, limit=400, points=[p for p in (0.0,) if a < p < b])[0]

def test_barrier_every_case():
    for kind in ("call", "put"):
        for K in (85, 100, 118):
            for H in (90, 112):
                pay = (lambda s: max(s - K, 0)) if kind == "call" else (lambda s: max(K - s, 0))
                x = om.barrier(100, K, H, .5, .3, .05, .02, kind); assert abs(x - _bridge(100, H, .5, .3, .05, .02, pay)) < 2e-4, (kind, K, H)
                assert abs(x + om.barrier(100, K, H, .5, .3, .05, .02, kind, "in") - op.black_scholes(100, K, .5, .3, .05, .02, kind)["price"]) < 1e-9

def test_touch():
    for H in (90, 115):
        t = om.touch(100, H, .5, .3, .05, .02, "end"); assert abs(t["no_touch"] - _bridge(100, H, .5, .3, .05, .02, lambda s: 1.0)) < 1e-6
        g = np.linspace(0, .5, 4001)[1:]; P = np.r_[0, [om.touch(100, H, a, .3, .05, .02)["probability"] for a in g]]
        assert abs((np.exp(-.05 * (g - g[0] / 2)) * np.diff(P)).sum() - om.touch(100, H, .5, .3, .05, .02)["price"]) < 1e-5
    p = om.touch(100, 105, 1 / 365, .6, monitor_dt=1 / 365 / 24)["probability"]
    m = om.monte_carlo(lambda x: (x.max(1) >= 105) * 1.0, 100, 1 / 365, .6, 24, paths=200000); assert abs(p - m["price"]) < 4 * m["se"] + .002

def test_stay_inside():
    x = om.stay_inside(100, 90, 112, .25, .3, .04, .01)["probability"]; nu = .03 - .045; lo, hi = np.log(.9), np.log(1.12); L = hi - lo; a = nu / .09   # sine series
    s = 0
    for k in range(1, 60):
        w = k * np.pi / L; I = quad(lambda y: np.exp(a * y) * np.sin(w * (y - lo)), lo, hi, limit=200)[0]; s += 2 / L * np.sin(-w * lo) * I * np.exp(-(w * w * .09 / 2 + nu * nu / .18) * .25)
    assert abs(x - s) < 1e-7
    assert abs(om.stay_inside(100, 1, 112, .25, .3, .04, .01)["probability"] - (1 - om.touch(100, 112, .25, .3, .04, .01)["probability"])) < 1e-9
    assert om.stay_inside(100, 101, 112, .25, .3)["probability"] == 0

def test_digital():
    d = om.digital(100, 105, .3, .4, .03); f = lambda **k: om.digital(**{**dict(S=100, K=105, T=.3, sigma=.4, r=.03), **k})
    assert abs(d["price"] + om.digital(100, 105, .3, .4, .03, 0, "put")["price"] - np.exp(-.009)) < 1e-12
    assert abs(d["delta"] - (f(S=100.01)["price"] - f(S=99.99)["price"]) / .02) < 1e-7 and abs(d["gamma"] - (f(S=100.01)["delta"] - f(S=99.99)["delta"]) / .02) < 1e-7 and abs(d["vega"] - (f(sigma=.4001)["price"] - f(sigma=.3999)["price"]) / 2e-4) < 1e-6
    K = np.array([70, 80, 90, 100, 110, 120, 130.]); sm = op.fit_smile(K, .5 - .3 * np.log(K / 100) + .4 * np.log(K / 100) ** 2, 100, .25)
    sl = float(sm["vol"](110.01) - sm["vol"](109.99)) / .02; assert abs(om.digital(100, 110, .25, float(sm["vol"](110)), dvol_dK=sl)["price"] - op.prob_above(sm, 110)) < 1e-5

def test_heston_published():
    h = dict(v0=.0175, kappa=1.5768, theta=.0398, xi=.5751, rho=-.5711)                    # Fang & Oosterlee (2008)
    assert abs(om.model_price(100, 100, 1, h) - 5.785155450) < 1e-6 and abs(om.model_price(100, 100, 10, h) - 22.318945791) < 1e-6

def test_model_limits():
    from math import exp, factorial, log
    p = dict(sigma=.3, jump_rate=2.0, jump_mean=-.1, jump_sd=.15); k = exp(-.1 + .15 ** 2 / 2) - 1
    for T in (3 / 365, .5):                                                                 # Merton's own series
        for K in (80, 100, 125):
            s = 0
            for j in range(60):
                l = 2 * (1 + k) * T; vj = np.sqrt(.09 + j * .15 ** 2 / T); rj = .05 - .02 - 2 * k + j * log(1 + k) / T
                s += exp(-l) * l ** j / factorial(j) * float(op.black_scholes(100, K, T, vj, rj, 0)["price"]) * exp(-.02 * T)
            assert abs(om.model_price(100, K, T, p, .05, .02) - s) < 1e-5, (T, K)
    K = np.array([70, 100, 140.]); assert np.allclose(om.model_price(100, K, .1, {"sigma": .6}, .03, .01), op.black_scholes(100, K, .1, .6, .03, .01)["price"], atol=1e-7)
    assert np.allclose(om.model_price(100, K, .1, dict(v0=.36, kappa=2, theta=.36, xi=.02, rho=0), kind="put"), op.black_scholes(100, K, .1, .6, kind="put")["price"], atol=2e-3)

@pytest.mark.parametrize("model,p", [("heston", dict(v0=.3, kappa=3., theta=.4, xi=1.2, rho=-.5)), ("merton", dict(sigma=.5, jump_rate=3., jump_mean=-.08, jump_sd=.12))])
def test_calibration(model, p):
    K = np.tile([75, 85, 95, 100, 105, 115, 130.], 3); T = np.repeat([.08, .25, .75], 7)
    V = [op.implied_vol(om.model_price(100, k, t, p), 100, k, t) for k, t in zip(K, T)]
    c = om.calibrate_model(K, T, V, 100, model); print("@", model, c); assert c["rmse_vol"] < 2e-3
    for x in ("v0", "rho", "sigma"):
        if x in p: assert abs(c["params"][x] - p[x]) < .05
    with pytest.raises(ValueError): om.calibrate_model(K[:5], T[:5], V[:5], 100, model)

def test_monte_carlo():
    m = om.monte_carlo(lambda x: np.maximum(x[:, -1] - 105, 0), 100, .5, .4, 10, .03, .01); assert abs(m["price"] - op.black_scholes(100, 105, .5, .4, .03, .01)["price"]) < 4 * m["se"]
    n, v, T, r = 12, .4, 1.0, .05                                                            # geometric Asian, closed form
    s2 = v * v * T * (n + 1) * (2 * n + 1) / (6 * n * n); mu = (r - v * v / 2) * T * (n + 1) / (2 * n); d2 = mu / np.sqrt(s2); x = np.exp(-r * T) * 100 * (np.exp(mu + s2 / 2) * stats.norm.cdf(d2 + np.sqrt(s2)) - stats.norm.cdf(d2))
    m = om.monte_carlo(lambda p: np.maximum(np.exp(np.log(p[:, 1:]).mean(1)) - 100, 0), 100, T, v, n, r); assert abs(m["price"] - x) < 4 * m["se"] and m["se"] < .05

def test_surface():
    K = np.array([60, 75, 90, 100, 110, 125, 150.]); mk = lambda T, a: op.fit_smile(K, a - .2 * np.log(K / 100) + .3 * np.log(K / 100) ** 2, 100, T)
    a, b = mk(.1, .6), mk(.4, .5); assert op.calendar_check([b, a])["clean"] and not op.calendar_check([a, mk(.12, .4)])["clean"]
    m = op.smile_at([a, b], .1); assert abs(m["vol"](90) - a["vol"](90)) < 1e-9
    m = op.smile_at([a, b], .25); assert abs(m["vol"](100) ** 2 * .25 - (a["vol"](100) ** 2 * .1 + b["vol"](100) ** 2 * .4) / 2) < 1e-9 and 0 < op.prob_above(m, 110) < op.prob_above(m, 90) < 1
    with pytest.raises(ValueError): op.smile_at([a, b], .5)
    assert abs(op.forward_vol(.1, .6, .4, .5) ** 2 * .3 + .036 - .1) < 1e-12 and np.isnan(op.forward_vol(.1, .9, .12, .5))
    T = 10 / 365; e = op.event_move(T, np.sqrt((.4 ** 2 * 9 / 365 + .08 ** 2) / T), .4); assert abs(e["sd"] - .08) < 1e-12 and abs(e["expected_abs_move"] - .0638) < 1e-3
    # sticky moneyness = bump the forward and let the smile travel
    f = lambda F: float(op.black_scholes(F, 90, .1, a["vol"](90 * 100 / F))["price"]); assert abs(op.smile_delta(a, 90) - (f(100.01) - f(99.99)) / .02) < 1e-5 and op.smile_delta(a, 90) > op.smile_delta(a, 90, rule="sticky_strike")

def test_coin_settled():
    c = op.coin_settled(60000, 65000, .1, .6); f = lambda s: float(op.black_scholes(s, 65000, .1, .6)["price"])
    assert abs(c["price_coin"] * 60000 - c["price_usd"]) < 1e-9
    # value counted in coins: dV_coin/dS * S = delta_coin coins of exposure
    assert abs((f(60006) / 60006 - f(59994) / 59994) / 12 * 60000 - c["delta_coin"]) < 1e-6

L = lambda k, q, K, p, T=.1, v=.5: dict(kind=k, qty=q, K=K, price=p, T=T, vol=v)
def test_strategy():
    ic = [L("put", 1, 80, 1), L("put", -1, 90, 3), L("call", -1, 110, 3), L("call", 1, 120, 1)]
    r = ob.strategy(ic, 100, .5); assert r["cost"] == -4 and r["max_profit"] == 4 and r["max_loss"] == -6 and r["breakevens"] == [86, 114]
    rng = np.random.default_rng(1); x = 100 * np.exp(-.0125 + .5 * np.sqrt(.1) * rng.standard_normal(400000)); y = ob._payoff(ic, x)
    assert abs(r["prob_profit"] - (y > 0).mean()) < .004 and abs(r["expected_pnl"] - y.mean()) < .03
    s = ob.strategy([L("call", -1, 100, 5)]); assert s["max_loss"] == -np.inf and s["max_profit"] == 5 and s["breakevens"] == [105] and "prob_profit" not in s
    s = ob.strategy([dict(kind="spot", qty=1, price=100), L("call", -1, 110, 2)], 100, .5, fees=.5); assert s["max_profit"] == 11.5 and s["max_loss"] == -98.5 and s["breakevens"] == [98.5]
    s = ob.strategy([L("call", 1, 100, 4), L("put", 1, 100, 4)], 100, .5, p_above=lambda K: .5); assert s["max_profit"] == np.inf and s["breakevens"] == [92, 108]
    v = float(op.black_scholes(100, 100, .1, .5)["price"]); assert abs(ob.strategy([L("call", 1, 100, v)], 100, .5)["expected_pnl"]) < 1e-9     # fair price, right vol: zero
    with pytest.raises(ValueError): ob.strategy([L("call", 1, 100, 4), L("call", -1, 100, 5, .3)])

def test_book():
    b = [L("put", -10, 90, 2), dict(kind="spot", qty=-3, price=100)]; g = ob.scenarios(b, 100); assert abs(g.loc[0, 0]) < 1e-12 and g.loc[-.3, .3] < g.loc[-.3, 0] < 0
    t = ob.book_greeks(b, 100)["total"]; x = op.black_scholes(100, 90, .1, .5, kind="put"); assert abs(t["delta"] - (-10 * x["delta"] - 3)) < 1e-12 and abs(t["vega_point"] + .1 * x["vega"]) < 1e-12 and t["theta_day"] > 0
    assert abs(ob.scenarios(b, 100, moves=(.001,), vol_moves=(0,)).iloc[0, 0] - .1 * t["delta"] - .01 * t["gamma_1pct_pnl"]) < 1e-3
    e = ob.explain_pnl(L("call", 5, 100, 0), 100, 102, .5, .52, 1); assert abs(sum(v for k, v in e.items() if k != "total") - e["total"]) < 1e-10 and abs(e["unexplained"]) < .01 * abs(e["total"])

def test_vol_premium_and_cone():
    rng = np.random.default_rng(3); p, big = [], []
    for i in range(1200):
        r = pd.Series(rng.standard_normal(1500) * .5 / np.sqrt(365)); p.append(ob.vol_premium(pd.Series(.5, r.index), r, 21, 365)["p"] < .05); big.append(ob.vol_premium(pd.Series(.6, r.index), r, 21, 365)["p"] < .05)
    print("@ vol premium false alarms", np.mean(p), "power", np.mean(big)); assert .025 < np.mean(p) < .075 and np.mean(big) > .95
    iv = pd.Series(.5, r.index); q = r.copy(); q.iloc[1400] = -.5; a, b = ob.vol_premium(iv, r, 21, 365), ob.vol_premium(iv, q, 21, 365); assert b["worst"] < a["worst"] - 3
    c = ob.vol_cone(r, 365); assert (c["p10"] < c["median"]).all() and abs(c.loc[63, "median"] - .5) < .04 and c.loc[5, "max"] - c.loc[5, "min"] > c.loc[126, "max"] - c.loc[126, "min"]

def test_garch_walk_forward():
    rng = np.random.default_rng(5); n = 2500; x, h = np.zeros(n), 1.0; H = np.zeros(n)
    for t in range(n): H[t] = h; x[t] = np.sqrt(h) * rng.standard_normal(); h = .05 + .12 * x[t] ** 2 + .83 * h
    r = pd.Series(x / 100); f = tsa.garch_forecasts(r, 365, min_train=1000, dist="normal"); true = np.sqrt(H * 365) / 100
    assert f.iloc[:1000].isna().all() and f.iloc[1000:].notna().all() and np.corrcoef(f.iloc[1000:], true[1000:])[0, 1] > .97 and abs(f.iloc[1000:].mean() / true[1000:].mean() - 1) < .05
    q = r.copy(); q.iloc[1500:] = .2; g = tsa.garch_forecasts(q, 365, min_train=1000, dist="normal"); assert np.allclose(f.iloc[:1501], g.iloc[:1501], equal_nan=True)          # tomorrow cannot change today
    c = tsa.compare_vol_forecasts(r ** 2 * 365, f ** 2, r.expanding().var().shift() * 365); assert c["qlike_diff"] < 0 and c["p"] < .01
    # same number as garch() when made at the same moment, also over 10 periods
    for hz in (1, 10): assert abs(tsa.garch_forecasts(r.iloc[:1001], 365, hz, True, min_train=1000).iloc[-1] - tsa.garch(r.iloc[:1000], 365, hz, True)["forecast_vol_ann"]) < 1e-4

def test_garch_says_when_there_is_no_long_run():
    rng = np.random.default_rng(2); lv = np.cumsum(rng.standard_normal(2500) * .06); w = tsa.garch(pd.Series(np.exp(lv - lv.mean()) * rng.standard_normal(2500) / 100), 365, 30)
    assert w["no_long_run"] and np.isnan(w["long_run_vol_ann"]) and w["shock_half_life"] > 250
    assert not tsa.garch(pd.Series(rng.standard_normal(2500) / 100 * np.exp(.3 * np.sin(np.arange(2500) / 9))), 365)["no_long_run"]
