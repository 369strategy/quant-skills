"""Known answers + simulations for tsa.py"""
import numpy as np, pandas as pd, pytest
from scipy.signal import lfilter
from concurrent.futures import ProcessPoolExecutor
import tsa as A
RNG = lambda s=0: np.random.default_rng(s)
def ar(i, phi, T, burn=500): return lfilter([1], [1, -phi], RNG(i).normal(size=T + burn))[burn:]

def _hl(a):                                                      # one simulated half-life estimate, run in worker processes
    i, phi, T, noise, off = a
    x = RNG(i).normal(size=T).cumsum() if phi == 1 else ar(i, phi, T, 2000)
    return A.half_life(x + (RNG(i + off).normal(0, noise, T) if noise else 0), seed=i)
def many(phi, T, reps, noise=0, off=1000):
    with ProcessPoolExecutor(4) as ex: return list(ex.map(_hl, [(i, phi, T, noise, off) for i in range(reps)], chunksize=5))

def test_stationarity():
    v = [A.stationarity(ar(i, .9, 1000))["verdict"] for i in range(40)]
    w = [A.stationarity(RNG(i).normal(size=1000).cumsum())["verdict"] for i in range(40)]
    assert v.count("stationary") > 30 and w.count("unit root") > 32

def test_cointegration_size_and_power():
    def p(i, co):
        r = RNG(i); x = r.normal(size=500).cumsum()
        y = 1.5 * x + ar(i + 9999, .8, 500) if co else r.normal(size=500).cumsum()
        return A.cointegration(pd.Series(y), pd.Series(x, name="x"))
    fp = np.mean([p(i, 0)["p"] < .05 for i in range(300)]); c = [p(i, 1) for i in range(60)]
    b = np.mean([k["beta"]["x"] for k in c])
    print("@ EG size, power, beta", fp, np.mean([k["p"] < .05 for k in c]), b)
    assert .02 < fp < .09 and np.mean([k["p"] < .05 for k in c]) > .9 and abs(b - 1.5) < .02

def test_pairs_scan():
    X = pd.DataFrame(RNG(4).normal(size=(500, 8)).cumsum(0), columns=list("abcdefgh")); X["h"] = X["a"] + ar(1, .7, 500)
    s = A.pairs_scan(X); assert len(s) == 28 and s["significant"].sum() == 1 and set(s.loc[0, ["y", "x"]]) == {"a", "h"}

def test_johansen():
    x = RNG(5).normal(size=(1000, 2)).cumsum(0); d = pd.DataFrame({"a": x[:, 0], "b": x[:, 1], "c": x[:, 0] + x[:, 1] + ar(2, .5, 1000)})
    j = A.johansen(d); v = j["first_vector"]
    assert j["rank"] == 1 and abs(v["b"] - 1) < .05 and abs(v["c"] + 1) < .05

@pytest.mark.parametrize("phi,T", [(.97, 400), (.9, 400), (.6, 400), (.995, 5000)])
def test_half_life_unbiased_and_covers(phi, T):
    true = -np.log(2) / np.log(phi); reps = 200
    h = many(phi, T, reps)
    med, ols = np.median([k["phi"] for k in h]), np.median([k["phi_ols"] for k in h])
    cov = np.mean([k["ci"][0] <= true <= k["ci"][1] for k in h])
    print("@ half-life", phi, T, "phi unbiased/ols", med, ols, "90% CI coverage", cov)
    assert abs(med - phi) < max(.004, .02 * (1 - phi ** 2)) and .84 < cov < .96

def test_half_life_random_walk():
    rw = many(1, 500, 200)
    inf = np.mean([np.isinf(k["ci"][1]) for k in rw])
    print("@ random walk: OLS half-life", np.median([k["half_life_ols"] for k in rw]), "CI reaches inf", inf)
    assert inf > .9

def test_half_life_noise():
    n = many(.98, 5000, 30, 3)
    c = many(.98, 5000, 100)
    d = np.array([k["half_life_denoised"] for k in n if k["noisy"]])
    cov = np.mean([k["ci_denoised"][0] <= 34.3 <= k["ci_denoised"][1] for k in n if k["noisy"]])
    print("@ noise: flagged", len(d), "/30, false flags", sum(k["noisy"] for k in c), "/100, raw", np.median([k["half_life"] for k in n]),
          "denoised", np.quantile(d, [0, .5, 1]), "coverage", cov)
    assert len(d) >= 29 and sum(k["noisy"] for k in c) <= 5
    assert abs(np.median(d) - 34.3) < 4 and d.min() > 15 and d.max() < 70 and cov > .75

def test_variance_ratio():
    fp = np.mean([(A.variance_ratio(RNG(i).normal(size=1000).cumsum())["p_joint"].iloc[0]) < .05 for i in range(500)])
    print("@ VR size", fp); assert fp < .07 and A.variance_ratio(ar(1, .5, 1000)).loc[2, "vr"] < .9

def test_zscore_no_future():
    x = pd.Series(RNG().normal(size=100)); assert np.isclose(A.zscore(x, 20)[50], A.zscore(x[:51], 20)[50])

def test_ohlc_vol():
    r = RNG(7); s = .02; path = np.cumsum(r.normal(0, s / np.sqrt(2000), (1500, 2000)), 1); gap = r.normal(0, .01, 1500)
    base = np.r_[0, (path[:, -1] + gap).cumsum()[:-1]] + gap
    o = base; p = base[:, None] + path
    df = np.exp(pd.DataFrame({"open": o, "high": np.maximum(p.max(1), o), "low": np.minimum(p.min(1), o), "close": p[:, -1]}))
    yz = A.ohlc_vol(df, 1, 60).mean(); rs = A.ohlc_vol(df, 1, 60, "rogers_satchell").mean(); pk = A.ohlc_vol(df, 1, 60, "parkinson").mean()
    print("@ ohlc", yz, rs, pk)
    assert abs(yz / np.hypot(.02, .01) - 1) < .04 and abs(rs / .02 - 1) < .05 and abs(pk / .02 - 1) < .04

def test_garch_recovers():
    r = RNG(8); v = np.empty(6000); x = np.empty(6000); v[0] = 1
    for t in range(6000):
        if t: v[t] = .05 + .1 * x[t - 1] ** 2 + .85 * v[t - 1]
        x[t] = np.sqrt(v[t]) * r.normal()
    g = A.garch(pd.Series(x / 100), 252)
    print(g["persistence"], g["long_run_vol_ann"], g["leftover_arch_p"])
    assert abs(g["persistence"] - .95) < .025 and abs(g["long_run_vol_ann"] / (.01 * np.sqrt(252)) - 1) < .12 and g["converged"]
    nextv = .05 + .1 * x[-1] ** 2 + .85 * v[-1]
    assert abs(g["forecast_vol_ann"] / (np.sqrt(nextv * 252) / 100) - 1) < .08

def test_ewma_is_forecast():
    x = pd.Series(RNG().normal(0, .01, 300)); y = x.copy(); y.iloc[-1] = 5
    assert A.ewma_vol(x, 20, 365).iloc[-1] == A.ewma_vol(y, 20, 365).iloc[-1]

def test_vol_compare():
    def p(i, k):
        r = RNG(i); v = np.exp(lfilter([1], [1, -.95], r.normal(0, .2, 1000))); rv = v * r.normal(size=1000) ** 2
        return A.compare_vol_forecasts(rv, v * np.exp(r.normal(0, .2, 1000)), v * np.exp(r.normal(0, k, 1000)))
    fp = np.mean([p(i, .2)["p"] < .05 for i in range(500)]); a = p(1, 1.0)
    print("@ DM size", fp); assert fp < .08 and a["p"] < .05 and a["qlike_diff"] < 0

def test_level_shift():
    fp0 = np.mean([A.level_shift(RNG(i).normal(size=500))["p"] < .05 for i in range(1000)])
    fp5 = np.mean([A.level_shift(ar(i, .5, 500))["p"] < .05 for i in range(1000)])
    pw = np.mean([A.level_shift(ar(i, .5, 500) + 1.5 * (np.arange(500) >= 300))["p"] < .05 for i in range(300)])
    x = pd.Series(ar(1, .5, 500)); x[300:] += 2; a = A.level_shift(x)
    v = pd.Series(RNG(2).normal(size=600)); v[400:] *= 2; b = A.level_shift(v, "variance")
    print("@ level shift size iid/ar.5, power", fp0, fp5, pw, a, b)
    assert fp0 < .07 and fp5 < .08 and pw > .8 and a["p"] < .01 and abs(a["date"] - 300) < 15 and b["p"] < .01 and abs(b["date"] - 400) < 30

def test_regimes_no_lookahead():
    r = RNG(9); hi = np.repeat([0, 1, 0, 1], 200); x = pd.Series(r.normal(size=800) * np.where(hi, .03, .008))
    p = A.regime_probabilities(x, 100, 400)
    q = A.regime_probabilities(x.iloc[:700], 100, 400)
    assert np.allclose(p[400:700], q[400:700], atol=1e-6)
    assert p[620:].mean() > .85 and p[420:600].mean() < .15 and p[:400].isna().all()
