"""Known answers + simulations for factor_risk.py"""
import numpy as np, pandas as pd, pytest
from scipy import stats
from scipy.signal import lfilter
import factor_risk as F
RNG = lambda s=0: np.random.default_rng(s)

def panel(i, ic, T=300, N=40, h=1):
    r = RNG(i); s = pd.DataFrame(r.normal(size=(T, N)))
    return s, pd.DataFrame(ic * s.to_numpy() + np.sqrt(1 - ic ** 2) * r.normal(size=(T, N))) * .02

def test_forward_returns():
    p = pd.DataFrame({"a": [1., 2, 4, 8, 8]})
    assert F.forward_returns(p, 1, 1)["a"].tolist()[:3] == [1, 1, 0] and F.forward_returns(p, 2, 0)["a"][0] == 3

def test_ic():
    s, f = panel(1, .1, 2000); a = F.information_coefficient(s, f)
    assert abs(a["mean_ic"] - 6 / np.pi * np.arcsin(.05)) < .01 and a["p"] < .001
    s.iloc[:, :5] = np.nan; assert F.information_coefficient(s, f)["n_dates"] == 2000

def test_ic_size_overlapping():
    """slow signal + 10-day overlapping returns, no predictability: the case that fools naive t-tests"""
    def one(i):
        r = RNG(i); T, N = 600, 20
        s = pd.DataFrame(lfilter([1], [1, -.98], r.normal(size=(T + 200, N)), axis=0)[200:])
        p = pd.DataFrame(np.exp(r.normal(0, .02, (T, N)).cumsum(0)))
        x = F.information_coefficient(s, F.forward_returns(p, 10), 10)["series"]
        return F._hac_mean(x, 10)[2], stats.ttest_1samp(x, 0).pvalue
    p = np.array([one(i) for i in range(400)]); fp, nv = (p < .05).mean(0)
    print("@ overlapping IC size robust/naive", fp, nv); assert fp < .1 and nv > .3

def test_quantiles():
    s, f = panel(2, .1, 1000); q = F.quantile_returns(s, f)
    assert np.isclose(q["monotonicity"], 1) and q["p"] < .001 and len(q["by_quantile"]) == 5
    f.iloc[:, :3] = np.nan; s2 = s.copy(); s2.iloc[:, :3] = 99      # untradeable names must not occupy the top bucket
    assert F.quantile_returns(s2, f)["by_quantile"].notna().all()

def test_neutralize():
    r = RNG(3); b = pd.DataFrame(r.normal(size=(50, 30))); s = 2 * b + pd.DataFrame(r.normal(size=(50, 30)))
    n = F.neutralize(s, b); assert abs(n.corrwith(b, axis=1)).max() < 1e-10

def test_fama_macbeth():
    a, f = panel(4, .15, 500); b, _ = panel(5, 0, 500); c = a + .5 * pd.DataFrame(RNG(6).normal(size=(500, 40)))
    r = F.fama_macbeth(f, {"real": a, "noise": b, "copy": c})
    assert r.loc["real", "p"] < .001 and r.loc["noise", "p"] > .01 and r.loc["copy", "p"] > .01 and abs(r.loc["real", "slope"] / .003 - 1) < .3

def test_alpha_beta():
    def one(i, alpha=0):
        r = RNG(i); T = 750; m = r.standard_t(4, T) * .01
        e = lfilter([1], [1, -.2], r.normal(size=T)) * .01 * (1 + 40 * np.abs(m))   # autocorrelated, heteroskedastic
        return F.alpha_beta(pd.Series(alpha + .8 * m + e), pd.Series(m, name="mkt"), 252)
    x = [one(i) for i in range(1500)]; fp = np.mean([a["alpha_p"] < .05 for a in x])
    cov = np.mean([abs(a["betas"].loc["mkt", "beta"] - .8) / abs(a["betas"].loc["mkt", "beta"] / a["betas"].loc["mkt", "t"]) < 1.97 for a in x])
    print("@ alpha size, beta coverage", fp, cov); assert .03 < fp < .075 and cov > .9
    assert abs(np.mean([one(i, .001)["alpha_ann"] for i in range(200)]) - .252) < .02

def test_lagged_beta():
    r = RNG(7); h = r.normal(size=(20000, 2)); m = h.sum(1); a = 1.5 * (h[:, 0] + np.r_[0, h[:-1, 1]])   # asset closes half a day early
    b = F.lagged_beta(a, m); assert abs(b["beta"] - 1.5) < .05 and abs(b["same_day"] - .75) < .05

def test_shrunk_betas():
    r = RNG(8); m = r.normal(0, .01, 120); t = r.normal(1, .2, 60); R = pd.DataFrame(m[:, None] * t + r.normal(0, .04, (120, 60)))
    d = F.shrunk_betas(R, m); assert ((d["shrunk"] - t) ** 2).mean() < .5 * ((d["raw"] - t) ** 2).mean()

def test_covariance():
    r = RNG(9); X = pd.DataFrame(r.normal(0, .01, (100, 80)))
    lw, true = F.covariance(X, 252), np.eye(80) * .0252
    assert np.linalg.norm(lw - true) < .3 * np.linalg.norm(X.cov() * 252 - true)
    e = F.covariance(X.iloc[:, :3], 252, "ewma"); assert np.linalg.eigvalsh(e).min() > 0
    Y = X.copy(); Y.iloc[:60, 0] = np.nan
    with pytest.raises(ValueError): F.covariance(Y, 252)

def test_weights():
    w = F.inverse_vol_weights({"a": .1, "b": .2, "c": .4, "d": .4}, 2, {"a": 1, "b": 1, "c": -1, "d": -1})
    assert np.isclose(w.sum(), 0) and np.isclose(w.abs().sum(), 2) and np.isclose(w["a"], 2 * w["b"])
    A = RNG(1).normal(size=(200, 5)); C = pd.DataFrame(A.T @ A / 200 * np.outer([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]))
    rp = F.risk_parity_weights(C); assert np.allclose(F.book_risk(rp, C)["risk_share"], .2, atol=1e-4) and np.isclose(rp.sum(), 1)
    bn = F.beta_neutral(w, {"a": .5, "b": 1, "c": 1.5, "d": 2})
    assert np.isclose(bn @ pd.Series({"a": .5, "b": 1, "c": 1.5, "d": 2}), 0) and np.isclose(bn.abs().sum(), 2)

def test_book_risk():
    C = pd.DataFrame(np.diag([.04, .04, .04, .04])); b = F.book_risk(pd.Series([.25] * 4), C)
    assert np.isclose(b["vol_ann"], .1) and np.isclose(b["risk_share"].sum(), 1)
    C = pd.DataFrame(np.diag([.04, .09, .16, .25])); w = pd.Series(1 / np.sqrt(np.diag(C)))
    assert np.isclose(F.book_risk(w, C)["effective_bets"], 4)

def test_var_es():
    x = RNG(10).standard_t(4, 50000) * .01; q = -stats.t.ppf(.01, 4) * .01
    es = stats.t.pdf(stats.t.ppf(.01, 4), 4) / .01 * (4 + stats.t.ppf(.01, 4) ** 2) / 3 * .01
    v = F.var_es(x); print(v, q, es)
    assert abs(v["var_evt"] / q - 1) < .05 and abs(v["es_evt"] / es - 1) < .08 and v["es_normal"] < es and .1 < v["shape"] < .35

def test_var_backtest():
    b = np.zeros(252, bool); b[RNG(0).choice(252, 20, False)] = True
    assert abs(F.var_backtest(b, .95)["kupiec_lr"] - 3.91) < .01          # Jorion: JP Morgan 1998, 20 breaches of 252
    c = np.zeros(1000, bool); c[100:110] = True; a = F.var_backtest(c)
    assert a["kupiec_p"] > .9 and a["clustering_p"] < 1e-6 and np.isfinite(F.var_backtest(np.zeros(250, bool))["kupiec_lr"])
