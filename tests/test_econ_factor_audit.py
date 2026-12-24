"""Known answers + simulations for econ.py, the Barra-style model, and the audit functions"""
import numpy as np, pandas as pd, pytest
from scipy import stats
from scipy.signal import lfilter
import econ as E, factor_risk as F, backtest_checks as B, stat_tests as S
RNG = lambda s=0: np.random.default_rng(s)

def test_diagnose():
    r = RNG(1); x = r.normal(size=800); D = lambda y, **k: E.diagnose(y, pd.DataFrame({"x": x}), **k)
    assert D(x + r.normal(size=800))["notes"] == ["no violation detected"] and any("hc3" in n for n in D(x + r.normal(size=800) * (.2 + np.abs(x)))["notes"])
    assert any("hac" in n for n in D(x + lfilter([1], [1, -.6], r.normal(size=800)))["notes"]) and any("functional form" in n for n in D(x + x ** 2 + r.normal(size=800))["notes"])
    w = E.diagnose(r.normal(size=800).cumsum(), pd.DataFrame({"x": r.normal(size=800).cumsum()})); assert any("SPURIOUS" in n for n in w["notes"])
    y = x + r.normal(0, .1, 800); y[5] += 50; assert D(y)["most_influential"]["row"] == 5 and max(E.diagnose(y, pd.DataFrame({"a": x, "b": x + r.normal(0, .01, 800)}))["vif"].values()) > 100

def test_regress():
    def one(i, se):
        r = RNG(i); x = lfilter([1], [1, -.5], r.normal(size=600))[100:]; y = lfilter([1], [1, -.5], r.normal(size=600))[100:]; return E.regress(y, pd.DataFrame({"x": x}), se)["table"].loc["x", "p"]
    a, b = (np.mean([one(i, s) < .05 for i in range(800)]) for s in ("hac", "hc3")); print("@ regression size on autocorrelated data hac/hc3", a, b); assert a < .09 and b > .1
    r = RNG(2); c = r.integers(0, 40, 400); y = pd.Series(r.normal(size=400)); y[3] = np.nan; assert E.regress(y, pd.DataFrame({"x": r.normal(size=400)}), "cluster", c)["n"] == 399

def _iv(i, pi, n=500, bad=0):
    r = RNG(i); u = r.normal(size=n); z = r.normal(size=(n, 2)); x = z @ [pi, pi] + .8 * u + .6 * r.normal(size=n); return 1 * x + u + bad * z[:, 1], x, z

def test_iv():
    f = [E.iv_2sls(*_iv(i, .5)) for i in range(400)]; est = np.median([a["coef"] for a in f]); cov = np.mean([a["ar_ci"][0] <= 1 <= a["ar_ci"][1] for a in f]); j = np.mean([a["overid_p"] < .05 for a in f])
    print("@ IV median, OLS, AR coverage, J size", est, np.median([a["ols_coef"] for a in f]), cov, j); assert abs(est - 1) < .02 and np.median([a["ols_coef"] for a in f]) > 1.4 and .92 < cov < .98 and j < .08 and f[0]["endogeneity_p"] < .01 and f[0]["first_stage_f"] > 50
    w = [E.iv_2sls(*_iv(i, .04)) for i in range(400)]; c = [a["ar_ci"][0] <= 1 <= a["ar_ci"][1] for a in w if np.isfinite(a["ar_ci"]).any() or np.isinf(a["ar_ci"]).any()]
    t = np.mean([abs(a["coef"] - 1) < 1.96 * a["se"] for a in w]); print("@ weak instrument: AR coverage, ordinary CI coverage", np.mean(c), t); assert np.mean(c) > .9 and np.median([a["first_stage_f"] for a in w]) < 5
    assert E.iv_2sls(*_iv(1, .5, 2000, bad=.5))["overid_p"] < .001

def test_did():
    def one(i, eff, trend=0):
        r = RNG(i); n, T = 40, 30; e = lfilter([1], [1, -.8], r.normal(size=(n, T + 50)), axis=1)[:, 50:]; tr = (np.arange(n) < 20).astype(int); post = np.arange(T) >= 15
        y = e + r.normal(size=(n, 1)) + r.normal(size=(1, T)) + eff * tr[:, None] * post + trend * tr[:, None] * np.arange(T); d = pd.DataFrame({"y": y.ravel(), "u": np.repeat(np.arange(n), T), "t": np.tile(np.arange(T), n), "tr": np.repeat(tr, T)}); return E.diff_in_diff(d, "y", "u", "t", "tr", 15)
    s = np.mean([one(i, 0)["p"] < .05 for i in range(300)]); a = one(1, 2); print("@ DiD size, effect", s, a["effect"]); assert s < .09 and abs(a["effect"] - 2) < 3 * a["se"] and a["p"] < .05 and one(2, 0, .3)["pretrend_p"] < .05

def test_event_study():
    def one(i, eff=0):
        r = RNG(i); idx = pd.date_range("2024", periods=400); m = r.normal(0, .02, 400); R = pd.DataFrame(m[:, None] * r.uniform(.5, 1.5, 30) + r.standard_t(4, (400, 30)) * .02, idx); ev = []
        for d in r.choice(np.arange(150, 390), 15, replace=False):       # same-day events share an unmodelled shock
            sh = r.normal(0, .03)
            for a in r.choice(30, 4, replace=False): R.iloc[d, a] += sh + eff; ev.append((a, idx[d]))
        return E.event_study(R, pd.Series(m, idx), ev, (0, 2))
    s = np.mean([one(i)["p"] < .05 for i in range(200)]); a = one(1, .05); print("@ event study size, effect", s, a["mean_car"]); assert s < .09 and abs(a["mean_car"] - .05) < .03 and a["p"] < .05 and abs(a["car_path"].loc[-1]) < .02

def test_granger():
    def one(i, b): r = RNG(i); x = r.normal(size=600); y = np.r_[0, b * x[:-1]] + r.normal(size=600) * (.5 + np.abs(x)); return E.granger(y, x, 3)["p"]
    s = np.mean([one(i, 0) < .05 for i in range(500)]); print("@ Granger size", s); assert s < .08 and one(1, .3) < .01

def _market(seed=1, T=400, N=150):
    r = RNG(seed); g = pd.Series(np.repeat(["A", "B", "C"], N // 3)); cap = pd.DataFrame(np.exp(r.normal(0, 1, N)) * np.ones((T, 1))); val = pd.DataFrame(r.normal(size=N) * np.ones((T, 1))); val = F.standardize_exposure(val, cap)
    f = {"market": r.normal(0, .01, T), "A": r.normal(0, .005, T), "B": r.normal(0, .005, T), "C": r.normal(0, .005, T), "value": r.normal(.0005, .003, T)}
    R = f["market"][:, None] + np.column_stack([f[k] for k in g]) + f["value"][:, None] * val.to_numpy() + r.normal(0, .015, (T, N)); return pd.DataFrame(R), {"value": val}, g, cap, f

def test_factor_model():
    R, st, g, cap, f = _market(); m = F.fit_factor_model(R, st, g, cap); fr = m["factor_returns"]; gc = cap.iloc[0].groupby(g).sum()
    assert np.corrcoef(fr["value"], f["value"][1:])[0, 1] > .85 and np.corrcoef(fr["A"] - fr["B"], (f["A"] - f["B"])[1:])[0, 1] > .85 and np.abs(fr[["A", "B", "C"]] @ gc / gc.sum()).max() < 1e-12
    w = pd.Series(RNG(2).normal(size=150)) / 100; X = F.exposure_matrix(m, st, 10); a = F.attribute_return(w, X, fr.loc[11], m["specific_returns"].loc[11]); assert np.isclose(a.sum(), w @ R.loc[11])
    raw = F.standardize_exposure(pd.DataFrame(RNG(3).normal(size=(3, 50))), pd.DataFrame(np.ones((3, 50)))); assert np.allclose(raw.mean(axis=1), 0) and np.allclose(raw.std(axis=1), 1)

def test_factor_risk_bias():
    z = {"opt": [], "rand": []}
    for s in range(4):
        R, st, g, cap, _ = _market(s, 900); m = F.fit_factor_model(R, st, g, cap); r = RNG(s); fr, sp = m["factor_returns"], m["specific_returns"]
        for t in range(300, 899, 3):
            C, D, X = F.factor_covariance(fr.loc[:t], 252), F.specific_variance(sp.loc[:t], 252), F.exposure_matrix(m, st, t)
            w = pd.Series(r.normal(size=150)) / 100; k = F.factor_risk(w, X, C, D); z["rand"].append((w @ R.loc[t + 1], k["vol_ann"] / np.sqrt(252)))
    b = F.bias_statistic(*np.array(z["rand"]).T); print("@ factor risk model bias (1 = right)", b); assert abs(b["bias"] - 1) < .1 and np.isclose(k["variance_share"].sum(), k["factor_share"])

def test_audit_prices():
    r = RNG(4); p = pd.DataFrame(100 * np.exp(np.cumsum(r.normal(0, .02, (300, 6)), 0)), pd.date_range("2024", periods=300), list("abcdef"))
    p.iloc[100, 1] *= 3; p.iloc[150:, 2] /= 10; p.iloc[50:70, 3] = p.iloc[50, 3]; p.iloc[20:25, 4] = np.nan; a = B.audit_prices(p); print("@ audit\n", a)
    assert dict(zip(a["asset"], a["issue"])) == {"b": "spike and reverse", "c": "split-like jump", "d": "frozen price", "e": "holes inside history"}

def test_audit_universe():
    i = pd.date_range("2020", "2023-12-31"); p = pd.DataFrame(1., i, list("abc")); m = pd.DataFrame({"asset": list("abcxy"), "start": ["2019-01-01"] * 5, "end": [None, None, "2022-06-30", "2021-03-01", "2021-09-01"]})
    a = B.audit_universe(m, p); assert np.isclose(a["coverage_of_leavers"], 1 / 3) and a["missing"] == ["x", "y"] and "bias remains" in a["verdict"] and "no leavers" in B.audit_universe(m[:2], p)["verdict"]
    b = B.missing_return_bounds([.1, .1], [10, 10], [0, 10]); assert np.isclose(b[-1.0], 1.1 * .55 - 1) and np.isclose(b[0.0], 1.1 * 1.05 - 1)

def test_audit_assumptions():
    r = RNG(5); sh = np.repeat(r.normal(.3, 1, 12), 10); t = np.repeat(np.arange(12) * 100, 10) + np.tile(np.arange(10), 12); a = S.audit_assumptions(sh + r.normal(0, .3, 120), t, 5, claimed_p=1e-4); print("@ audit", a["findings"], a["naive_p"], a["robust_p"])
    assert "12 separate events" in a["findings"][0] and "p_signflip" in a["recommended"] and a["naive_p"] < .05 < a["robust_p"]
    assert S.audit_assumptions(r.normal(size=300))["findings"] == ["no violation detected"] and "serial" in S.audit_assumptions(lfilter([1], [1, -.5], r.normal(size=500)))["recommended"]

def test_false_positive_rate():
    r = RNG(6); c = np.repeat(np.arange(30), 6); x = r.normal(size=30)[c] + r.normal(size=180); tt = lambda s, *_: stats.ttest_1samp(s, 0).pvalue
    a, b = S.false_positive_rate(tt, x, c), S.false_positive_rate(lambda s, k: S.mean_test(s, clusters=k, n_flip=1)["p"], x, c); y = lfilter([1], [1, -.7], r.normal(size=600)); d = S.false_positive_rate(tt, y); e = S.false_positive_rate(lambda s: S.mean_test(s, serial=True)["p"], y)
    print("@ measured false positives: t-test/cluster, t-test/serial", a["false_positive_rate"], b["false_positive_rate"], d["false_positive_rate"], e["false_positive_rate"]); assert not a["fit_for_purpose"] and b["fit_for_purpose"] and not d["fit_for_purpose"] and e["false_positive_rate"] < .1
