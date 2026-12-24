"""ANOVA, variance, win-rate, chi-square, permutation, correlation and joint F tests: against scipy/statsmodels, then false alarms and power"""
import numpy as np, pandas as pd, pytest, statsmodels.api as sm
from scipy import stats
from scipy.signal import lfilter
from statsmodels.stats.oneway import anova_oneway
import stat_tests as S, econ as E
RNG = lambda s=0: np.random.default_rng(s)
rate = lambda fn, reps: np.mean([fn(RNG(i)) < .05 for i in range(reps)])
ar = lambda r, n, p: lfilter([1], [1, -p], r.normal(size=n + 100))[100:]
def clustered(r, G, m): c = np.repeat(np.arange(G), m); return c, r.normal(size=G * m) + r.normal(size=G)[c]

def test_group_matches_references():
    r = RNG(1); g = np.repeat(["a", "b", "c"], [30, 12, 50]); x = r.normal(size=92) * np.repeat([1, 3, 2], [30, 12, 50]); p = [x[g == k] for k in "abc"]
    a = S.group_test(x, g); w = anova_oneway(p, use_var="unequal", welch_correction=True); assert np.isclose(a["F"], w.statistic) and np.isclose(a["p"], w.pvalue) and np.isclose(a["kruskal_p"], stats.kruskal(*p).pvalue)
    b = S.group_test(x[:42], g[:42]); t = stats.ttest_ind(p[0], p[1], equal_var=False); assert np.isclose(b["p"], t.pvalue) and np.isclose(b["pairs"]["p"][0], t.pvalue) and np.isclose(S.diff_test(p[0], p[1])["p"], t.pvalue)
    q = a["pairs"].iloc[0]; assert np.isclose(q["p"], min(stats.ttest_ind(p[i], p[j], equal_var=False).pvalue for i, j in [(0, 1), (0, 2), (1, 2)])) and (a["pairs"]["p_holm"] >= a["pairs"]["p"]).all()

def test_group_cluster_matches_diff_test():
    r = RNG(2); c = np.tile(np.arange(20), 10); g = r.integers(0, 2, 200); x = r.normal(size=200) + r.normal(size=20)[c]
    a, b = S.group_test(x, g, c), S.diff_test(x[g == 1], x[g == 0], c[g == 1], c[g == 0]); assert np.isclose(a["F"], b["t"] ** 2, rtol=.02) and a["method"] == "cluster-robust F" and b["ci"][0] < b["diff"] < b["ci"][1]
    with pytest.raises(ValueError): S.group_test(x, g, np.zeros(200))
    with pytest.raises(ValueError): S.group_test(x, g, c, serial=True)

def test_group_false_alarms_and_power():
    def nested(r): c, x = clustered(r, 32, 8); return S.group_test(x, c % 4, c)["p"]
    def crossed(r): c = np.repeat(np.arange(25), 10); g = np.tile(np.arange(5), 50); return S.group_test(r.normal(size=250) + r.normal(size=(25, 5))[c, g], g, c)["p"]
    def serial(r): return S.group_test(ar(r, 600, .5), (np.arange(600) > 400) * 1, serial=True)["p"]
    f = [rate(k, 400) for k in (nested, crossed, serial)]; w = rate(lambda r: S.group_test(r.normal(size=150) + .6 * (np.arange(150) > 99), np.arange(150) // 50)["p"], 200); print("@ ANOVA false alarms nested/crossed/serial, power", f, w); assert max(f) < .095 and w > .75

def test_volatility():
    r = RNG(3); x = r.standard_t(4, 200); g = np.repeat([0, 1], 100); v = S.volatility_test(x, g); lv = stats.levene(x[:100], x[100:], center="median"); assert np.isclose(v["F"], lv.statistic, rtol=.03) and np.allclose(v["groups"]["sd"], [x[:100].std(ddof=1), x[100:].std(ddof=1)])
    f = rate(lambda r: S.volatility_test(r.standard_t(3, 200), g)["p"], 400); w = rate(lambda r: S.volatility_test(r.standard_t(5, 200) * np.where(g, 2, 1), g)["p"], 200); print("@ volatility test false alarms, power", f, w); assert f < .08 and w > .85

def test_rate():
    a = S.rate_test((58, 100), (52, 100)); z = .06 / np.sqrt(.55 * .45 * 2 / 100); assert np.isclose(a["p"], 2 * stats.norm.sf(z), atol=1e-6) and a["ci"][0] < 0 < a["ci"][1] and np.isclose(a["diff"], .06)
    x, y = np.repeat([1, 0], [58, 42]), np.repeat([1, 0], [52, 48]); assert np.isclose(S.rate_test(x, y)["p"], a["p"]) and S.rate_test((0, 5), (0, 9))["p"] == 1
    def f(r): c, x = clustered(r, 40, 10); w, h = (x > 0) * 1, c < 20; return S.rate_test(w[h], w[~h], c[h], c[~h])["p"]
    for i in range(300): r = RNG(i); u = S.rate_test((r.binomial(8, .5), 8), (r.binomial(25, .5), 25)); assert 0 <= u["p"] <= 1            # small counts never crash
    k = rate(f, 400); print("@ clustered win-rate false alarms", k); assert k < .09
    with pytest.raises(ValueError): S.rate_test((5, 10), (5, 10), [1], [1])
    with pytest.raises(ValueError): S.rate_test((11, 10), (5, 10))

def test_table():
    r = RNG(4); a, b = r.integers(0, 3, 300), r.integers(0, 2, 300); t = S.table_test(a, b); c = stats.chi2_contingency(pd.crosstab(a, b), correction=False); assert np.isclose(t["chi2"], c.statistic) and np.isclose(t["p"], c.pvalue) and t["table"].to_numpy().sum() == 300
    small = S.table_test(list("aaaaabbbbb"), list("xxxxyyyyyx")); e = stats.fisher_exact([[4, 1], [1, 4]]).pvalue; assert small["method"] == "shuffled labels" and abs(small["p"] - e) < .02
    def f(r): c, x = clustered(r, 30, 8); return S.table_test(c % 2, x > 0, c, reps=300)["p"]
    k = rate(f, 300); print("@ clustered table false alarms", k); assert k < .09
    with pytest.raises(ValueError): S.table_test(a, b, np.arange(300) // 10)

def test_permutation():
    a, b = [1.2, 3.1, 2.2, 5.0], [0.1, 0.9, 1.1, 0.2]; p = S.permutation_test(a, b); t = lambda x, y: stats.ttest_ind(x, y, equal_var=False).statistic
    assert np.isclose(p["p"], stats.permutation_test((a, b), t, n_resamples=np.inf).pvalue) and np.isclose(p["t"], t(a, b)) and np.isclose(p["smallest_possible_p"], 2 / 70)
    f = rate(lambda r: S.permutation_test(r.normal(size=60), 3 * r.normal(size=20), reps=300)["p"], 300); w = rate(lambda r: S.permutation_test(r.normal(size=12) + 1.3, r.normal(size=12), reps=300)["p"], 150); print("@ permutation false alarms unequal variance, power", f, w); assert f < .09 and w > .7
    def g(r): c, x = clustered(r, 16, 8); h = c < 8; return S.permutation_test(x[h], x[~h], c[h], c[~h], reps=300)["p"]
    k = rate(g, 300); print("@ permutation clustered false alarms", k); assert k < .09
    with pytest.raises(ValueError): S.permutation_test([1, 2, 3], [1, 2, 3], [0, 1, 2], [2, 3, 4])

def test_correlation():
    r = RNG(5); x = r.normal(size=200); y = .4 * x + r.normal(size=200)
    for m in ("spearman", "pearson"):
        a = S.correlation_test(x, y, m); assert np.isclose(a["r"], getattr(stats, m + "r")(x, y).statistic) and a["p"] < 1e-4 and a["ci"][0] < a["r"] < a["ci"][1]
    cov = np.mean([(lambda q: q["ci"][0] < 6 / np.pi * np.arcsin(.3) < q["ci"][1])(S.correlation_test(*RNG(i).multivariate_normal([0, 0], [[1, .6], [.6, 1]], 100).T)) for i in range(400)])
    f = rate(lambda r: S.correlation_test(ar(r, 500, .7), ar(r, 500, .7), serial=True)["p"], 400); print("@ correlation interval coverage, serial false alarms", cov, f); assert .92 < cov < .975 and f < .09
    assert "levels" in S.correlation_test(r.normal(size=800).cumsum(), r.normal(size=800).cumsum())["warning"] and "serial" in S.correlation_test(ar(r, 500, .7), ar(r, 500, .7))["warning"]

def test_joint():
    r = RNG(6); X = pd.DataFrame(r.normal(size=(200, 3)), columns=list("abc")); y = X["a"] + r.normal(size=200) * (.3 + X["b"].abs()); y.iloc[3] = np.nan; ok = y.notna(); Z = sm.add_constant(X[ok]); R = np.eye(4)[2:]
    a, f = E.joint_test(y, X, ["b", "c"], se="hc3"), sm.OLS(y[ok], Z).fit(cov_type="HC3", use_t=True); assert np.isclose(a["F"], np.ravel(f.f_test(R).fvalue)[0]) and np.isclose(a["p"], f.f_test(R).pvalue)
    o = sm.OLS(y[ok], Z).fit(); assert np.isclose(a["classic_p"], o.f_test(R).pvalue) and np.isclose(E.joint_test(y, X, se="hc3")["classic_F"], o.fvalue) and np.isclose(E.joint_test(y, X, se="hc3")["r2_added"], o.rsquared)
    with pytest.raises(ValueError): E.joint_test(y, X.assign(d=X["a"] * 2), se="hc3")
    with pytest.raises(ValueError): E.joint_test(y, X, ["zz"])

def test_joint_false_alarms_and_collinear_power():
    def hac(r): X = pd.DataFrame({k: ar(r, 400, .6) for k in "abcd"}); return E.joint_test(X["a"] + ar(r, 400, .6), X, ["b", "c", "d"])["p"]
    def cl(r): c = np.repeat(np.arange(20), 10); X = pd.DataFrame(r.normal(size=(20, 3))[c] + r.normal(size=(200, 3))); return E.joint_test(r.normal(size=20)[c] + r.normal(size=200), X, se="cluster", clusters=c)["p"]
    def data(r): f = r.normal(size=300); return .2 * f + r.normal(size=300), pd.DataFrame({k: f + .2 * r.normal(size=300) for k in "abc"})
    f = rate(hac, 400), rate(cl, 300); w = rate(lambda r: E.joint_test(*data(r))["p"], 150), rate(lambda r: E.regress(*data(r), se="hc3")["table"]["p"].drop("const").min(), 150); print("@ joint F false alarms hac/cluster; power joint vs best single t", f, w); assert max(f) < .095 and w[0] > w[1] + .2
