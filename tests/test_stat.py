"""Known answers + simulated false-positive rates and power for stat_tests.py"""
import inspect
import numpy as np, pandas as pd, pytest
from scipy import stats
from scipy.signal import lfilter
import stat_tests as S

RNG = lambda s=0: np.random.default_rng(s)

def rate(fn, reps):  # share of p < 5%
    return np.mean([fn(i) < 0.05 for i in range(reps)])

def test_helper_copies_identical():
    import tsa, factor_risk
    assert inspect.getsource(S._ewc) == inspect.getsource(tsa._ewc) == inspect.getsource(factor_risk._ewc) == inspect.getsource(__import__("backtest_checks")._ewc) == inspect.getsource(__import__("econ")._ewc)

def test_merge_events():
    t = pd.to_datetime(["2025-01-10", "2025-01-01", "2025-01-03", "2025-01-05"])
    assert S.merge_events(t, "2D").tolist() == [1, 0, 0, 0]
    assert S.merge_events([1, 2, 9], 3).tolist() == [0, 0, 1]

def test_mean_iid_matches_scipy():
    x = RNG().normal(.1, 1, 200)
    a, b = S.mean_test(x), stats.ttest_1samp(x, 0)
    assert np.isclose(a["p"], b.pvalue) and np.allclose(a["ci"], b.confidence_interval())

def test_cluster_se_matches_statsmodels():
    import statsmodels.api as sm
    r = RNG(1); c = r.integers(0, 30, 300); x = r.normal(size=300) + r.normal(size=30)[c]
    f = sm.OLS(x, np.ones(300)).fit(cov_type="cluster", cov_kwds={"groups": c}, use_t=True)
    a = S.mean_test(x, clusters=c)
    assert np.isclose(a["se"], f.bse[0], rtol=1e-6) and np.isclose(a["p"], f.pvalues[0], rtol=1e-6)

def test_diff_cluster_matches_statsmodels():
    import statsmodels.api as sm
    r = RNG(2); c = r.integers(0, 25, 200); d = r.integers(0, 2, 200); x = r.normal(size=200) + r.normal(size=25)[c]
    f = sm.OLS(x, np.c_[np.ones(200), d]).fit(cov_type="cluster", cov_kwds={"groups": c}, use_t=True)
    a = S.diff_test(x[d == 1], x[d == 0], c[d == 1], c[d == 0])
    assert np.isclose(a["t"], f.tvalues[1], rtol=1e-6)

def _clustered(i, G=15, m=5):
    r = RNG(i); c = np.repeat(np.arange(G), m)
    return r.normal(size=G)[c] + r.normal(size=G * m), c

def test_cluster_size():
    naive = rate(lambda i: S.mean_test(_clustered(i)[0])["p"], 1500)
    clus = rate(lambda i: S.mean_test(*_clustered(i), n_flip=1)["p"], 1500)
    flip = rate(lambda i: S.mean_test(*_clustered(i), n_flip=499)["p_signflip"], 1500)
    print("@ cluster size naive/robust/flip", naive, clus, flip)
    assert naive > .2 and .03 < clus < .075 and .03 < flip < .07

@pytest.mark.parametrize("phi,hi", [(0, .065), (.3, .07), (.6, .085)])
def test_serial_size(phi, hi):
    def f(i): return S.mean_test(lfilter([1], [1, -phi], RNG(i).normal(size=600))[100:], serial=True)["p"]
    s = rate(f, 3000); print("@ serial size", phi, s); assert .035 < s < hi

def test_overlap_size():
    def f(i): return S.mean_test(np.convolve(RNG(i).normal(size=1019), np.ones(20), "valid"), serial=True, horizon=20)["p"]
    s = rate(f, 3000); print("@ overlap size", s); assert .03 < s < .085

def test_serial_power():
    f = lambda i: S.mean_test(RNG(i).normal(.15, 1, 500), serial=True)["p"]
    p = rate(f, 1000); print("@ serial power", p); assert p > .85  # iid t-test: .917

def test_effective_n():
    x = [S.effective_n(*_clustered(i, 200, 5)) for i in range(50)]
    # ICC=.5, m=5 -> design effect 3 -> n_eff 333
    assert abs(np.mean([a["icc"] for a in x]) - .5) < .03 and abs(np.mean([a["n_eff"] for a in x]) - 333) < 15
    phi = .5; a = [S.effective_n(lfilter([1], [1, -phi], RNG(i).normal(size=3000)), serial=True)["n_eff"] for i in range(200)]
    assert abs(np.mean(a) - 1000) < 60

def test_sharpe_formula():
    r = RNG(3).normal(.05, 1, 100000)
    a = S.sharpe_test(r, 1, serial=False); sr = a["sharpe_ann"]
    assert np.isclose(a["se_ann"], np.sqrt((1 + sr ** 2 / 2) / 1e5), rtol=.01)   # Lo (2002)

@pytest.mark.parametrize("kind", ["normal", "skewed", "ar"])
def test_sharpe_coverage(kind):
    """95% CI must contain the TRUE Sharpe about 95% of the time, crash-prone returns included."""
    def draw(i):
        r = RNG(i)
        if kind == "normal": return r.normal(.1, 1, 750), .1
        if kind == "skewed": return .1 - (r.exponential(size=750) - 1), .1
        return .1 + lfilter([1], [1, -.3], r.normal(size=850))[100:] * np.sqrt(1 - .09), .1
    ok = np.mean([(lambda c, t: c[0] < t < c[1])(S.sharpe_test(draw(i)[0], 1)["ci_ann"], draw(i)[1]) for i in range(2000)])
    print("@ sharpe coverage", kind, ok); assert .92 < ok < .97

def test_sharpe_diff_size():
    def f(i):
        r = RNG(i); m = r.standard_t(5, 750); return S.sharpe_diff_test(m + r.normal(size=750), m + r.normal(size=750), 252)["p"]
    s = rate(f, 2000); print("@ sharpe diff size", s); assert .035 < s < .07

def test_bootstrap_coverage():
    a = np.mean([(lambda c: c[0] < 0 < c[1])(S.bootstrap_ci(*(lambda x, c: (x, np.mean, c))(*_clustered(i, 40, 4)), reps=400)["ci"]) for i in range(400)])
    b = np.mean([(lambda c: c[0] < 0 < c[1])(S.bootstrap_ci(lfilter([1], [1, -.4], RNG(i).normal(size=600))[100:], reps=300)["ci"]) for i in range(300)])
    print("@ bootstrap coverage", a, b); assert a > .9 and b > .88

def test_multiple_and_power():
    a = S.adjust_pvalues([.01, .04, .03, np.nan])
    assert np.allclose(a["p_adj"].iloc[:3], [.03, .06, .06]) and np.isnan(a["p_adj"].iloc[3])
    assert np.isclose(S.years_needed(1.0), 7.849, atol=.01)
    n = S.trades_needed(.5, 1); assert n == 34            # textbook one-sample t, d=.5
    assert np.isclose(S.min_detectable_mean(1, 34), .5, atol=.01)
    assert S.placebo_pvalue(10, np.zeros(99))["p"] == .01
