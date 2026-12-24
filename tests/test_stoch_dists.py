"""Known answers + simulations for stoch.py and dists.py"""
import numpy as np, pandas as pd, pytest
from concurrent.futures import ProcessPoolExecutor
from scipy import stats
import stoch as P, dists as D
RNG = lambda s=0: np.random.default_rng(s)

def test_gbm():
    x = P.simulate_gbm(100, .1, .4, 1, 50, 200000)[:, -1]; assert abs(x.mean() / (100 * np.exp(.1)) - 1) < .005 and abs(np.median(x) / (100 * np.exp(.02)) - 1) < .005
    y = P.simulate_gbm(100, .1, .2, 1, 20, 300000, jump_rate=3, jump_mean=-.1, jump_sd=.1)[:, -1]; assert abs(y.mean() / (100 * np.exp(.1)) - 1) < .005 and stats.skew(np.log(y)) < -.2
    f = P.fit_gbm(P.simulate_gbm(100, .1, .4, 4, 1460, 1)[0], 1 / 365); assert abs(f["sigma"] - .4) < .03 and abs(f["mu_se"] - .2) < .02

def test_ou():
    x = P.simulate_ou(0, 2, 1, .5, 5, 10, 100000)[:, -1]; assert abs(x.mean() - 1) < .01 and abs(x.std() - .25) < .003
    f = P.fit_ou(P.simulate_ou(1, 2, 1, .5, 200, 20000, 1)[0], .01); assert abs(f["kappa"] - 2) < .4 and abs(f["sigma"] - .5) < .01 and abs(f["theta"] - 1) < .05

def test_ou_bands():
    k, s, c = 2., .5, .1; b = P.ou_bands(k, s, c); sd = .25
    def sim(z):                                              # flip long/short at -+z sd, count time and money
        dt, n = 2e-3, 20000; x = np.zeros(400); side = np.ones(400); r = RNG(1); trades = 0; a = np.exp(-k * dt); q = sd * np.sqrt(1 - a * a)
        for _ in range(n):
            x = x * a + q * r.normal(size=400); h = side * x >= z * sd; trades += h.sum(); side = np.where(h, -side, side)
        return trades * (2 * z * sd - c) / (400 * n * dt)
    g = {z: sim(z) for z in (.4 * b["entry_sd"], b["entry_sd"], 1.9 * b["entry_sd"])}; print("@ OU bands", b, g)
    assert g[b["entry_sd"]] == max(g.values()) and abs(g[b["entry_sd"]] / b["profit_per_time"] - 1) < .1

def test_barriers():
    dt = 1 / 2000; x = P.simulate_gbm(100, .1, .5, 1, 2000, 20000)
    for b in (120, 80):
        hit = (x.max(1) >= b).mean() if b > 100 else (x.min(1) <= b).mean(); assert abs(P.touch_probability(100, b, .5, 1, .1, dt) - hit) < .012
    assert P.touch_probability(100, 100, .5, 1) == 1 and np.isclose(P.touch_probability(100, 1e4, .3, 1), 0)
    r = RNG(2); up, dn, mu, s = .1, .2, .05, .3; z = np.zeros(20000); t = np.zeros(20000); live = np.ones(20000, bool); h = 1e-4
    for _ in range(12000):
        z[live] += mu * h + s * np.sqrt(h) * r.normal(size=live.sum()); t[live] += h; live &= (z < up) & (z > -dn)
        if not live.any(): break
    e = P.exit_probabilities(up, dn, mu, s); print("@ exit", e, (z >= up).mean(), t.mean())
    assert abs(e["p_target_first"] - (z >= up).mean()) < .015 and abs(e["expected_time"] / t.mean() - 1) < .04
    assert np.isclose(P.exit_probabilities(.01, .09, 0, .3)["p_target_first"], .9)
    w = np.cumsum(RNG(3).normal(0, .1 / np.sqrt(1000), (20000, 1000)), 1); w = w - np.arange(1, 1001) / 1000 * (w[:, -1:] - .02)   # bridge 0 -> .02
    assert abs((w.max(1) > .08 - .5826 * .1 / np.sqrt(1000)).mean() - P.bridge_touch_probability(0, .02, .08, .1, 1)) < .012

def test_leverage():
    x = P.simulate_gbm(100, .05, .5, 1, 20000, 3); r = np.diff(x, axis=1) / x[:, :-1]
    assert np.allclose(np.prod(1 + 3 * r, 1) - 1, P.leveraged_return(3, x[:, -1] / 100 - 1, (np.diff(np.log(x)) ** 2).sum(1)), rtol=.02, atol=.01)

def test_poisson():
    a = P.poisson_rate(10, 1); assert np.allclose(a["ci"], (4.795, 18.390), atol=.001) and np.isclose(P.poisson_rate(0, 1)["ci"][1], 3.689, atol=.001)
    r = RNG(4); assert np.mean([P.compare_rates(r.poisson(20), 1, r.poisson(60), 3)["p"] < .05 for _ in range(2000)]) < .055
    assert P.dispersion(r.poisson(5, 500))["p_overdispersed"] > .01 and P.dispersion(r.negative_binomial(2, .3, 500))["p_overdispersed"] < 1e-6

def test_hawkes_recovers():
    f = [P.fit_hawkes(P.simulate_hawkes(.5, .6, 2, 4000, i), 4000) for i in range(6)]; m = pd.DataFrame(f).mean(); print("@ hawkes", m.to_dict())
    assert abs(m["branching"] - .6) < .04 and abs(m["beta"] / 2 - 1) < .15 and abs(m["mu"] / .5 - 1) < .12 and sum(k["gof_p"] < .05 for k in f) <= 2

def test_hawkes_false_alarm():
    p = [P.fit_hawkes(np.sort(RNG(i).uniform(0, 1000, 1000)), 1000) for i in range(30)]; print("@ hawkes on Poisson: false alarms", np.mean([k["vs_poisson_p"] < .05 for k in p]))
    assert np.mean([k["vs_poisson_p"] < .05 for k in p]) <= .12
    r = RNG(5); t = np.sort(np.r_[r.uniform(0, 500, 2500), r.uniform(500, 1000, 250)])           # a busy and a quiet half, no excitation
    a, b = P.fit_hawkes(t, 1000), P.fit_hawkes(t, 1000, baseline_bins=2); print("@ hawkes seasonality", a["branching"], b["branching"]); assert a["branching"] > .3 and b["branching"] < .1

def test_markov():
    r = RNG(6); T = np.array([[.9, .1], [.3, .7]]); s = [0]
    for _ in range(20000): s.append(int(r.random() < T[s[-1], 1]))
    m = P.markov_chain(s); assert np.allclose(m["P"], T, atol=.02) and np.allclose(m["stationary"], [.75, .25], atol=.02) and m["independence_p"] < 1e-9
    assert P.markov_chain(r.integers(0, 3, 3000))["independence_p"] > .01
    W = pd.DataFrame(np.eye(5, k=1) * .5 + np.eye(5, k=-1) * .5); W.loc[0] = [1, 0, 0, 0, 0]; W.loc[4] = [0, 0, 0, 0, 1]; assert np.allclose(P.hitting(W, [0, 4]), [0, 3, 4, 3, 0])

def test_mdp():
    r = RNG(7); T = r.dirichlet(np.ones(6), (3, 6)); R = r.normal(size=(3, 6)); a = P.solve_mdp(T, R, .95); V = np.zeros(6)
    for _ in range(3000): V = (R + .95 * T @ V).max(0)
    assert np.allclose(a["value"], V, atol=1e-6)

def test_fit_distributions():
    x = stats.t.rvs(4, size=5000, random_state=1) * .01; f = D.fit_distributions(x); print("@ dist fit\n", f["table"][["name", "aic"]])
    t = f["table"].set_index("name"); assert abs(t.loc["student_t", "params"][0] - 4) < .7 and t.loc["student_t", "aic"] - t["aic"].min() < 6 and t.loc["normal", "aic"] - t["aic"].min() > 200
    assert D.fit_distributions(RNG(1).gamma(3, 2, 4000), positive=True)["best"] == "gamma"

def test_gof_bootstrap_size():
    p = [D.gof_bootstrap(RNG(i).normal(size=100), stats.norm, reps=99, seed=i)["p"] for i in range(200)]; print("@ GOF size", np.mean(np.array(p) < .05))
    assert np.mean(np.array(p) < .05) < .1 and D.gof_bootstrap(RNG(1).standard_t(3, 500), stats.norm)["p"] < .05

def test_mixture():
    m = D.Mixture([.9, .1], [stats.norm(.001, .01), stats.norm(-.02, .04)]); x = m.rvs(200000); assert abs(x.std() / m.std() - 1) < .01 and abs(m.ppf(.01) - np.quantile(x, .01)) < .002 and abs(x.mean() - m.mean()) < 2e-4
    f = D.fit_mixture(m.rvs(5000, 1), 3, test_reps=19); print("@ mixture", f["k"], f["weights"], f["sds"], f["p_vs_fewer"]); assert f["k"] == 2 and abs(f["weights"][0] - .1) < .03 and f["p_vs_fewer"] == .05
    assert D.fit_mixture(RNG(2).normal(size=3000))["k"] == 1

def test_sum_independent():
    a = D.sum_independent([stats.norm(1, 3), stats.norm(2, 4)]); assert abs(a["mean"] - 3) < 1e-3 and abs(a["sd"] - 5) < 1e-3 and abs(a["quantile"](.99) - stats.norm(3, 5).ppf(.99)) < .01
    e = D.sum_independent([stats.expon()] * 3); assert abs(e["quantile"](.95) - stats.gamma(3).ppf(.95)) < .01
    w = D.sum_independent([stats.expon(), stats.expon()], [1, -1]); assert abs(w["quantile"](.9) - stats.laplace.ppf(.9)) < .01

def test_copula():
    p = [stats.t(5), stats.norm()]; C = [[1, .5], [.5, 1]]; g, t = D.copula_sample(p, C, 200000), D.copula_sample(p, C, 200000, df=3)
    a, b = D.tail_dependence(*g[:50000].T, .01), D.tail_dependence(*t[:50000].T, .01); print("@ tail dependence gauss/t", a, b)
    assert abs(a["observed"] - a["gaussian"]) < .04 and b["observed"] > 1.8 * b["gaussian"] and stats.kstest(t[:5000, 0], stats.t(5).cdf).pvalue > .001

def _tail(i):
    lo, hi = D.tail_risk(RNG(i).standard_t(4, 2000), (.999,), reps=100, seed=i)["table"]["var_ci"].iloc[0]; return lo < stats.t.ppf(.999, 4) < hi

def test_tail_risk_coverage():
    with ProcessPoolExecutor(4) as ex: ok = list(ex.map(_tail, range(40), chunksize=2))
    print("@ 99.9% VaR 90% CI coverage", np.mean(ok)); assert np.mean(ok) > .75

def test_extremes():
    x = stats.pareto.rvs(3, size=20000, random_state=2); h = D.hill(x); assert abs(h["alpha"] - 3) < 3 * h["se"]
    t = D.threshold_table(x); assert abs(t["shape"].iloc[0] - 1 / 3) < .08
    b = D.block_maxima(RNG(3).exponential(size=50000), 100); assert abs(b["shape"]) < .08 and abs(b["return_levels"][100] - np.log(1e4)) < .8   # Gumbel limit
    d = D.decluster([0, 9, 8, 9, 0, 0, 0, 0, 0, 0, 7, 0], 5, 3); assert d["n_clusters"] == 2 and d["peaks"].tolist() == [9, 7] and d["extremal_index"] == .5
