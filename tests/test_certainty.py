"""The user picks how sure a result must be, one level or several; every test follows it"""
import numpy as np, pandas as pd, pytest
import review as V, stat_tests as st, sizing as sz, forecast as fc
from test_review import case
L = [.9, .95, .99]

def test_one_verdict_per_level():
    rank = {"OK": 1}; seen = set()
    for seed, edge in ((1, 0.), (2, .0006), (3, .0008), (4, .001), (5, .002)):
        k = case(seed, edge)[2]; r = V.full_review(252, **k, conf=L); a = r["statuses"]; assert list(a) == ["90%", "95%", "99%"] == list(r["verdicts"])
        for c in ("against holding", "luck", "number of tries"): x = [a.loc[c, q] == "OK" for q in a]; assert x == sorted(x, reverse=True), (seed, c); seen |= {tuple(x)}
        assert V.full_review(252, **k, conf=.95)["verdict"] == r["verdicts"]["95%"] and V.full_review(252, **k, conf=99)["verdict"] == r["verdicts"]["99%"]
        if len(set(r["verdicts"].values())) > 1: assert "at 90%:" in r["verdict"] and "at 99%:" in r["verdict"]
    assert len(seen) >= 3                                                       # cases where the level really decides

def test_not_asked_is_said():
    k = case(1)[2]; r = V.full_review(252, **k); assert "ASK" in r["limits"][0] and "95%" in r["limits"][0] and r["verdict"] == V.full_review(252, **k, conf=.95)["verdict"] and not any("nobody chose" in x for x in V.full_review(252, **k, conf=.95)["limits"])
    for bad in (.3, 100, 1., []):
        with pytest.raises(ValueError): V.full_review(252, **k, conf=bad)

def test_show_lists_levels(capsys): V.show(V.full_review(252, **case(2, .0008)[2], conf=[.9, .99])); o = capsys.readouterr().out; assert "CERTAINTY: 90%, 99%" in o and "LIMITS" in o

def test_ranges_follow_the_level():
    r = np.random.default_rng(0); a, b = r.normal(.1, 1, 300), r.normal(0, 1, 300); i = np.repeat(np.arange(60), 5); p = r.uniform(.2, .8, 600); y = (r.random(600) < p) * 1.; q = np.clip(p + r.normal(0, .1, 600), .05, .95)
    for f in (lambda c: st.diff_test(a, b, conf=c)["ci"], lambda c: st.diff_test(a, b, i, i + 100, conf=c)["ci"], lambda c: fc.market_weight(p, q, y, conf=c)["ci"], lambda c: fc.calibration_test(p, y, conf=c)["slope_ci"], lambda c: fc.compare_probabilities(p, q, y, conf=c)["ci"], lambda c: fc.brier(p, y, conf=c)["table"][["lo", "hi"]].iloc[4]):
        w = [np.ptp(np.array(f(c), float)) for c in L]; assert w[0] < w[1] < w[2]
    d = st.diff_test(a, b, i, i + 100, conf=1 - st.diff_test(a, b, i, i + 100)["p"])["ci"]; assert min(map(abs, d)) < 1e-9        # range and p-value agree

def test_stake_needs_the_level():
    r = np.random.default_rng(3); x = r.normal(0, .2, 120); x = x - x.mean() + 2.2 * x.std(ddof=1) / 120 ** .5; assert x.min() > -.99          # sure at 95%, not at 99%
    f = [sz.kelly_empirical(x, conf=c, reps=200) for c in L]; g = [k["cautious"] > 0 for k in f]; assert g == sorted(g, reverse=True) and g[0] and not g[2]
    s = [sz.stake_against_market(.6, .5, .5, .5, .22, conf=c)["fraction"] > 0 for c in L]; assert s == [True, True, False]
