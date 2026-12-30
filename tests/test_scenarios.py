"""Crashes, liquidation and sensitivity against answers known by hand or by formula"""
import numpy as np, pandas as pd, pytest
from scipy.stats import norm
import scenarios as sc, review as V
IX = pd.date_range("2024-01-01", periods=1500)
def world(seed=0):
    g = np.random.default_rng(seed); m = g.normal(0, .02, 1500); return pd.DataFrame({"A": m, "B": 1.5 * m + g.normal(0, .03, 1500), "C": .5 * m + g.normal(0, .01, 1500)}, IX), pd.Series(m, IX)

def test_stress_by_hand():
    s = sc.stress({"A": 1000, "B": -500}, {"down": -.2, "own": {"A": -.1, "B": .4}, "beyond": -1.5}, equity=500)
    assert s.pnl.tolist() == [-100, -300, -500] and s.loc["own", "of_equity"] == -.6 and s.loc["own", "worst_position"] == "B" and s.loc["down", "worst_position"] == "A"
    with pytest.raises(ValueError, match="says nothing about"): sc.stress({"A": 1, "B": 1}, {"x": {"A": -.1}})
    with pytest.raises(ValueError, match="no positions"): sc.stress({"A": 0}, {"x": -.1})

def test_crash_cases():
    R, m = world(); c = sc.crash_cases({"A": 100, "B": -100}, R, -.3, market=m, equity=100)
    rb = R.B.std() / m.std(); assert abs(c.loc["as usual", "pnl"] - (-30 + 30 * R.B.cov(m) / m.var())) < 1e-6 and abs(c.loc["all together", "pnl"] - 30 * (rb - 1)) < 1e-6 and abs(c.loc["hedge fails", "pnl"] + 30) < 1e-6 and abs(c.loc["squeeze", "pnl"] + 30 * rb) < 1e-6
    assert c.loc["all together", "pnl"] > 0 > c.loc["hedge fails", "pnl"]                       # the hedge looks perfect, until it is not
    with pytest.raises(ValueError, match="fewer than 60"): sc.crash_cases({"A": 1, "N": 1}, R.assign(N=np.nan), market=m)

def test_replay_finds_planted_crash():
    R, m = world(1); R.iloc[700:705] = -.1; r = sc.replay({"A": 100, "B": 50}, R, days=(1, 5), top=2, market=m, equity=300); x = r[r.length == 5].iloc[0]
    assert x.start == IX[700] and x.end == IX[704] and abs(x.pnl - 150 * (.9 ** 5 - 1)) < 1e-6 and abs(x.of_equity - x.pnl / 300) < 1e-12 and x.estimated == 0
    a, b = [(IX.get_loc(s), IX.get_loc(e)) for s, e in r[r.length == 5][["start", "end"]].values]; assert a[1] < b[0] or b[1] < a[0]
    R, m = world(2); R.iloc[0] = -.5; m.iloc[0] = -.5; assert sc.replay({"A": 1}, R, days=(1,), top=1, market=m).start[0] == IX[0]
    R.loc[IX[0], "B"] = np.nan; z = sc.replay({"A": 100, "B": 100}, R, days=(1,), top=1, market=m).iloc[0]; assert abs(z.estimated - .5) < 1e-9 and z.pnl < -110           # young asset: beta times market, and it says so

def test_reverse_stress():
    R, m = world(); p = pd.Series({"A": 100., "B": 100.}); q = sc.reverse_stress(p, 50, R); C = R[["A", "B"]].cov()
    assert abs((q["moves"] * p).sum() + 50) < 1e-9 and abs(q["same_move"] + .25) < 1e-12 and q["possible"]
    d = lambda x: x @ np.linalg.inv(C) @ x; g = np.random.default_rng(1)
    for _ in range(200):                                                                       # no other move losing 50 is nearer
        y = q["moves"] + (t := g.normal(0, .05)) * np.array([1, -1]); assert d(y) >= d(q["moves"]) - 1e-9
    assert abs(q["sigmas"] - np.sqrt(d(q["moves"]))) < 1e-9 and q["seen"] == 0 and np.isnan(sc.reverse_stress({"A": 100, "B": -99}, 10, R)["same_move"])
    assert .01 < sc.reverse_stress({"A": 100}, 3.3, R)["seen"] < .1 and not sc.reverse_stress({"A": 100}, 150, R)["possible"]

def test_liquidation_price():
    # long 10x, 0.5% maintenance: equity at the level equals the requirement
    for side in (1, -1):
        L = sc.liquidation_price(100, side, leverage=10, maintenance=.005); assert abs(10 + side * (L - 100) - .005 * L) < 1e-9
    assert abs(sc.liquidation_price(100, 1, leverage=10) - 90 / .995) < 1e-9 and sc.liquidation_price(100, 1, leverage=1) == 0 and abs(sc.liquidation_price(100, -1, margin_per_unit=10) - 110 / 1.005) < 1e-9
    with pytest.raises(ValueError): sc.liquidation_price(100, 1)

def test_margin_account():
    p = {"A": 30000, "B": -10000}; m = sc.margin_stress(p, 10000, {"x": -.3, "y": {"A": -.35, "B": .1}}, maintenance=.01, funding={"A": .01, "B": .002})
    assert abs(m.loc["x", "pnl"] + 6000) < 1e-9 and abs(m.loc["x", "funding_paid"] - 280) < 1e-9 and abs(m.loc["x", "cushion"] - (10000 - 6000 - 280 - 280)) < 1e-9 and not m.loc["x", "liquidated"] and m.loc["y", "liquidated"]
    k = sc.liquidation_move(p, 10000, .01); c = lambda v: sc.margin_stress(p, 10000, {"x": v}, maintenance=.01).loc["x", "cushion"]; assert abs(c(k)) < 1e-6 and c(k + .01) > 0 > c(k - .01)
    assert np.isnan(sc.liquidation_move({"A": 1000}, 2000)) and sc.liquidation_move({"A": -1000}, 200) > .19 and sc.liquidation_move({"A": 1000}, 4) == 0

def test_liquidation_chance_against_formula():
    chance = lambda *a, **k: sc.liquidation_chance(*a, block=24, **k)          # independent bars: short blocks give the least noise
    g = np.random.default_rng(3); s = .004; r = pd.Series(np.expm1(g.normal(0, s, 40000))); T = 720
    c = chance(r, 1, [5, 10], T, reps=4000)
    for lev in (5, 10):                                                                        # touching a level, corrected for looking once per bar
        b = -np.log(sc.liquidation_price(1, 1, leverage=lev)) + .5826 * r.std(); f = 2 * norm.cdf(-b / (np.log1p(r).std() * np.sqrt(T))); assert abs(c.chance[lev] - f) < .03, (lev, c.chance[lev], f)
    low = chance(r, 1, [5], T, worst=r - .004); assert low.chance[5] > c.chance[5] and c.chance[10] > c.chance[5]
    assert chance(r, 1, [5], T, funding=.0001).chance[5] > c.chance[5] > chance(r, 1, [5], T, funding=-.0001).chance[5]
    assert abs(chance(r * 0, 1, [5], T, jumps=(1, -.5)).chance[5] - (1 - np.exp(-.72))) < .03 and chance(r * 0, -1, [5], T, jumps=(1, -.5)).chance[5] == 0
    up = chance(r + .002, 1, [5], T).chance[5]; assert abs(up - c.chance[5]) < .03          # a past bull market must not make it look safe
    assert chance(r, 1, 5, T).chance[5] == c.chance[5]

def test_liquidation_chance_keeps_wild_months_together():
    # one wild month in eight; exact answer from the variance of every 720-bar window
    T = 720; v = np.where(np.arange(40000) // T % 8 == 0, 3, 1) * .004; cs = np.r_[0, np.cumsum(v ** 2)]; k = np.arange(40000 - T); exact = (2 * norm.cdf(np.log(sc.liquidation_price(1, 1, leverage=3)) / np.sqrt(cs[k + T] - cs[k]))).mean()
    a, b = np.mean([[sc.liquidation_chance(np.expm1(np.random.default_rng(i).normal(0, 1, 40000) * v), 1, [3], T, block=q, reps=1500).chance[3] for q in (None, 24)] for i in range(25)], axis=0)
    print("@ liquidation at 3x: exact, whole stretches, 24-bar blocks", exact, a, b); assert abs(a - exact) < .008 and b < .6 * exact

def f(p): return p["edge"] - p["cost"] * p["turn"] - .5 * p["idle"]
BASE = {"edge": 10., "cost": 2., "turn": 3., "idle": 0.}
def test_sensitivity_tools():
    t = sc.tornado(f, BASE, {"idle": (0, 1), "cost": (1, 5), "edge": (6, 12)}); assert list(t["table"].index) == ["cost", "edge", "idle"] and t["base"] == 4 and t["all_bad"] == 6 - 15 - .5 and t["bad_inputs"] == {"idle": 1, "cost": 5, "edge": 6}
    assert t["table"].flips.to_dict() == {"cost": True, "edge": False, "idle": False} and t["table"].loc["cost", "worst_change"] == -9
    w = sc.two_way(f, BASE, cost=[1, 2], turn=[3, 4, 5]); assert w.shape == (2, 3) and w.loc[2, 4] == 2 and w.index.name == "cost"
    assert abs(sc.break_even(f, BASE, "cost", 0, 10) - 10 / 3) < 1e-6 and np.isnan(sc.break_even(f, BASE, "cost", 0, 3)) and abs(sc.break_even(lambda p: p["x"] ** 2 - 1, {"x": 2.}, "x", -5, 5) - 1) < 1e-6
    c = sc.cases(f, BASE, {"worst": {"cost": 5, "edge": 8}, "best": {"cost": 1}}, {"worst": .25, "best": .25}); assert c["results"].to_dict() == {"worst": -7, "normal": 4, "best": 7} and c["expected"] == 2 and list(c["results"].index) == ["worst", "normal", "best"]
    for bad in (lambda: sc.tornado(f, BASE, {"nope": (0, 1)}), lambda: sc.two_way(f, BASE, cost=[1]), lambda: sc.cases(f, BASE, {"w": {"zz": 1}}), lambda: sc.cases(f, BASE, {"w": {"cost": 1}}, {"w": 1.5}), lambda: sc.break_even(f, BASE, "zz", 0, 1)):
        with pytest.raises(ValueError): bad()

def test_review_runs_a_stress_test():
    g = np.random.default_rng(4); R = pd.DataFrame(g.normal(0, .01, (1500, 1)) + g.normal(0, .005, (1500, 4)), IX, list("abcd")); P = 100 * (1 + R).cumprod(); go = lambda w: V.full_review(365, prices=P, weights=w, cost_bps=2, n_trials=1)["table"].set_index("check").loc["stress test"]
    ls = pd.DataFrame([[.5, .5, -.5, -.5]] * 1500, IX, list("abcd")); a = go(ls); assert a.status == "WARN" and "if hedges fail" in a.finding and "shorts jump" in a.finding
    assert go(ls * .05).status in ("OK", "WARN") and V.full_review(365, net=pd.Series(g.normal(0, .01, 900), IX[:900]))["table"].set_index("check").loc["stress test"].status == "NOT RUN"
