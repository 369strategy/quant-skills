"""Known answers + simulations for sizing.py"""
import numpy as np, pandas as pd, pytest
import sizing as Z
RNG = lambda s=0: np.random.default_rng(s)

def test_drawdown_distribution():
    d = Z.drawdown_distribution(RNG(11).normal(.0005, .01, 1000), reps=1000); assert d["median"] < d["p95"] < d["p99"] < 1
    assert np.isclose(Z.drawdown_distribution([-.5] + [.01] * 99, block=5, reps=10)["realised"], .5)

def test_vol_target():
    x = pd.Series(RNG(12).normal(0, .02, 2000)); L = Z.vol_target(x, .1, 252); assert abs((L * x).std() * np.sqrt(252) - .1) < .006 and L.max() <= 2

def test_kelly():
    x = np.r_[np.ones(600), -np.ones(400)]; k = Z.kelly_empirical(x)
    assert np.isclose(k["full"], .2, atol=1e-6) and 0 < k["cautious"] < .2      # p=.6 even odds -> 20%
    assert np.isclose(Z.kelly_empirical(np.r_[np.full(400, 2.), -np.ones(600)])["full"], .1, atol=1e-6)   # p - q/b
    assert Z.kelly_empirical(-x)["full"] == 0
