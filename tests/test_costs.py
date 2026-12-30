"""Spread and slippage measurement, the recorder, and the review asking for costs"""
import json, urllib.error
import numpy as np, pandas as pd, pytest
import record_book as rb, trade_costs as tc, review as rv, check_source as cs, example_sources as ex
from types import SimpleNamespace as NS
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
B = dict(ts=0., ex_ts=None, source="v", sym="S", bids=[[99, 10], [98, 10]], asks=[[101, 10], [103, 10]])

def test_slippage_by_hand():
    assert abs(tc.book_slippage(B["bids"], B["asks"], 1, 500) - 100) < 1e-9 and abs(tc.book_slippage(B["bids"], B["asks"], -1, 500) - 100) < 1e-9     # half the spread
    assert abs(tc.book_slippage(B["bids"], B["asks"], 1, 1500) - ((10 * 101 + 5 * 103) / 15 - 100) * 100) < 1e-9 and np.isnan(tc.book_slippage(B["bids"], B["asks"], 1, 2500))
    t = tc.slippage_table([B], [500, 1500, 2500]); assert t.too_thin.tolist() == [0, 0, 1] and abs(t.loc[1500, "average"] - (166.6667 + 133.3333) / 2) < 1e-3

def test_spread_is_time_weighted():
    # 1 bp-wide for 90 s, 100 bp wide for 10 s, sampled only when it changes
    s = tc.spread_stats([0, 90, 100, 190, 200], [99.995, 99.5, 99.995, 99.5, 99.995], [100.005, 100.5, 100.005, 100.5, 100.005], max_gap=1000); assert abs(s["median"] - 1) < .01 and abs(s["average"] - 2230 / 250) < .01 and s["p99"] > 90
    s = tc.spread_stats([0, 1, 50000], [99, 99, 99], [101, 101, 101]); assert s["covered_hours"] < .04                                # a hole is not coverage
    s = tc.spread_stats([0, 1, 2, 3], [99, 102, 99, 99], [101, 101, 101, 101]); assert s["crossed_share"] == .25 and abs(s["average"] - 200) < 1e-9
    with pytest.raises(ValueError): tc.spread_stats([0], [1], [2])

def test_by_hour_and_notes():
    d = pd.date_range("2026-01-05", periods=24 * 60, freq="min", tz="UTC"); wide = np.where(d.hour == 3, 5., 1.); ts = d.astype("int64") // 10 ** (9 if d.unit == "ns" else 6 if d.unit == "us" else 3 if d.unit == "ms" else 0)
    s = tc.spread_stats(ts, 100 - wide / 200, 100 + wide / 200); assert abs(s["by_hour"][3] - 5) < 1e-6 and abs(s["by_hour"][4] - 1) < 1e-6 and s["hours_of_day"] == 24 and not s["weekend"] and abs(s["covered_hours"] - 24) < .1
    c = tc.cost_per_side([{**B, "ts": 5. * i} for i in range(20)], 500, 4.5); assert abs(c["average"] - 104.5) < 1e-9 and abs(c["spread_average"] - 200) < 1e-9 and len(c["notes"]) == 3

def test_own_fills():
    c = tc.cost_from_fills([101, 99], [1, -1], [100, 100], [1, 3], fee=[.05, .15]); assert abs(c["slippage_average"] - 100) < 1e-9 and abs(c["fee"] - 5) < 1e-9 and abs(c["all_in_average"] - 105) < 1e-9
    assert tc.cost_from_fills([99.9], [1], [100], [1])["slippage_average"] < 0

def test_recorder(tmp_path, monkeypatch):
    clock = [1e9]; monkeypatch.setattr(rb.time, "time", lambda: clock[0]); naps = []
    monkeypatch.setattr(rb.time, "sleep", lambda s: (naps.append(s), clock.__setitem__(0, clock[0] + s)))
    k = [0]; quiet = dict(say=lambda *a, **k: None)
    def book(s, d):
        k[0] += 1
        if k[0] in (4, 5): raise urllib.error.HTTPError("u", 429, "slow down", {}, None)
        return B["bids"], B["asks"], None
    f = tmp_path / "b.jsonl"; r = rb.record(NS(NAME="v", book=book), ["S"], 5, 5, out=str(f), **quiet)
    assert r["failed"] == 2 and max(naps) == 120 and naps.count(60) == 1 and r["snapshots"] == len(tc.load_books(f)) > 10
    f.write_text(f.read_text() + '{"ts": 1, "bi'); assert len(tc.load_books(f)) == r["snapshots"] and tc.load_books(f, "other") == []
    ok = NS(NAME="v", book=lambda s, d: (B["bids"], B["asks"], None))
    n = rb.record(ok, ["S", "T"], 1, 1000, out=str(tmp_path / "c.jsonl"), max_mb=.01, **quiet); assert n["snapshots"] < 150
    with pytest.raises(ValueError): tc.quotes(tc.load_books(tmp_path / "c.jsonl"))
    def broken(*a): raise ValueError("no such symbol")
    with pytest.raises(ValueError): rb.record(NS(NAME="v", book=broken), ["X"], 5, 5, out=str(tmp_path / "d.jsonl"))
    assert not (tmp_path / "d.jsonl").exists()

def test_frequency_is_the_users(tmp_path, monkeypatch):
    clock = [1e9]; monkeypatch.setattr(rb.time, "time", lambda: clock[0]); monkeypatch.setattr(rb.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s)); quiet = dict(say=lambda *a, **k: None)
    ok = NS(NAME="v", book=lambda s, d: (B["bids"], B["asks"], None))
    for every, n in ((.5, 240), (1, 120), (30, 4), (60, 2)): r = rb.record(ok, ["S"], every, 2, out=str(tmp_path / f"{every}.jsonl"), **quiet); assert abs(r["snapshots"] - n) <= 1 and abs(r["real_every"] - every) < 1e-3 * every + 1e-3
    slow = NS(NAME="v", book=lambda s, d: (clock.__setitem__(0, clock[0] + 2.5), (B["bids"], B["asks"], None))[1])            # answers take 2.5 s, 1 s was asked
    assert 2.5 <= rb.record(slow, ["S"], 1, 2, out=str(tmp_path / "s.jsonl"), **quiet)["real_every"] <= 3.1
    with pytest.raises(TypeError): rb.record(ok, ["S"], 5)                      # no default length

def test_source_file(tmp_path):
    t = rb.load_source(ROOT / "quant-microstructure/assets/source_template.py"); assert t.quote({"x": 1}) is None and t.quote({"time": 5000, "bid": "1", "ask": "2"}) == (5, 1, 2) and t.server_time({"serverTime": 5000}) == 5
    (tmp_path / "mine.py").write_text("def book(symbol, depth):\n    return [[1, 2]], [[3, 4]], None\n"); m = rb.load_source(tmp_path / "mine.py"); assert m.NAME == "mine" and rb.snapshot(m, "S", 5)["asks"] == [[3, 4]]
    with pytest.raises(FileNotFoundError, match="source_template"): rb.load_source(tmp_path / "none.py")

def test_check_finds_a_wrong_connection(monkeypatch):
    monkeypatch.setattr(cs.time, "sleep", lambda s: None); now = cs.time.time
    look = lambda b, a, t=None: cs.check_source(NS(NAME="v", book=lambda s, d: (b, a, t and t())), "S")
    good = look([[99, 1], [98, 1]], [[101, 2], [102, 1]], now); assert good["ok"] and good["look"]["mid"] == 100 and good["look"]["best_bid_and_ask_in_money"] == (99, 202)
    assert not look([[101, 1]], [[99, 1]])["ok"] and not look([], [[99, 1]])["ok"] and "milliseconds" in look([[99, 1]], [[101, 1]], lambda: now() * 1000)["parts"]["book"] and "order" in look([[1, 1], [99, 1]], [[150, 1], [101, 1]])["look"]
    def broken(*a): raise KeyError("bids")
    assert "KeyError" in cs.check_source(NS(NAME="v", book=broken), "S")["parts"]["book"] and not cs.check_source(NS(NAME="v"), "S")["ok"]

def test_real_formats(monkeypatch):
    """replies as real sources sent them, units turned into the asset by the connection file"""
    A = {"api.hyperliquid.xyz": {"levels": [[{"px": "100", "sz": "2", "n": 1}], [{"px": "101", "sz": "3", "n": 1}]], "time": 5000},
         "okx.com/api/v5/public": {"data": [{"ctVal": "0.01", "ctMult": "1", "ctType": "linear"}]}, "okx.com/api/v5/market": {"data": [{"bids": [["100", "200", "0", "1"]], "asks": [["101", "300", "0", "1"]], "ts": "5000"}]},
         "deribit": {"result": {"bids": [[100., 200.]], "asks": [[101., 303.]], "timestamp": 5000}}, "polymarket": {"bids": [{"price": "1", "size": "9"}, {"price": "100", "size": "2"}], "asks": [{"price": "150", "size": "9"}, {"price": "101", "size": "3"}], "timestamp": "5000"},
         "bybit": {"retCode": 0, "result": {"b": [["100", "2"], ["99", "0"]], "a": [["101", "3"]], "ts": 5000}}}
    monkeypatch.setattr(rb, "get_json", lambda u, params=None, body=None, timeout=10: next(v for k, v in A.items() if k in u))
    for v in ("hyperliquid", "okx", "deribit", "polymarket", "bybit"): b = rb.snapshot(ex.SOURCES[v][0], "X", 50); assert b["bids"][0] == [100, 2] and b["asks"][0] == [101, 3] and b["ex_ts"] == 5 and all(q > 0 for _, q in b["bids"]), v

def test_cost_range_is_as_sure_as_it_says():
    """the true average lies inside the 80% range 80% of the time, although snapshots within an hour are alike"""
    r = np.random.default_rng(1); hit = {.8: 0, .95: 0}; true = 10 * np.exp(.4 ** 2 / 2)
    for _ in range(300):
        h = 10 * np.exp(.4 * r.standard_normal(40)); b = [{**B, "ts": 3600. * i + 900 * j, "bids": [[100 * (1 - x / 1e4), 1e6]], "asks": [[100 * (1 + x / 1e4), 1e6]]} for i, x in enumerate(h) for j in range(3)]
        t = tc.cost_range(b, 1000, 4., conf=[.8, .95])
        for c in hit: hit[c] += t.low[c] <= true + 4 <= t.high[c]
    assert abs(hit[.8] / 300 - .8) < .07 and .9 < hit[.95] / 300 < .985 and (t.blocks == 40).all() and t.high[.95] > t.high[.8]
    with pytest.warns(UserWarning, match="6 different hours"): s = tc.cost_range(b[:9], 1000, 4.)
    assert np.isnan(s.low.iloc[0]) and s.average.iloc[0] > 4

def test_review_asks_for_costs():
    r = np.random.default_rng(0); i = pd.date_range("2024", periods=600); R = pd.DataFrame(r.standard_normal((600, 4)) / 100, i, list("abcd")); P = 100 * (1 + R).cumprod(); w = np.sign(R.shift(-1)).fillna(0) / 4 * .3 + pd.DataFrame(r.standard_normal((600, 4)) / 20, i, list("abcd"))
    go = lambda **k: rv.full_review(365, weights=w, prices=P, n_trials=1, **k); g = lambda x: x["table"].set_index("check").loc["costs"]
    a = go(); assert g(a).status == "NOT RUN" and "ASK" in g(a).finding and "bp one way" in g(a).finding and "costs" in set(a["not_checked"].check)
    b = go(cost_bps=0); assert g(b).status == "NOT PROVEN" and "costs" in b["verdict"]
    assert g(go(cost_bps=1)).status in ("OK", "WARN")
