"""paper_core.py engine rules, paper_analysis.py statistics, and the example bot"""
import math, pathlib, random, sqlite3, subprocess, sys
import numpy as np, pandas as pd, pytest
from scipy import stats
import paper_core as K, paper_analysis as A
RNG = lambda s=0: np.random.default_rng(s)
Q = lambda ts, b, a, bs=10., az=10., s="X": {"ts": ts, "type": "quote", "sym": s, "bid": b, "bsz": bs, "ask": a, "asz": az}
T = lambda ts, px, q, side, s="X": {"ts": ts, "type": "trade", "sym": s, "px": px, "qty": q, "side": side}
def venue(**k): return K.SimVenue(**{"latency": 1, **k})

def test_ledger_identity():
    r = random.Random(1); L = K.Ledger(1e5, {"A": "USDC", "B": "USDT"}); L.set_fx("USDC", 1); L.set_fx("USDT", .999); m = {"A": 50., "B": 2000.}
    for s in m: L.mark(s, m[s])
    for _ in range(5000):
        s = r.choice("AB"); x = r.random()
        if x < .5: m[s] *= math.exp(r.gauss(0, .003)); L.mark(s, m[s])
        elif x < .8: L.fill(s, r.choice([-1, 1]), r.uniform(0, 5), m[s] * (1 + r.gauss(0, 1e-3)), r.uniform(-1, 2))
        elif x < .9: L.fund(s, r.gauss(0, 1e-4))
        else: L.set_fx(r.choice(["USDC", "USDT"]), 1 + r.gauss(0, .003))
        L.check()
    assert all(abs(v) > 0 for v in L.pnl.values())
    L.cash["USD"] += 50
    with pytest.raises(RuntimeError): L.check()
    with pytest.raises(ValueError): K.Ledger(1, {"X": "USDT"}).fill("X", 1, 1, 1)

def test_ledger_by_hand():
    L = K.Ledger(1000); L.mark("X", 100); L.fill("X", 1, 2, 99.9, fee=.1); L.mark("X", 101); L.fund("X", .001); L.fill("X", -1, 2, 101.1, .1)
    assert np.isclose(L.pnl["edge"], .4) and np.isclose(L.pnl["price"], 2) and np.isclose(L.pnl["funding"], -.202) and np.isclose(L.equity(), 1000 + 2 * 1.2 - .2 - .202)

def test_queue_and_latency():
    v = venue(); v.on_event(Q(0, 99, 101)); i = v.limit(0, "X", 1, 99, 5)
    assert v.on_event(T(.5, 99, 100, -1)) == []                                   # not in the book yet
    assert v.on_event(T(2, 99, 8, -1)) == [] and v.orders[i]["queue"] == 2        # 10 ahead, 8 traded
    f = v.on_event(T(3, 99, 4, -1)); assert f[0]["qty"] == 2 and f[0]["maker"] and v.on_event(T(3.5, 99, 9, 1)) == []   # buyers do not hit bids
    f = v.on_event(T(4, 98, 50, -1)); assert f[0]["qty"] == 3 and f[0]["px"] == 99 and not v.orders

def test_deeper_order_waits():
    v = venue(); v.on_event(Q(0, 99, 101)); i = v.limit(0, "X", 1, 98, 5); v.on_event(Q(2, 99, 101)); assert v.orders[i]["queue"] is None and v.on_event(T(3, 98, 1, -1)) == []
    v.on_event(Q(4, 98, 100, bs=7)); assert v.orders[i]["queue"] == 7

def test_crossing_quote_is_adverse_fill():
    v = venue(); v.on_event(Q(0, 99, 101)); v.limit(0, "X", 1, 99, 5); f = v.on_event(Q(2, 97, 98.5)); assert f[0]["px"] == 99 and f[0]["mid"] == 97.75 and f[0]["why"] == "quote crossed"

def test_post_only_cancel_race_taker_stale():
    v = venue(); v.on_event(Q(0, 99, 101)); v.limit(0, "X", 1, 100.5, 1); v.on_event(Q(.5, 99, 100.4)); v.on_event(Q(2, 99, 101)); assert v.log[-1]["why"] == "post-only would cross"
    i = v.limit(2, "X", 1, 100, 1); v.on_event(Q(4, 99, 101)); v.cancel(4, i); assert len(v.on_event(T(4.5, 100, 1, -1))) == 1                 # hit while the cancel is in flight
    v = venue(taker_bp=5); v.on_event(Q(0, 99, 101)); v.take(0, "X", 1, 15); v.on_event(Q(.9, 99, 102, az=4)); f = v.on_event(Q(1.5, 99, 200)); assert f[0]["px"] == 102 and f[0]["qty"] == 4 and np.isclose(f[0]["fee"], 408 * 5e-4) and "displayed" in v.log[-1]["why"]
    v.take(2, "X", 1, 1, worst_px=150); v.on_event(Q(3.5, 99, 101)); assert v.log[-1]["why"] == "price moved past limit"
    v = venue(max_age=2); v.on_event(Q(0, 99, 101)); v.take(5, "X", 1, 1); assert v.on_event(Q(9, 99, 101)) == [] and "stale" in v.log[-1]["why"]
    with pytest.raises(ValueError): v.on_event(Q(1, 99, 101))
    with pytest.raises(ValueError): v.on_event(Q(10, 101, 101))

def _bot(): 
    sys.path.insert(0, str(pathlib.Path(K.__file__).parent.parent / "assets")); import example_bot; return example_bot

def test_example_runs():
    p = pathlib.Path(K.__file__).parent.parent / "assets" / "example_bot.py"; r = subprocess.run([sys.executable, str(p)], capture_output=True, text=True); assert r.returncode == 0, r.stdout + r.stderr

def test_restart_anywhere(tmp_path):
    X = _bot(); ev = [{**e, "ts": round(e["ts"], 0)} for e in X.feed(3000, 3)]             # many equal timestamps
    whole = X.make().run(ev)
    for j, cut in enumerate((1, 500, 1501, 2999)):
        p = str(tmp_path / f"{j}.db"); a = X.make(p).run(ev[:cut]); a.store.db.close(); b = X.make(p).run(ev); assert abs(b.ledger.equity() - whole.ledger.equity()) < 1e-9
        n, s = b.store.db.execute("select count(*) from fills").fetchone()[0], b.store.db.execute("select sum(json_extract(body,'$.qty')*json_extract(body,'$.side')) from fills").fetchone()[0]; assert n == len(whole.fills) and abs(s - whole.ledger.pos["X"]) < 1e-9; b.store.db.close()

def test_stale_and_limit():
    X = _bot(); e = K.Engine(X.Maker(), K.Ledger(1e4), venue(latency=.1), needs=["X", "Y"], max_age=5); e.step(Q(0, 99, 101)); assert not e.venue.orders and e.count["stale"] == 1       # Y missing
    e.step(Q(1, 50, 51, s="Y")); e.step(Q(2, 99, 101)); assert len(e.venue.orders) == 2; e.step(Q(9, 99, 101)); assert all(o["cancel_at"] for o in e.venue.open())
    h = K.Engine(X.Maker(), K.Ledger(1e4), venue(latency=.1), max_age=2, needs=["X"], max_gross=100); h.step(Q(0, 99, 101)); h.step(T(1, 98, 50, -1)); h.step(Q(2, 99, 101)); assert "over limit" in h.halted
    h.step(Q(3, 99, 101)); assert not h.venue.open()

def test_no_network_or_keys():
    s = pathlib.Path(K.__file__).read_text(); assert not any(w in s for w in ("import requests", "urllib", "websocket", "http", "socket", "PRIVATE", "os.environ", "sign("))

def test_feed_health():
    h = A.feed_health([0, 1, 2, 12, 13], [0, .5, 1.9, 11, 12.9], [1, 2, 3, 6, 5], stale_after=5); assert h["gap_max"] == 10 and np.isclose(h["stale_share_of_time"], 5 / 13) and h["missed_messages"] == 2 and h["out_of_order"] == 1

def test_cross_venue():
    g = A.cross_venue_gap_bp(100.1, 100.0, .999, 1.0); assert abs(g["raw_bp"] - 10) < .1 and abs(g["real_bp"]) < .1 and np.isclose(g["raw_bp"], g["real_bp"] + g["currency_bp"])

def test_reconcile():
    a = pd.DataFrame({"ts": [1, 5, 9], "sym": "X", "side": [1, -1, 1], "px": [100, 101, 100], "qty": 1.}); b = a.iloc[:2].assign(ts=[1.5, 5], px=[100.1, 101]); r = A.reconcile(a, b); assert (r["matched"], r["only_live"], r["only_replay"]) == (2, 1, 0) and r["detail"]["px_diff_bp"][0] < 0
    assert A.reconcile(a.iloc[:0], b)["only_replay"] == 2

def test_confidence_sequence():
    X = RNG(1).standard_t(5, (1500, 400)); cs = np.mean([A.confidence_sequence(x)["first_significant"] is not None for x in X]); n = np.arange(1, 401); m = X.cumsum(1) / n; t = m / np.sqrt(((X ** 2).cumsum(1) / n - m ** 2) / np.maximum(n - 1, 1)) 
    peek = (np.abs(t[:, 19:]) > stats.t.ppf(.975, n[19:] - 1)).any(1).mean(); pw = np.mean([A.confidence_sequence(x + .4)["first_significant"] is not None for x in X[:200]]); print("@ peeking daily: false alarms sequence/t-test, power", cs, peek, pw); assert cs < .06 and peek > .25 and pw > .95

def test_live_vs_backtest():
    b = RNG(2).normal(.001, .01, 1000); p = [A.live_vs_backtest(RNG(i).normal(.001, .01, 60), b, reps=1000)["p_this_bad"] for i in range(300)]; print("@ live vs backtest false alarms", np.mean(np.array(p) < .05)); assert np.mean(np.array(p) < .05) < .1 and A.live_vs_backtest(RNG(1).normal(-.004, .01, 60), b)["p_this_bad"] < .01

def test_triage():
    r = RNG(3); h = pd.DataFrame({"latency": r.normal(100, 5, 30), "spread": r.normal(4, .3, 30), "markout": r.normal(.5, .1, 30)}); L = {"markout": "fills", "spread": "market", "latency": "feed"}
    a = A.triage(h, pd.Series({"latency": 900, "spread": 4, "markout": -2}), L); assert a["look_first_at"] == "feed" and len(a["flags"]) == 2 and A.triage(h, h.iloc[0], L)["look_first_at"] is None and A.triage(h, pd.Series({"spread": 4, "markout": .5}), L)["look_first_at"] == "feed"

def test_outage_without_events():
    X = _bot(); mk = lambda: K.Engine(X.Maker(), K.Ledger(1e4), venue(latency=.1), max_age=5, needs=["X"]); e = mk(); e.step(Q(0, 99, 101)); e.step(Q(1, 99, 101)); assert len(e.venue.orders) == 2
    f = e.venue.on_event; e.step(T(60, 98, 500, -1)); assert not e.fills and not e.venue.orders and e.count["outages"] == 1 and all(o["ended"] == 6.1 and o["why"] == "stale" for o in e.venue.log)   # pulled at 1+5, not at 60
    a, b = mk(), mk(); ev = [Q(0, 99, 101), Q(1, 99, 101), T(60, 98, 500, -1), Q(61, 98, 100), T(63, 98, 500, -1), Q(64, 98, 100)]; ticks = sorted(ev + [{"ts": t + .5, "type": "tick"} for t in range(1, 60)], key=lambda x: x["ts"])
    assert a.run(ev).ledger.equity() == b.run(ticks).ledger.equity() and len(a.fills) == len(b.fills) == 1       # with or without ticks: the same

def test_max_age_mismatch():
    with pytest.raises(ValueError): K.Engine(None, K.Ledger(1), venue(max_age=2), max_age=10)

def test_example_respects_cap():
    X = _bot(); m = X.make(); worst = 0
    for e in X.feed(8000, 5): m.step(e); worst = max(worst, abs(m.ledger.pos.get("X", 0)))
    print("@ example bot max inventory (cap 20)", worst); assert 15 < worst <= 20 + 1e-9 and m.curve and {o["why"] for o in m.venue.log} >= {"price moved"}

def test_closeout_and_store_fills(tmp_path):
    L = K.Ledger(1000); e = K.Engine(None, L, venue(taker_bp=10), max_age=9); e.venue.on_event(Q(0, 99, 101)); L.mark("X", 100); L.fill("X", 1, 2, 100); assert np.isclose(e.closeout(), 1000 - 2 * 1 - 2 * 99 * .001)
    X = _bot(); ev = list(X.feed(3000, 4)); p = str(tmp_path / "a.db"); a = X.make(p).run(ev[:1500]); a.store.db.close(); b = X.make(p).run(ev); n = len(X.make().run(ev).fills); assert len(b.store.fills()) == n > len(b.fills); b.store.db.close()

def test_check_events():
    c = A.check_events([Q(0, 99, 101), T(1, 101, 50, 1), T(2, 101, 0, 1), Q(3, 101, 99), Q(4, 99, 101)]); assert (c["larger_than_displayed"], c["empty_trades"], c["crossed_quotes"], c["trades"]) == (1, 1, 1, 2)
    t = np.cumsum(RNG(1).exponential(1, 5000)); t[3000:] += 200; h = A.feed_health(t); assert h["stale_episodes"] <= 3 and h["longest_gaps"][0][1] > 200 and 8 < h["suggested_max_age"] < 20

def test_timer_feed():
    r = RNG(2); t = np.cumsum(r.normal(12.7, .3, 2000)); h = A.feed_health(t); assert h["feed_type"] == "timer" and 15 < h["suggested_max_age"] < 25
    assert A.feed_health(np.cumsum(r.exponential(2, 2000)))["feed_type"] == "on change" and A.feed_health(np.arange(500) * .1)["feed_type"] == "on change"
