"""Latency: what a delay costs, the tester against a local server with a known delay and clock error, and the recorder"""
import base64, hashlib, http.server, json, socket, struct, threading, time, warnings
import numpy as np, pandas as pd, pytest
import latency as la, measure_latency as ml, record_quotes as rq, paper_core as K, example_sources as ex
from types import SimpleNamespace as NS

def market(seed=0, n=200000, dt=.05, vol=.05):
    r = np.random.default_rng(seed); t = np.arange(n) * dt; return r, t, 10000 * np.exp(np.cumsum(r.standard_normal(n)) * vol / 1e4)

def test_delay_cost_known_drift():
    # price keeps going 4 bp in the signal's direction during the 2 s after each signal
    r, t, m = market(); d = np.arange(100, 9900, 20.) + .001; s = r.choice([-1, 1], len(d)); push = np.zeros(len(t))
    for x, y in zip(d, s): i = np.searchsorted(t, x); push[i:i + 40] += y * 4 / 40
    c = la.delay_cost(t, m * np.exp(np.cumsum(push) / 1e4), d, s, delays=(.5, 1, 2, 5)); assert np.allclose(c.cost_bp, [1, 2, 4, 4], atol=.12) and (c.low < c.cost_bp).all() and (c.orders == len(d)).all()
    assert abs(la.delay_budget(c, 3) - 1.5) < .1 and la.delay_budget(c, 50) == np.inf and la.delay_budget(c, -1) == 0

def test_delay_cost_no_signal_is_not_a_cost():
    out = 0
    for k in range(60):
        r, t, m = market(k, 40000); d = np.sort(r.uniform(0, 1900, 150)); s = np.repeat(r.choice([-1, 1], 30), 5)
        c = la.delay_cost(t, m, d, s, delays=(1,), block=60).iloc[0]; out += not c.low <= 0 <= c.high
    assert out <= 9                                                    # 5% expected

def test_orders_at_the_end_are_dropped_and_slow_quotes_warn():
    _, t, m = market(1, 2000)
    assert la.delay_cost(t, m, [50, 99.5], [1, 1], delays=(1,)).orders.iloc[0] == 1
    with pytest.warns(UserWarning, match="slower than the shortest delay"): la.delay_cost(np.arange(100) * 5., np.full(100, 100.), [50], [1], delays=(.1,))

def test_stale_quotes():
    t = np.arange(0, 1000, .1); m = np.where(t % 10 < 5, 100., 101.); q = la.stale_quote_risk(t, m - .1, m + .1, delays=(.5, 1))       # 1% jumps every 5 s
    assert np.allclose(q.share, [.05, .1], atol=.005) and np.allclose(q.loss_bp, 90, atol=1.5) and np.allclose(q.move_bp, [10, 20], atol=1)
    q = la.stale_quote_risk(t, np.full(len(t), 99.), np.full(len(t), 101.)); assert (q.share == 0).all() and (q.loss_bp == 0).all()

def test_order_log():
    x = la.order_latency(decided=[0, 10, 20], sent=[.01, 10.01, 20.01], filled=[.11, 10.31, np.nan]); assert abs(x.loc["decided to sent", "median"] - 10) < 1e-6 and abs(x.loc["sent to filled", "average"] - 200) < 1e-6 and x.loc["total: decided to filled", "orders"] == 2
    assert la.order_latency(a=[1, 2], b=[.5, 3])["negative"].iloc[0] == .5
    x = la.order_latency(a=pd.to_datetime(["2026-01-01 00:00:00"]), b=pd.to_datetime(["2026-01-01 00:00:00.250"])); assert abs(x["median"].iloc[0] - 250) < 1e-3

class Slow(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"; seen = 0
    def do_GET(self):
        Slow.seen += 1; time.sleep(.03); b = json.dumps({"t": time.time() + 7}).encode(); time.sleep(.03)
        self.send_response(503 if Slow.seen == 4 else 200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def log_message(self, *a): pass

def test_ping_finds_delay_and_clock(monkeypatch):
    import http.client
    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Slow); threading.Thread(target=s.serve_forever, daemon=True).start(); real = time.sleep; monkeypatch.setattr(ml.time, "sleep", lambda x: real(min(x, .05)))
    p = ml.ping(NS(NAME="test", PING=("x", "/", None), server_time=lambda d: d["t"], CLOCK_STEP=0), 12, .001, conn=lambda: http.client.HTTPConnection("127.0.0.1", s.server_port, timeout=5)); s.shutdown()
    z = ml.summary(p["request"]); assert 58 < z["median"] < 100 and abs(p["clock_offset"] - 7) < .03 and p["failed"] == 1 and len(p["connect"]) == 2 and p["clock_error"] >= .029
    with pytest.raises(OSError): ml.ping(NS(NAME="test", PING=("x", "/", None)), 5, .001, conn=lambda: http.client.HTTPConnection("127.0.0.1", 9, timeout=.2))

def feed(messages, pause=.02):
    """a tiny websocket server that sends these messages, then closes"""
    s = socket.socket(); s.bind(("127.0.0.1", 0)); s.listen(5)
    def run():
        while True:
            try: c, _ = s.accept()
            except OSError: return
            h = b""
            while b"\r\n\r\n" not in h: h += c.recv(4096)
            key = next(x.split(b": ")[1] for x in h.split(b"\r\n") if x.lower().startswith(b"sec-websocket-key")); ok = base64.b64encode(hashlib.sha1(key + b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11").digest())
            c.sendall(b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: " + ok + b"\r\n\r\n")
            c.sendall(b"\x89\x02hi")                                          # a ping: must be answered, not returned
            for m in messages:
                b = json.dumps(m() if callable(m) else m).encode(); n = len(b); c.sendall(b"\x81" + (bytes([n]) if n < 126 else b"\x7e" + struct.pack(">H", n)) + b); time.sleep(pause)
            c.close()
    threading.Thread(target=run, daemon=True).start(); return s, f"ws://127.0.0.1:{s.getsockname()[1]}/x"

def test_feed_age():
    s, url = feed([{"hello": 1}] + [lambda: {"t": time.time() - .5 + 7, "pad": "x" * 300}] * 20); r = None
    a = ml.feed_age(NS(NAME="test", feed=lambda y: (url, None), quote=lambda d: (d["t"], None, None) if "t" in d else None), "S", .25, 7.); s.close(); z = ml.summary(a["feed"]); assert 495 < z["median"] < 560 and z["n"] >= 5

def test_quote_recorder(tmp_path, monkeypatch):
    src = lambda u: NS(NAME="test", feed=lambda y: (u, {"subscribe": y}), quote=lambda d: (d["t"], d.get("b"), d.get("a")) if "t" in d else None); real = time.sleep; monkeypatch.setattr(rq.time, "sleep", lambda x: real(min(x, .02)))
    s, url = feed([{"sub": 1}, {"t": 5, "b": 99., "a": 101.}, {"t": 6, "b": 99., "a": 101.}, {"t": 7, "a": 102.}]); f = tmp_path / "q.csv"
    r = rq.record_quotes(src(url), "S", 0, .01, str(f), say=lambda x: None); s.close(); d = pd.read_csv(f)
    assert r["drops"] >= 1 and r["lines"] == len(d) and r["updates"] >= 3 and d.iloc[:2][["ex_ts", "bid", "ask"]].values.tolist() == [[5, 99, 101], [7, 99, 102]] and d.ts.is_monotonic_increasing
    with pytest.raises(OSError): rq.record_quotes(src("ws://127.0.0.1:9/"), "S", 0, .01, str(tmp_path / "x.csv"), say=lambda x: None)

def test_quote_recorder_keeps_the_pace_asked_for(tmp_path):
    k = [0]
    def tick(): k[0] += 1; return {"t": 1, "b": 90. + k[0] / 100, "a": 101.}
    s, url = feed([tick] * 80, .01); f = tmp_path / "q.csv"; src = NS(NAME="t", feed=lambda y: (url, None), quote=lambda d: (d["t"], d["b"], d["a"]))
    r = rq.record_quotes(src, "S", .2, .01, str(f), say=lambda x: None); s.close(); d = pd.read_csv(f); assert 2 <= len(d) <= 5 and d.ts.diff().min() >= .2 and r["updates"] > 5 * r["lines"]
    with pytest.raises(TypeError): rq.record_quotes(src, "S")

def test_whole_book_at_every_change(tmp_path, monkeypatch):
    import record_book as rb, trade_costs as tc
    from pathlib import Path
    t = rb.load_source(Path(__file__).resolve().parents[1] / "quant-microstructure/assets/source_template.py"); real = time.sleep; monkeypatch.setattr(rb.time, "sleep", lambda x: real(min(x, .02)))
    m = lambda q, b, a, **k: {"seq": q, "time": q * 1000, "levels": {"b": b, "a": a}, **k}
    s, url = feed([{"ok": 1}, m(1, [["99", "1"], ["98", "2"]], [["101", "1"]], first=True), m(2, [["99", "0"]], []), m(3, [["97", "0"]], []), m(4, [], [["100.5", "3"]]), m(9, [["99", "7"]], [])])        # 3 changes nothing, 9 comes after a gap
    src = NS(NAME="t", book_feed=lambda y: (url, None), book_update=t.book_update); f = tmp_path / "b.jsonl"; r = rb.record_stream(src, "S", .008, out=str(f), say=lambda x: None); s.close(); b = tc.load_books(f)
    assert [(x["bids"][0], x["asks"][0]) for x in b[:3]] == [([99, 1], [101, 1]), ([98, 2], [101, 1]), ([98, 2], [100.5, 3])] and b[0]["ex_ts"] == 1 and r["drops"] >= 1 and [99, 7] not in [x["bids"][0] for x in b] and r["snapshots"] == len(b)
    with pytest.raises(OSError): rb.record_stream(NS(NAME="t", book_feed=lambda y: ("ws://127.0.0.1:9/", None), book_update=t.book_update), "S", .01, out=str(tmp_path / "x.jsonl"), say=lambda x: None)

def test_exchange_messages():
    """as the exchanges send them"""
    M = {"hyperliquid": {"channel": "bbo", "data": {"coin": "BTC", "time": 5000, "bbo": [{"px": "1", "sz": "2", "n": 1}, {"px": "3", "sz": "2", "n": 1}]}}, "binanceusdm": {"E": 5000, "b": "1", "a": "3"}, "bybit": {"topic": "orderbook.1.X", "ts": 5001, "cts": 5000, "data": {"b": [["1", "4"]], "a": [["3", "1"]]}},
         "okx": {"arg": {}, "data": [{"bids": [["1", "2", "0", "1"]], "asks": [["3", "2", "0", "1"]], "ts": "5000"}]}, "coinbase": {"type": "ticker", "last_size": "1", "time": "1970-01-01T00:00:05.000000Z", "best_bid": "1", "best_ask": "3"}, "deribit": {"method": "subscription", "params": {"data": {"timestamp": 5000, "best_bid_price": 1, "best_ask_price": 3}}}}
    M["binance"] = M.pop("binanceusdm")
    for v, d in M.items(): assert ex.SOURCES[v][0].quote(d) == (5, 1, 3) and ex.SOURCES[v][0].quote({"id": 1, "result": {}}) is None, v
    assert ex.SOURCES["bybit"][0].quote({"topic": "x", "ts": 5000, "data": {"b": [], "a": [["3", "0"], ["4", "1"]]}}) == (5, None, 4)

def test_delay_cost_certainty():
    r, t, m = market(3, 40000); d = np.sort(r.uniform(0, 1900, 200)); s = r.choice([-1, 1], 200); w = [np.ptp(la.delay_cost(t, m, d, s, delays=(1,), block=60, conf=c)[["low", "high"]].iloc[0]) for c in (.8, .95, .99)]; assert w[0] < w[1] < w[2]

def test_measured_delays_in_the_paper_bot():
    v = K.SimVenue(latency=[.1, .2, 3.]); d = [v._delay(k) for k in range(3000)]; assert {*d} == {.1, .2, 3.} and abs(d.count(3.) / 3000 - 1 / 3) < .05 and d == [K.SimVenue(latency=[.1, .2, 3.])._delay(k) for k in range(3000)]
    i = [v.limit(0, "X", 1, 99, 1) for _ in range(50)]; [v.cancel(0, k) for k in i]; assert all(v.orders[k]["cancel_at"] >= v.orders[k]["active"] for k in i) and K.SimVenue(latency=.2)._delay(5) == .2
