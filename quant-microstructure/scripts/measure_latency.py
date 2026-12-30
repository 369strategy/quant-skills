"""Measure how far this computer is from an exchange, broker or data feed. Standard library only, no orders.
Nothing is built in: --source is the connection file for the source the user chose
(assets/source_template.py: PING and server_time; feed and quote for the live feed).
RUN IT ON THE MACHINE THE BOT WILL RUN ON: a laptop at home says nothing about a server elsewhere.

python measure_latency.py --source my_source.py --symbol SYMBOL --requests 1000 --feed-seconds 120 --out latency.json

request   time for one question and answer on an open connection (what a REST order needs at least)
connect   opening a new connection (paid again whenever the bot does not keep it open)
feed      age of a price update when it arrives here, corrected for the difference between the clocks
gap       time between price updates

It cannot measure a real order: that adds the exchange's own checks, queue and matching, and any speed
bump. Take that from the bot's log with order_latency() in latency.py."""
import argparse
import base64
import http.client
import json
import os
import pathlib
import socket
import ssl
import struct
import sys
import time
import urllib.parse

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from record_book import load_source


def ping(source, requests=100, every=0.2, conn=None):
    """Round trips on one open connection, and the clock difference (nan if the source gives no time). Seconds."""
    host, path, body = source.PING
    when, res = getattr(source, "server_time", lambda d: None), getattr(source, "CLOCK_STEP", 0.001)
    conn = conn or (lambda: http.client.HTTPSConnection(host, timeout=10))
    data, head = (json.dumps(body) if body else None), {"User-Agent": "latency-check", "Content-Type": "application/json"}
    c, opened, rtt, off, failed = None, [], [], [], 0
    for i in range(requests + 1):
        try:
            if c is None:
                t = time.perf_counter()
                c = conn()
                c.connect()
                opened.append(time.perf_counter() - t)
            w, t = time.time(), time.perf_counter()
            c.request("POST" if body else "GET", path, data, head)
            r = c.getresponse()
            raw = r.read()
            d = time.perf_counter() - t
            if r.status != 200:
                raise OSError(f"HTTP {r.status}")
            if i:                                              # the first one warms the connection up
                rtt.append(d)
                t = when(json.loads(raw))
                off.append(float("nan") if t is None else t + res / 2 - (w + d / 2))
            if r.will_close:
                c.close()
                c = None
        except (OSError, http.client.HTTPException) as e:
            failed += 1
            if c is not None:
                c.close()
            c = None
            if failed >= 5 and failed > len(rtt):
                raise OSError(f"{host}: {failed} requests failed, last: {e}")
            time.sleep(2)
        time.sleep(every)
    if not rtt:
        raise OSError(f"{host}: no answer")
    fast = sorted(range(len(rtt)), key=rtt.__getitem__)[:max(3, len(rtt) // 10)]        # quick answers give the best clock reading
    o = sorted(off[i] for i in fast)
    return {"request": rtt, "connect": opened, "failed": failed, "clock_offset": o[len(o) // 2], "clock_error": min(rtt) / 2 + res / 2}


class WebSocket:
    """Just enough of a WebSocket client to read a public feed."""

    def __init__(self, url, timeout=10, keepalive=None):
        self.keepalive, self.said = keepalive, time.time()
        u = urllib.parse.urlsplit(url)
        tls, port = u.scheme == "wss", u.port or (443 if u.scheme == "wss" else 80)
        self.s = socket.create_connection((u.hostname, port), timeout)
        self.s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        if tls:
            self.s = ssl.create_default_context().wrap_socket(self.s, server_hostname=u.hostname)
        self.buf = b""
        key = base64.b64encode(os.urandom(16)).decode()
        host = u.hostname if port in (80, 443) else f"{u.hostname}:{port}"
        self.s.sendall((f"GET {u.path or '/'} HTTP/1.1\r\nHost: {host}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                        f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\nUser-Agent: latency-check\r\n\r\n").encode())
        while b"\r\n\r\n" not in self.buf:
            self._more()
        head, self.buf = self.buf.split(b"\r\n\r\n", 1)
        if b" 101 " not in head.split(b"\r\n")[0]:
            raise OSError("feed refused: " + head.split(b"\r\n")[0].decode(errors="replace"))

    def _more(self):
        x = self.s.recv(65536)
        if not x:
            raise OSError("feed closed")
        self.buf += x

    def _take(self, n):
        while len(self.buf) < n:
            self._more()
        x, self.buf = self.buf[:n], self.buf[n:]
        return x

    def send(self, data, op=1):
        n, mask = len(data), os.urandom(4)
        size = bytes([128 | n]) if n < 126 else bytes([254]) + struct.pack(">H", n)
        self.s.sendall(bytes([128 | op]) + size + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(data)))

    def read(self):
        """Next text message and the moment its last byte was here."""
        out = b""
        while True:
            a, b = self._take(2)
            n = b & 127
            n = struct.unpack(">H", self._take(2))[0] if n == 126 else struct.unpack(">Q", self._take(8))[0] if n == 127 else n
            x, op = self._take(n), a & 15
            if op == 9:
                self.send(x, 10)
            elif op == 8:
                raise OSError("feed closed by the exchange")
            elif op in (0, 1, 2):
                out += x
                if a & 128:
                    return out, time.time()

    def message(self):
        """Next message decoded, None when it is not JSON (an answer to a keepalive), and its arrival time."""
        if self.keepalive and time.time() - self.said > self.keepalive[0]:
            self.said, m = time.time(), self.keepalive[1]
            self.send((m if isinstance(m, str) else json.dumps(m)).encode())
        raw, now = self.read()
        try:
            return json.loads(raw), now
        except ValueError:
            return None, now

    def close(self):
        self.s.close()


def open_feed(source, symbol, timeout=10, part="feed"):
    """Connected and subscribed. part: which function of the source gives address and message."""
    url, hello = getattr(source, part)(symbol)
    ws = WebSocket(url, timeout, getattr(source, "KEEPALIVE", None))
    if hello is not None:
        ws.send((hello if isinstance(hello, str) else json.dumps(hello)).encode())
    return ws


def feed_age(source, symbol, seconds, clock_offset=0.0):
    """Age of each update on arrival, and the time between updates. Seconds."""
    ws, age, at = open_feed(source, symbol), [], []
    try:
        end = time.time() + seconds
        while time.time() < end:
            try:
                d, now = ws.message()
            except TimeoutError:
                break
            q = None if d is None else source.quote(d)
            if q is not None and q[0]:
                age.append(now + clock_offset - q[0])
                at.append(now)
    finally:
        ws.close()
    if not age:
        raise OSError(f"{source.NAME}: no price update with a time for {symbol} (wrong symbol, a quiet market, or the feed carries no time)")
    return {"feed": age[1:] or age, "gap": [b - a for a, b in zip(at, at[1:])]}      # the first is a stored snapshot


def summary(seconds):
    """Milliseconds."""
    x = sorted(seconds)
    if not x:
        return {"n": 0}
    q = lambda p: round(x[min(int(p * len(x)), len(x) - 1)] * 1e3, 2)
    return {"n": len(x), "median": q(.5), "average": round(sum(x) / len(x) * 1e3, 2), "p90": q(.9), "p99": q(.99), "max": q(1)}


def measure(source, symbol=None, requests=300, feed_seconds=60, every=0.2, clock=None):
    """All of it, in milliseconds, with notes on what the numbers do not show. clock: another source whose
    server_time is finer or more punctual, used only to compare the clocks (there is one true time)."""
    ref, notes = clock or source, []
    p = ping(source, requests, every) if hasattr(source, "PING") else None
    before = p if ref is source else ping(ref, 15, every)
    out = {"source": source.NAME, "symbol": symbol, "time_utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime())}
    if p:
        out.update(request=summary(p["request"]), connect=summary(p["connect"]), failed=p["failed"])
        if out["request"]["n"] < 1000:
            notes.append("p99 rests on few requests: use 1000 or more, at the hours you trade")
    known = before is not None and before["clock_offset"] == before["clock_offset"]
    if known:
        out.update(clock_offset_ms=round(before["clock_offset"] * 1e3, 2), clock_error_ms=round(before["clock_error"] * 1e3, 2))
        if abs(out["clock_offset_ms"]) > 500 + out["clock_error_ms"]:
            notes.append(f"this computer's clock is {abs(out['clock_offset_ms']) / 1e3:.1f} s {'behind' if out['clock_offset_ms'] > 0 else 'ahead'}: synchronise it, or signed orders may be refused and logs will not match the exchange")
    if symbol and feed_seconds > 0 and hasattr(source, "feed"):
        f = feed_age(source, symbol, feed_seconds, before["clock_offset"] if known else 0.0)
        out["gap"] = summary(f["gap"])
        if known:
            drift = ping(ref, 15, every)["clock_offset"] - before["clock_offset"]        # a cheap clock wanders during the test
            out["clock_drift_ms"] = round(drift * 1e3, 2)
            out["feed"] = summary([x + drift * (i + 1) / len(f["feed"]) for i, x in enumerate(f["feed"])])
            notes.append(f"feed age is right to within about {out['clock_error_ms']:.0f} ms, because the two clocks can only be compared that well")
        else:
            notes.append("feed age not given: no clock to compare with. Pass clock=, a source with a precise time")
    else:
        notes.append("live feed not tested")
    notes.append("a real order takes longer: add the exchange's own processing, from the bot's log")
    return {**out, "notes": notes}


if __name__ == "__main__":
    a = argparse.ArgumentParser(description="Measure the delay to the source the user chose (no orders).")
    a.add_argument("--source", required=True, help="connection file, see assets/source_template.py")
    a.add_argument("--clock", help="second connection file with a better clock, if the source's own is coarse or late")
    a.add_argument("--symbol", help="also test the live feed of this market")
    a.add_argument("--requests", type=int, default=300)
    a.add_argument("--every", type=float, default=0.2, help="pause between requests in seconds")
    a.add_argument("--feed-seconds", type=float, default=60)
    a.add_argument("--out")
    a = a.parse_args()
    if a.every < 0.1:
        raise SystemExit("--every must be 0.1 or more, to stay within rate limits")
    r = measure(load_source(a.source), a.symbol, a.requests, a.feed_seconds, a.every, load_source(a.clock) if a.clock else None)
    print(json.dumps(r, indent=1))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(r, f)
