"""Record order book snapshots from any source, to measure real spreads and slippage. Standard library only.
Nothing about any exchange is built in: --source is a small file for the exchange, broker or data feed the
user chose (assets/source_template.py). Test it first with check_source.py.

python record_book.py --source my_source.py --symbols SYMBOL --every SECONDS --minutes MINUTES --out books.jsonl

--every and --minutes have no default: ask the user. --every 0 saves the whole book at every change. One line per snapshot: ts (your clock), ex_ts
(exchange clock, if given), source, sym, bids, asks as [price, quantity in units of the asset], best
first. Read it with load_books() in trade_costs."""
import argparse
import importlib.util
import json
import math
import os
import pathlib
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))


def get_json(url, params=None, body=None, timeout=10, headers=None):
    """GET, or POST when there is a body. For use in source files. headers: extra ones the source asks for."""
    if params:
        url += "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
                                 headers={"User-Agent": "market-data-recorder", "Content-Type": "application/json", **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def load_source(path):
    """The user's connection file as a module."""
    p = pathlib.Path(path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"{p}: write it from assets/source_template.py for the source the user chose")
    spec = importlib.util.spec_from_file_location("source_" + p.stem, p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    if not hasattr(m, "NAME"):
        m.NAME = p.stem
    return m


def snapshot(source, sym, depth):
    """One order book as a dict, best prices first."""
    bids, asks, ex_ts = source.book(sym, depth)
    clean = lambda side, sign: sorted(([float(x[0]), float(x[1])] for x in side if float(x[1]) > 0), key=lambda x: sign * x[0])[:depth]
    return {"ts": round(time.time(), 3), "ex_ts": ex_ts, "source": source.NAME, "sym": sym, "bids": clean(bids, -1), "asks": clean(asks, 1)}


def record(source, symbols, every, minutes, depth=50, out="books.jsonl", max_mb=500, say=print):
    """Append a snapshot of each symbol `every` seconds until the time or max_mb is used up. Failures are
    counted and waited out (longer after a rate limit), never filled in. Stops at once if a symbol does
    not work at all. real_every: the pace really reached; slower than asked means the source cannot keep up."""
    first = [snapshot(source, s, depth) for s in symbols]                # a wrong symbol should fail now, not tomorrow
    t0 = time.time()
    end, n, bad, wait, told, rounds, last = t0 + minutes * 60, 0, 0, 0.0, t0, 0, t0
    with open(out, "a", encoding="utf-8") as f, ThreadPoolExecutor(min(4, len(symbols))) as pool:
        def one(s):
            try:
                return snapshot(source, s, depth)
            except Exception as e:
                return e
        got = first
        while True:
            start = time.time()
            for g in got:
                if isinstance(g, Exception):
                    bad += 1
                    wait = min(max(wait * 2, 60.0 if getattr(g, "code", 0) in (418, 429, 403) else 5.0), 600.0)
                else:
                    f.write(json.dumps(g, separators=(",", ":")) + "\n")
                    n += 1
            f.flush()
            rounds, last = rounds + 1, start
            if not any(isinstance(g, Exception) for g in got):
                wait = 0.0
            if start - told > 600:
                told = start
                say(f"{n} snapshots, {bad} failed, {(end - start) / 60:.0f} minutes left", flush=True)
            if f.tell() > max_mb * 1e6:
                say(f"stopped: {out} reached {max_mb} MB")
                break
            nxt = max(start + wait, t0 + every * (math.floor((time.time() - t0) / every) + 1))
            if nxt >= end:
                break
            time.sleep(max(nxt - time.time(), 0))
            got = list(pool.map(one, symbols))
    return {"snapshots": n, "failed": bad, "real_every": round((last - t0) / max(rounds - 1, 1), 3), "file": os.path.abspath(out)}


def record_stream(source, sym, minutes, depth=50, out="books.jsonl", max_mb=500, say=print):
    """Whole order book at EVERY change, from a live feed: source.book_feed(symbol) and
    source.book_update(message, state). Same file format as record(). After a drop, or when book_update
    raises ValueError (a message was missed), it starts again with an empty state; the hole stays a hole."""
    from measure_latency import open_feed
    end, n, drops, wait, old = time.time() + minutes * 60, 0, 0, 1.0, None
    order = lambda side, sign: [[p, q] for p, q in sorted(((float(p), float(q)) for p, q in side), key=lambda x: sign * x[0]) if q > 0][:depth]
    with open(out, "a", encoding="utf-8") as f:
        while time.time() < end and f.tell() < max_mb * 1e6:
            ws, state = None, {}
            try:
                ws = open_feed(source, sym, 30, "book_feed")
                while time.time() < end and f.tell() < max_mb * 1e6:
                    d, now = ws.message()
                    u = None if d is None else source.book_update(d, state)
                    if u is None:
                        continue
                    b, a = order(u[1], -1), order(u[2], 1)
                    if (b, a) != old and b and a:
                        f.write(json.dumps({"ts": round(now, 6), "ex_ts": u[0], "source": source.NAME, "sym": sym, "bids": b, "asks": a}, separators=(",", ":")) + "\n")
                        n, old, wait = n + 1, (b, a), 1.0
            except (OSError, ValueError) as e:
                drops += 1
                if n == 0 and drops >= 3:
                    raise OSError(f"{source.NAME} {sym}: no order book ({e})")
                say(f"book feed lost ({e}), trying again in {wait:.0f} s")
                time.sleep(min(wait, max(end - time.time(), 0)))
                wait = min(wait * 2, 60.0)
            finally:
                if ws:
                    ws.close()
    if n == 0:
        raise OSError(f"{source.NAME} {sym}: no order book arrived (wrong symbol, or a quiet market)")
    return {"snapshots": n, "drops": drops, "file": os.path.abspath(out)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Record order books from the source the user chose.")
    p.add_argument("--source", required=True, help="connection file, see assets/source_template.py")
    p.add_argument("--symbols", required=True, nargs="+")
    p.add_argument("--every", type=float, required=True, help="seconds between snapshots, as the user asked; 0 = every change (needs book_feed in the source)")
    p.add_argument("--minutes", type=float, required=True, help="how long to record, as the user asked")
    p.add_argument("--depth", type=int, default=50, help="price levels per side; some sources give fewer")
    p.add_argument("--out", default="books.jsonl")
    p.add_argument("--max-mb", type=float, default=500)
    a = p.parse_args()
    if not a.every >= 0 or not math.isfinite(a.minutes):
        p.error("--every must be 0 or more and --minutes a number")
    if a.every == 0:
        if len(a.symbols) > 1:
            p.error("--every 0 takes one symbol; start one recorder per symbol")
        print(record_stream(load_source(a.source), a.symbols[0], a.minutes, a.depth, a.out, a.max_mb))
        sys.exit()
    print(record(load_source(a.source), a.symbols, a.every, a.minutes, a.depth, a.out, a.max_mb))
