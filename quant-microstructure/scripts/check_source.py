"""Test a new connection file before recording for hours. A wrong unit or a swapped side is found here in
seconds, and would otherwise spoil the whole recording.

python check_source.py --source my_source.py --symbol SYMBOL"""
import argparse
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from measure_latency import open_feed, ping
from record_book import load_source, snapshot


def check_source(source, symbol, depth=50, feed_seconds=10):
    """One line per part of the file: ok, a problem, or not there. `look` holds what only a person who knows
    the market can judge: compare price and size with the source's own website."""
    out, look = {}, {}
    if hasattr(source, "book"):
        try:
            a = snapshot(source, symbol, depth)
            time.sleep(1.5)
            b = snapshot(source, symbol, depth)
            raw = source.book(symbol, depth)
            bad = []
            if not a["bids"] or not a["asks"]:
                bad.append("one side is empty")
            else:
                if a["asks"][0][0] <= a["bids"][0][0]:
                    bad.append("best ask is not above best bid: sides swapped?")
                if len(raw[0]) > 1 and len(raw[1]) > 1 and float(raw[0][0][0]) < float(raw[0][-1][0]) and float(raw[1][0][0]) > float(raw[1][-1][0]):
                    look["order"] = "the source lists the worst price first; sorted here, but with a small depth it may cut off the BEST prices"
                look["mid"] = (a["bids"][0][0] + a["asks"][0][0]) / 2
                look["best_bid_and_ask_in_money"] = (round(a["bids"][0][0] * a["bids"][0][1], 2), round(a["asks"][0][0] * a["asks"][0][1], 2))
                look["levels"] = (len(a["bids"]), len(a["asks"]))
            if a["ex_ts"] is not None and abs(a["ex_ts"] - a["ts"]) > 120:
                bad.append(f"exchange time is {a['ex_ts'] - a['ts']:.0f} s off: milliseconds not turned into seconds, or a stale book")
            if a["ex_ts"] is not None and a["ex_ts"] == b["ex_ts"]:
                look["age"] = "the book did not change in 1.5 s: a quiet market, or a slow or cached source"
            out["book"] = "; ".join(bad) or "ok"
        except Exception as e:
            out["book"] = f"{type(e).__name__}: {e}"[:300]
    if hasattr(source, "feed"):
        try:
            ws, n, end = open_feed(source, symbol), 0, time.time() + feed_seconds
            bid = ask = None
            try:
                while time.time() < end:
                    try:
                        d, _ = ws.message()
                    except TimeoutError:
                        break
                    q = None if d is None else source.quote(d)
                    if q:
                        n, bid, ask = n + 1, q[1] or bid, q[2] or ask
            finally:
                ws.close()
            out["feed"] = "no price update arrived" if not n else "a side never arrived" if not (bid and ask) else "best ask is below best bid: sides swapped?" if ask < bid else "ok"
            look["feed_updates_per_second"] = round(n / feed_seconds, 2)
        except Exception as e:
            out["feed"] = f"{type(e).__name__}: {e}"[:300]
    if hasattr(source, "PING"):
        try:
            p = ping(source, 8)
            o = p["clock_offset"]
            out["ping"] = "ok" if o == o and abs(o) < 120 else "ok, but it gives no time" if o != o else f"clock is {o:.0f} s off: wrong unit?"
            look["clock_difference_seconds"] = o
        except Exception as e:
            out["ping"] = f"{type(e).__name__}: {e}"[:300]
    if not out:
        out["file"] = "no book, feed or PING in it"
    return {"ok": all(v.startswith("ok") for v in out.values()), "parts": out, "look": look}


if __name__ == "__main__":
    a = argparse.ArgumentParser(description="Test a connection file.")
    a.add_argument("--source", required=True)
    a.add_argument("--symbol", required=True)
    a.add_argument("--depth", type=int, default=50)
    a = a.parse_args()
    r = check_source(load_source(a.source), a.symbol, a.depth)
    for k, v in {**r["parts"], **r["look"]}.items():
        print(f"{k}: {v}")
    print("READY" if r["ok"] else "NOT READY")
    sys.exit(not r["ok"])
