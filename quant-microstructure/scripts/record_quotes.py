"""Record the best bid and ask from a live feed. Standard library only, no exchange built in: --source is the
connection file for the source the user chose (assets/source_template.py, functions feed and quote).
Needed for anything about delay: record_book.py takes snapshots, which are usually too slow for that.

python record_quotes.py --source my_source.py --symbol SYMBOL --every 0 --minutes MINUTES --out quotes.csv

--every has no default: ask the user. 0 = every change, 1 = at most one line a second.
Columns: ts (arrival, your clock), ex_ts (exchange clock, if given), bid, ask. Read with pandas.read_csv."""
import argparse
import json
import os
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from measure_latency import WebSocket, open_feed
from record_book import load_source


def record_quotes(source, symbol, every, minutes, out="quotes.csv", max_mb=500, say=print):
    """Append changes until the time or max_mb is used up; reconnects after a drop and never fills the hole.
    every > 0 keeps the first price that differs once that many seconds have passed."""
    end, n, drops, wait, seen = time.time() + minutes * 60, 0, 0, 1.0, 0
    new = not os.path.exists(out) or os.path.getsize(out) == 0
    with open(out, "a", encoding="utf-8") as f:
        if new:
            f.write("ts,ex_ts,bid,ask\n")
        while time.time() < end and f.tell() < max_mb * 1e6:
            ws, bid, ask, written, at = None, None, None, None, -1e18
            try:
                ws = open_feed(source, symbol, 30)
                while time.time() < end and f.tell() < max_mb * 1e6:
                    d, now = ws.message()
                    q = None if d is None else source.quote(d)
                    if q is None:
                        continue
                    t, b, a = q
                    seen += 1
                    bid, ask = b or bid, a or ask
                    if bid and ask and (bid, ask) != written and now - at >= every:
                        f.write(f"{now:.6f},{f'{t:.6f}' if t else ''},{bid!r},{ask!r}\n")
                        n, wait, written, at = n + 1, 1.0, (bid, ask), now
            except (OSError, ValueError) as e:
                drops += 1
                if seen == 0 and drops >= 3:
                    raise OSError(f"{source.NAME} {symbol}: no data ({e})")
                say(f"feed lost ({e}), trying again in {wait:.0f} s")
                time.sleep(min(wait, max(end - time.time(), 0)))
                wait = min(wait * 2, 60.0)
            finally:
                if ws:
                    ws.close()
    if n == 0:
        raise OSError(f"{source.NAME} {symbol}: no price arrived (wrong symbol, or a quiet market)")
    return {"lines": n, "updates": seen, "drops": drops, "file": os.path.abspath(out)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Record best bid and ask from the source the user chose.")
    p.add_argument("--source", required=True, help="connection file, see assets/source_template.py")
    p.add_argument("--symbol", required=True)
    p.add_argument("--every", type=float, required=True, help="0 = every change, else seconds between lines")
    p.add_argument("--minutes", type=float, required=True)
    p.add_argument("--out", default="quotes.csv")
    p.add_argument("--max-mb", type=float, default=500)
    a = p.parse_args()
    print(record_quotes(load_source(a.source), a.symbol, a.every, a.minutes, a.out, a.max_mb))
