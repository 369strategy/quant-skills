"""Smallest complete paper bot. Copy this and paper_core.py, then replace feed() and Maker.

python example_bot.py            run the demo feed, stop, resume, and compare with an unbroken run
"""
import math
import pathlib
import random
import sys
import tempfile

sys.path.insert(1, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))   # harmless once paper_core.py sits beside this
from paper_core import Engine, Ledger, SimVenue, Store


def feed(n=20000, seed=1):
    """Stand-in for a websocket. A live feed yields the same dicts, stamped time.time() on receipt,
    and ALSO writes each one to disk: the recording is what makes replay possible."""
    r, ts, m = random.Random(seed), 0.0, 100.0
    yield {"ts": ts, "type": "fx", "ccy": "USDC", "usd": 0.9998}
    for i in range(n):
        ts += r.expovariate(2.0)
        if r.random() < 0.6:
            m *= math.exp(r.gauss(0, 0.0002))
            b = math.floor(m * 100) / 100
            yield {"ts": ts, "type": "quote", "sym": "X", "bid": b, "bsz": r.uniform(1, 50), "ask": round(b + 0.02, 2), "asz": r.uniform(1, 50)}
            last = b
        elif i > 5:
            s = r.choice([-1, 1])
            yield {"ts": ts, "type": "trade", "sym": "X", "px": last if s < 0 else round(last + 0.02, 2), "qty": r.expovariate(0.05), "side": s}
        if i % 5000 == 4999:
            yield {"ts": ts, "type": "funding", "sym": "X", "rate": 0.00001}


class Maker:
    """Joins the best bid and ask with one order each; never more than `cap` units either way.
    Requotes by cancel, wait until it is confirmed, place again: at most one order per side.
    Acts on quotes only: re-quoting right after a trade means standing in front of the jump."""

    def __init__(self, sym="X", cap=20, qty=5):
        self.sym, self.cap, self.qty, self.state = sym, cap, qty, {}

    def on_event(self, e, en):
        if e["type"] != "quote" or e["sym"] != self.sym:
            return
        q, live = en.ledger.pos.get(self.sym, 0.0), {o["side"]: o for o in en.venue.open(self.sym)}
        for side, px in ((1, e["bid"]), (-1, e["ask"])):
            o = live.get(side)
            if o and o["px"] != px:
                en.venue.cancel(e["ts"], o["id"], "price moved")
            elif not o:
                size = min(self.qty, self.cap - side * q)       # room left, or a partial fill breaks the cap
                if size > 1e-9:
                    en.venue.limit(e["ts"], self.sym, side, px, size)


def make(path=None):
    return Engine(Maker(), Ledger(10_000, {"X": "USDC"}), SimVenue(latency=0.2, maker_bp=-0.2), max_age=10, store=Store(path) if path else None, needs=["X"])


if __name__ == "__main__":
    ev = list(feed())
    whole = make().run(ev)
    with tempfile.TemporaryDirectory() as d:
        p = str(pathlib.Path(d) / "paper.db")
        a = make(p).run(ev[:9000])
        a.store.db.close()
        b = make(p).run(ev)                       # a restart sees old events again and skips them
        same = abs(b.ledger.equity() - whole.ledger.equity()) < 1e-6 and len(a.fills) + len(b.fills) == len(whole.fills)
        b.store.db.close()
    print(f"fills {len(whole.fills)}  equity {whole.ledger.check():.2f}  parts", {k: round(v, 2) for k, v in whole.ledger.pnl.items()})
    print("restart gives the same result:", same)
    sys.exit(0 if same else 1)
