"""Paper-trading engine: ledger, simulated venue, stale-data guard, crash-safe storage.

Standard library only: COPY this file into a new bot project. It has no network code, no keys and
no way to send a real order. Live and replay run through the same Engine.run(), so a strategy can
be re-run on recorded data and compared fill by fill.

Events are dicts in RECEIVE-time order (the clock a real bot has), ts in seconds:
  {"ts", "type": "quote",   "sym", "bid", "bsz", "ask", "asz"}
  {"ts", "type": "trade",   "sym", "px", "qty", "side"}     side +1 buyer aggressor, -1 seller
  {"ts", "type": "funding", "sym", "rate"}                  paid by longs on mark, this instant
  {"ts", "type": "fx",      "ccy", "usd"}                   USD value of a quote currency
  {"ts", "type": "tick"}                                    optional: time passes, nothing happened
"""
import json
import math
import random
import sqlite3


class Ledger:
    """Cash and positions in several quote currencies, with P&L split into parts that add up:
    edge (fill price vs mid), price (mid moves while holding), fees, funding, fx (USDC/USDT vs USD).
    check() recomputes equity from cash and positions; a mismatch is a bug, so it raises."""

    PARTS = ("edge", "price", "fees", "funding", "fx")

    def __init__(self, start_usd, quote_ccy=None):
        self.start, self.ccy = float(start_usd), dict(quote_ccy or {})       # sym -> quote currency
        self.cash, self.fx = {"USD": float(start_usd)}, {"USD": 1.0}
        self.pos, self.mid, self.pnl = {}, {}, dict.fromkeys(self.PARTS, 0.0)

    def _c(self, sym):
        return self.ccy.get(sym, "USD")

    def set_fx(self, ccy, usd):
        if ccy in self.fx:
            held = self.cash.get(ccy, 0.0) + sum(q * self.mid[s] for s, q in self.pos.items() if self._c(s) == ccy)
            self.pnl["fx"] += held * (usd - self.fx[ccy])
        self.fx[ccy] = float(usd)

    def mark(self, sym, mid):
        q = self.pos.get(sym, 0.0)
        if q:
            self.pnl["price"] += q * (mid - self.mid[sym]) * self.fx[self._c(sym)]
        self.mid[sym] = float(mid)

    def fill(self, sym, side, qty, px, fee=0.0):
        """side +1 buy / -1 sell, fee in quote currency (negative = rebate). mark() must have run."""
        c = self._c(sym)
        if c not in self.fx:
            raise ValueError(f"no USD rate for {c}: set_fx first (do not assume 1.0)")
        u, d = self.fx[c], side * qty
        self.cash[c] = self.cash.get(c, 0.0) - d * px - fee
        self.pos[sym] = self.pos.get(sym, 0.0) + d
        if abs(self.pos[sym]) < 1e-12:
            self.pos[sym] = 0.0
        self.pnl["edge"] += d * (self.mid[sym] - px) * u
        self.pnl["fees"] -= fee * u

    def fund(self, sym, rate):
        q = self.pos.get(sym, 0.0)
        if q:
            pay = q * self.mid[sym] * rate
            self.cash[self._c(sym)] -= pay
            self.pnl["funding"] -= pay * self.fx[self._c(sym)]

    def equity(self):
        return sum(v * self.fx[c] for c, v in self.cash.items()) + self.exposure()[1]

    def exposure(self):
        n = [q * self.mid[s] * self.fx[self._c(s)] for s, q in self.pos.items() if q]
        return sum(map(abs, n)), sum(n)                                       # gross, net in USD

    def check(self, tol=1e-6):
        a, b = self.equity(), self.start + sum(self.pnl.values())
        if abs(a - b) > tol * max(1.0, abs(a), self.exposure()[0]):
            raise RuntimeError(f"ledger broken: equity {a} vs start + parts {b}")
        return a


class SimVenue:
    """Pessimistic fills. An order reaches the book `latency` seconds after it is sent and a cancel
    takes as long; until then the order can still be hit. Resting orders queue behind everything
    displayed; they fill when later trades eat the queue, trade through the price, or the opposite
    quote crosses it. Taker orders get the quote in force on ARRIVAL, up to its size. An order that
    arrives when the quote is older than max_age is rejected; one already resting can still be hit
    by a trade, as in reality. latency is ONE WAY and applies to each order and each cancel, so
    cancel-then-replace costs it twice. Give one number, or a list of measured delays: each order and
    cancel then draws one of them (by order number, so a replay gives the same fills).
    max_age: leave None, the Engine sets it.
    Unmodelled: hidden size, your own impact, cancel priority."""

    def __init__(self, latency=0.2, maker_bp=0.0, taker_bp=5.0, max_age=None):
        self.latency, self.maker_bp, self.taker_bp, self.max_age = latency, maker_bp, taker_bp, max_age
        self.book, self.orders, self.log, self.next_id, self.now = {}, {}, [], 1, -math.inf

    def _delay(self, k):
        if isinstance(self.latency, (int, float)):
            return self.latency
        return float(self.latency[random.Random(k).randrange(len(self.latency))])

    def _new(self, **o):
        o.update(id=self.next_id, state="pending", left=o["qty"], active=o["sent"] + self._delay(2 * self.next_id), cancel_at=None, queue=None)
        if o["qty"] <= 0:
            raise ValueError("qty must be positive")
        self.orders[self.next_id] = o
        self.next_id += 1
        return o["id"]

    def limit(self, ts, sym, side, px, qty):
        """Post-only."""
        return self._new(kind="limit", sent=ts, sym=sym, side=side, px=px, qty=qty)

    def take(self, ts, sym, side, qty, worst_px=None):
        """Immediate-or-cancel."""
        return self._new(kind="take", sent=ts, sym=sym, side=side, px=worst_px, qty=qty)

    def cancel(self, ts, oid, why=""):
        """why ("price moved", "inventory", "stale") is stored with the order: always give it."""
        o = self.orders.get(oid)
        if o and o["cancel_at"] is None:
            o["cancel_at"], o["cancel_why"] = max(ts + self._delay(2 * oid + 1), o["active"]), why

    def open(self, sym=None):
        return [o for o in self.orders.values() if sym in (None, o["sym"])]

    def _end(self, o, ts, state, why=""):
        o.update(state=state, ended=ts, why=why)
        self.log.append(dict(o))
        del self.orders[o["id"]]

    def _fill(self, o, ts, px, qty, out, maker, why):
        b = self.book[o["sym"]]
        o["left"] -= qty
        out.append({"ts": ts, "id": o["id"], "sym": o["sym"], "side": o["side"], "px": px, "qty": qty, "maker": maker, "why": why,
                    "mid": (b["bid"] + b["ask"]) / 2, "fee": px * qty * (self.maker_bp if maker else self.taker_bp) / 1e4,
                    "sent": o["sent"]})
        if o["left"] <= 1e-12:
            o["left"] = 0.0
            self._end(o, ts, "filled")

    def _due(self, ts, out):
        """Arrivals and cancels up to ts, in time order, against the book as it stood then."""
        while True:
            d = [(o["cancel_at"], 0, o["id"]) for o in self.orders.values() if o["cancel_at"] is not None and o["cancel_at"] <= ts]
            d += [(o["active"], 1, o["id"]) for o in self.orders.values() if o["state"] == "pending" and o["active"] <= ts]
            if not d:
                return
            t, what, i = min(d)
            o, b = self.orders[i], self.book.get(self.orders[i]["sym"])
            if what == 0:
                self._end(o, t, "cancelled", o.get("cancel_why", ""))
            elif b is None or (self.max_age is not None and t - b["ts"] > self.max_age):
                self._end(o, t, "rejected", "stale or missing quote")
            elif o["kind"] == "limit":
                if (o["side"] > 0 and o["px"] >= b["ask"]) or (o["side"] < 0 and o["px"] <= b["bid"]):
                    self._end(o, t, "rejected", "post-only would cross")
                else:
                    o["state"] = "open"
                    self._requeue(o, b)
            else:
                px, size = (b["ask"], b["asz"]) if o["side"] > 0 else (b["bid"], b["bsz"])
                if o["px"] is not None and o["side"] * (px - o["px"]) > 0:
                    self._end(o, t, "cancelled", "price moved past limit")
                    continue
                q = min(o["left"], size)
                if q > 0:
                    self._fill(o, t, px, q, out, False, "take")
                if i in self.orders:
                    self._end(o, t, "cancelled", "not enough displayed size")

    @staticmethod
    def _requeue(o, b):
        px, size = (b["bid"], b["bsz"]) if o["side"] > 0 else (b["ask"], b["asz"])
        if o["px"] == px:                         # joining, or our level just became the best one
            o["queue"] = size if o["queue"] is None else min(o["queue"], size)
        elif o["side"] * (o["px"] - px) > 0:      # alone in front
            o["queue"] = 0.0

    def on_event(self, e):
        """Returns fills caused by this event or by orders arriving before it."""
        ts, out = e["ts"], []
        if ts < self.now:
            raise ValueError("events out of order: sort by receive time")
        self.now = ts
        self._due(ts, out)
        s = e.get("sym")
        if e["type"] == "quote":
            if not 0 < e["bid"] < e["ask"]:
                raise ValueError(f"crossed or empty quote: {e}")
            b = self.book[s] = {k: e[k] for k in ("ts", "bid", "bsz", "ask", "asz")}
            for o in [o for o in self.open(s) if o["state"] == "open"]:
                far, size = (b["ask"], b["asz"]) if o["side"] > 0 else (b["bid"], b["bsz"])
                if o["side"] * (o["px"] - far) >= 0:
                    self._fill(o, ts, o["px"], min(o["left"], size) or o["left"], out, True, "quote crossed")
                else:
                    self._requeue(o, b)
        elif e["type"] == "trade" and s in self.book:
            left = {1: e["qty"], -1: e["qty"]}
            hit = [o for o in self.open(s) if o["state"] == "open" and o["side"] == -e["side"] and o["side"] * (o["px"] - e["px"]) >= 0]
            for o in sorted(hit, key=lambda o: (-o["side"] * o["px"], o["active"])):
                avail = left[o["side"]]
                if o["px"] == e["px"]:
                    if o["queue"] is None:
                        continue
                    eat = min(o["queue"], avail)
                    o["queue"] -= eat
                    avail -= eat
                q = min(o["left"], avail)
                if q > 0:
                    left[o["side"]] -= q
                    self._fill(o, ts, o["px"], q, out, True, "trade")
        return out


class Store:
    """SQLite log plus one state row, written in one transaction: after a crash the bot resumes
    from a state that matches its logged fills exactly."""

    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.executescript("""PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS fills(ts REAL, body TEXT);
            CREATE TABLE IF NOT EXISTS orders(ts REAL, body TEXT);
            CREATE TABLE IF NOT EXISTS equity(ts REAL PRIMARY KEY, equity REAL, body TEXT);
            CREATE TABLE IF NOT EXISTS state(k INTEGER PRIMARY KEY CHECK(k=1), body TEXT);""")

    def commit(self, state, fills, orders, eq):
        with self.db:
            self.db.executemany("INSERT INTO fills VALUES(?,?)", [(f["ts"], json.dumps(f)) for f in fills])
            self.db.executemany("INSERT INTO orders VALUES(?,?)", [(o["ended"], json.dumps(o)) for o in orders])
            self.db.execute("INSERT OR REPLACE INTO equity VALUES(?,?,?)", eq)
            self.db.execute("INSERT OR REPLACE INTO state VALUES(1,?)", (json.dumps(state),))

    def fills(self):
        """Every fill since the start, across restarts (Engine.fills holds only this run's)."""
        return [json.loads(b) for b, in self.db.execute("SELECT body FROM fills ORDER BY rowid")]

    def load(self):
        r = self.db.execute("SELECT body FROM state").fetchone()
        return json.loads(r[0]) if r else None


class Engine:
    """strategy needs: on_event(event, engine), called only while every symbol in `needs` is
    fresh; and a JSON-able `state` dict holding EVERYTHING it remembers (otherwise a restart
    silently changes behaviour). on_stale(ts, engine) is optional; default cancels all orders.

    An outage is noticed even when nothing at all arrives: the cancels are dated max_age after the
    last quote, exactly when a live watchdog would send them, so replay and live agree. max_age has
    no default: feed_health(quote_times)["suggested_max_age"]. curve: [(ts, equity)]."""

    def __init__(self, strategy, ledger, venue, max_age, store=None, needs=(), max_gross=None, save_every=60.0):
        if venue.max_age is None:
            venue.max_age = max_age
        elif venue.max_age != max_age:
            raise ValueError("venue.max_age differs from the engine's: leave the venue's unset")
        self.curve = []
        self.s, self.ledger, self.venue, self.store = strategy, ledger, venue, store
        self.needs, self.max_age, self.max_gross, self.save_every = list(needs), max_age, max_gross, save_every
        self.fills, self.halted, self.last_ts, self.saved_at, self.count = [], None, -math.inf, -math.inf, {"events": 0, "stale": 0}
        self.same_ts, self.resume_ts, self.resume_n = 0, -math.inf, 0
        self._f, self._o = 0, 0
        st = store.load() if store else None
        if st:
            self._restore(st)

    def fresh(self, ts):
        b = self.venue.book
        return all(s in b and ts - b[s]["ts"] <= self.max_age for s in self.needs)

    def run(self, events):
        """After a restart, pass the recording again (or its tail): processed events are skipped."""
        for e in events:
            if e["ts"] < self.resume_ts:
                continue
            if e["ts"] == self.resume_ts and self.resume_n > 0:
                self.resume_n -= 1                           # several events can share a timestamp
                continue
            self.step(e)
        self.save()
        return self

    def step(self, e):
        v, L = self.venue, self.ledger
        self.count["events"] += 1
        if self.needs and all(s in v.book for s in self.needs):
            dead = min(v.book[s]["ts"] for s in self.needs) + self.max_age
            if self.last_ts < dead < e["ts"]:
                self.count["outages"] = self.count.get("outages", 0) + 1
                self._stale(dead)
        fills = v.on_event(e)
        if e["type"] == "fx":
            L.set_fx(e["ccy"], e["usd"])
        # each fill is marked at the mid in force when it happened (after a crossing quote, the new
        # one), so being run over shows up as negative edge instead of hiding in "price"
        for f in fills:
            L.mark(f["sym"], f["mid"])
            L.fill(f["sym"], f["side"], f["qty"], f["px"], f["fee"])
            self.fills.append(f)
        if e["type"] == "quote":
            L.mark(e["sym"], (e["bid"] + e["ask"]) / 2)
        elif e["type"] == "funding" and e["sym"] in L.mid:
            L.fund(e["sym"], e["rate"])
        self.same_ts = self.same_ts + 1 if e["ts"] == self.last_ts else 1
        self.last_ts = e["ts"]
        L.check()
        if self.max_gross and not self.halted and L.exposure()[0] > self.max_gross:
            self.halted = f"gross {L.exposure()[0]:.0f} over limit at {e['ts']}"
        if self.halted:
            for o in v.open():
                v.cancel(e["ts"], o["id"], "halted")
        elif self.fresh(e["ts"]):
            self.s.on_event(e, self)
        else:
            self.count["stale"] += 1
            self._stale(e["ts"])
        if e["ts"] - self.saved_at >= self.save_every:
            self.save()

    def _stale(self, ts):
        if hasattr(self.s, "on_stale"):
            self.s.on_stale(ts, self)
        else:
            for o in self.venue.open():
                self.venue.cancel(ts, o["id"], "stale")

    def closeout(self):
        """Equity if every position were closed now as a taker at the last quote: the honest total."""
        L, eq = self.ledger, self.ledger.equity()
        for s, q in L.pos.items():
            if q:
                b, u = self.venue.book[s], L.fx[L._c(s)]
                px = b["bid"] if q > 0 else b["ask"]
                eq -= (q * (L.mid[s] - px) + abs(q) * px * self.venue.taker_bp / 1e4) * u
        return eq

    def save(self):
        self.saved_at = self.last_ts
        if self.ledger.mid:
            self.curve.append((self.last_ts, self.ledger.equity()))
        if not self.store or self.last_ts == -math.inf:
            return
        L, v = self.ledger, self.venue
        st = {"last_ts": self.last_ts, "same_ts": self.same_ts, "strategy": self.s.state, "halted": self.halted, "count": self.count,
              "ledger": {k: getattr(L, k) for k in ("start", "ccy", "cash", "fx", "pos", "mid", "pnl")},
              "venue": {"book": v.book, "orders": list(v.orders.values()), "next_id": v.next_id}}
        self.store.commit(st, self.fills[self._f:], v.log[self._o:], (self.last_ts, L.equity(), json.dumps(L.pnl)))
        self._f, self._o = len(self.fills), len(v.log)

    def _restore(self, st):
        for k, x in st["ledger"].items():
            setattr(self.ledger, k, x)
        self.venue.book, self.venue.next_id = st["venue"]["book"], st["venue"]["next_id"]
        self.venue.orders = {o["id"]: o for o in st["venue"]["orders"]}
        self.venue.now = self.last_ts = self.resume_ts = self.saved_at = st["last_ts"]
        self.same_ts = self.resume_n = st["same_ts"]
        self.s.state, self.halted, self.count = st["strategy"], st["halted"], st["count"]
