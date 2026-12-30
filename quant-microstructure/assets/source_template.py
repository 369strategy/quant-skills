"""Connection to ONE data source: the exchange, broker or data feed the USER chose. Copy this file into the
project, fill in the parts needed from that source's current documentation, delete the rest, then test it:

    python check_source.py --source my_source.py --symbol SYMBOL

Rules: public data, or a program the user is already logged in to (a broker's own local gateway). No keys,
passwords or tokens in this file, and nothing that places orders."""
from record_book import get_json

NAME = "name of the source"


# ---------- order book snapshots (record_book.py)
def book(symbol, depth):
    """Return bids, asks, exchange_time. bids and asks: [price, quantity] pairs, quantity in units of the
    asset (turn contracts or dollars into units here). exchange_time: seconds since 1970, or None.
    Look up fixed things such as the contract size once, before asking for the book. Extra headers the source
    needs (some cut off decimals without one): get_json(url, params, headers={...})."""
    d = get_json("https://api.example.com/book", {"symbol": symbol, "limit": depth})
    return d["bids"], d["asks"], d["time"] / 1e3


# ---------- whole order book at every change (record_book.py --every 0)
def book_feed(symbol):
    """Return the websocket address and the message that subscribes (a dict, or None)."""
    return "wss://stream.example.com/ws", {"op": "subscribe", "channel": "book", "symbol": symbol}


def book_update(message, state):
    """Return None, or (exchange_time or None, bids, asks) with ALL levels known now. `state` is an empty dict
    at each new connection: keep the book in it when the source sends only changes, and raise ValueError when
    its sequence numbers show a missed message, so that the recorder starts again."""
    if "levels" not in message:
        return None
    if message.get("first"):
        state.update(b={}, a={}, seq=message["seq"])
    elif message["seq"] != state["seq"] + 1:
        raise ValueError("missed a message")
    state["seq"] = message["seq"]
    for side in "ba":
        for price, quantity in message["levels"][side]:
            state[side].pop(price, None) if float(quantity) == 0 else state[side].__setitem__(price, quantity)
    return message["time"] / 1e3, state["b"].items(), state["a"].items()


# ---------- live feed of best prices (record_quotes.py and the feed part of measure_latency.py)
def feed(symbol):
    """Return the websocket address and the message that subscribes (a dict, or None)."""
    return "wss://stream.example.com/ws", {"op": "subscribe", "symbol": symbol}


def quote(message):
    """One message, already decoded. Return None if it is not a price update, else
    (exchange_time or None, bid or None, ask or None); None for a side means it did not change."""
    if "bid" not in message:
        return None
    return message["time"] / 1e3, float(message["bid"]), float(message["ask"])


KEEPALIVE = None                      # (seconds, message) if the source closes a silent connection


# ---------- clock and round trip (measure_latency.py)
PING = ("api.example.com", "/time", None)      # host, path, body (None for GET)
CLOCK_STEP = 0.001                             # smallest step of that clock in seconds


def server_time(reply):
    """Exchange time in seconds from the reply to PING, or None if it gives no usable time."""
    return reply["serverTime"] / 1e3
