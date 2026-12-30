"""Connections to real sources, used ONLY to test that the recorders cope with different formats. They are not
installed with the skills, and no skill refers to them: the user chooses the source."""
from datetime import datetime
from types import SimpleNamespace as NS
import record_book as rb

J = lambda *a, **k: rb.get_json(*a, **k)                  # looked up at call time, so tests can replace it
ms = lambda t: float(t) / 1e3
pair = lambda side, p="price", q="size": [(x[p], x[q]) for x in side]

def hl_book(s, n):
    d = J("https://api.hyperliquid.xyz/info", body={"type": "l2Book", "coin": s}); return pair(d["levels"][0], "px", "sz"), pair(d["levels"][1], "px", "sz"), ms(d["time"])
def okx_book(s, n):
    i = J("https://www.okx.com/api/v5/public/instruments", {"instType": "SWAP", "instId": s})["data"][0]; m = float(i["ctVal"]) * float(i["ctMult"])
    d = J("https://www.okx.com/api/v5/market/books", {"instId": s, "sz": n})["data"][0]; return [(p[0], float(p[1]) * m) for p in d["bids"]], [(p[0], float(p[1]) * m) for p in d["asks"]], ms(d["ts"])
def deribit_book(s, n):
    d = J("https://www.deribit.com/api/v2/public/get_order_book", {"instrument_name": s, "depth": n})["result"]; return [(p, q / p) for p, q in d["bids"]], [(p, q / p) for p, q in d["asks"]], ms(d["timestamp"])
def bybit_book(s, n):
    d = J("https://api.bybit.com/v5/market/orderbook", {"category": "linear", "symbol": s, "limit": n})
    if d["retCode"]: raise ValueError(d["retMsg"])
    return d["result"]["b"], d["result"]["a"], ms(d["result"]["ts"])
def kraken_book(s, n):
    d = J("https://api.kraken.com/0/public/Depth", {"pair": s, "count": n})
    if d["error"]: raise ValueError(str(d["error"]))
    d = next(iter(d["result"].values())); return d["bids"], d["asks"], None
def poly_book(s, n):
    d = J("https://clob.polymarket.com/book", {"token_id": s}); return pair(d["bids"]), pair(d["asks"]), ms(d["timestamp"])
def binance_book(s, n):
    d = J("https://fapi.binance.com/fapi/v1/depth", {"symbol": s, "limit": next(x for x in (5, 10, 20, 50, 100, 500) if x >= n)}); return d["bids"], d["asks"], ms(d["T"])
def coinbase_book(s, n):
    d = J(f"https://api.exchange.coinbase.com/products/{s}/book", {"level": 2}); return d["bids"], d["asks"], None

two = lambda b, a: (float(b), float(a))
def hl_quote(d): return (ms(d["data"]["time"]), *(x and float(x["px"]) for x in d["data"]["bbo"])) if d.get("channel") == "bbo" else None
def bybit_quote(d): return (ms(d.get("cts", d["ts"])), *(next((float(p) for p, q in d["data"][k] if float(q) > 0), None) for k in "ba")) if "topic" in d else None
def okx_quote(d): return (ms(d["data"][0]["ts"]), *(float(d["data"][0][k][0][0]) if d["data"][0][k] else None for k in ("bids", "asks"))) if "data" in d else None
def coinbase_quote(d): return (datetime.fromisoformat(d["time"].replace("Z", "+00:00")).timestamp(), *two(d["best_bid"], d["best_ask"])) if d.get("type") == "ticker" and "last_size" in d else None
def deribit_quote(d): x = d.get("params", {}).get("data"); return (ms(x["timestamp"]), *two(x["best_bid_price"], x["best_ask_price"])) if d.get("method") == "subscription" else None
def binance_quote(d): return (ms(d["E"]), *two(d["b"], d["a"])) if "E" in d else None

SOURCES = {
    "hyperliquid": (NS(NAME="hyperliquid", book=hl_book, PING=("api.hyperliquid.xyz", "/info", {"type": "exchangeStatus"}), quote=hl_quote, KEEPALIVE=(20, {"method": "ping"}),
                       feed=lambda s: ("wss://api.hyperliquid.xyz/ws", {"method": "subscribe", "subscription": {"type": "bbo", "coin": s}})), "BTC"),
    "binance": (NS(NAME="binance", book=binance_book, PING=("fapi.binance.com", "/fapi/v1/time", None), server_time=lambda d: ms(d["serverTime"]), quote=binance_quote, feed=lambda s: (f"wss://fstream.binance.com/ws/{s.lower()}@bookTicker", None)), "BTCUSDT"),
    "bybit": (NS(NAME="bybit", book=bybit_book, PING=("api.bybit.com", "/v5/market/time", None), server_time=lambda d: float(d["result"]["timeNano"]) / 1e9, quote=bybit_quote, KEEPALIVE=(20, {"op": "ping"}),
                 feed=lambda s: ("wss://stream.bybit.com/v5/public/linear", {"op": "subscribe", "args": [f"orderbook.1.{s}"]})), "BTCUSDT"),
    "okx": (NS(NAME="okx", book=okx_book, PING=("www.okx.com", "/api/v5/public/time", None), server_time=lambda d: ms(d["data"][0]["ts"]), quote=okx_quote, KEEPALIVE=(20, "ping"),
               feed=lambda s: ("wss://ws.okx.com:8443/ws/v5/public", {"op": "subscribe", "args": [{"channel": "bbo-tbt", "instId": s}]})), "BTC-USDT-SWAP"),
    "coinbase": (NS(NAME="coinbase", book=coinbase_book, PING=("api.exchange.coinbase.com", "/time", None), server_time=lambda d: float(d["epoch"]), quote=coinbase_quote,
                    feed=lambda s: ("wss://ws-feed.exchange.coinbase.com", {"type": "subscribe", "product_ids": [s], "channels": ["ticker"]})), "BTC-USD"),
    "kraken": (NS(NAME="kraken", book=kraken_book, PING=("api.kraken.com", "/0/public/Time", None), server_time=lambda d: float(d["result"]["unixtime"]), CLOCK_STEP=1), "XBTUSD"),
    "deribit": (NS(NAME="deribit", book=deribit_book, PING=("www.deribit.com", "/api/v2/public/get_time", None), server_time=lambda d: ms(d["result"]), quote=deribit_quote,
                   feed=lambda s: ("wss://www.deribit.com/ws/api/v2", {"jsonrpc": "2.0", "id": 1, "method": "public/subscribe", "params": {"channels": [f"quote.{s}"]}})), "BTC-PERPETUAL"),
    "polymarket": (NS(NAME="polymarket", book=poly_book), None),
}
