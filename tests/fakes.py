"""Test doubles: deterministic synthetic candles and a ccxt-like exchange."""

import math

import numpy as np
import pandas as pd


def make_ticks(n_bars: int, ticks_per_bar: int = 6, seed: int = 7, start: float = 100.0) -> list[list[float]]:
    """Intrabar price paths: each bar opens at the previous close; some bars wick down or up."""
    rng = np.random.default_rng(seed)
    bars = []
    price = start
    for _ in range(n_bars):
        path = [price]
        for _ in range(ticks_per_bar - 1):
            price *= math.exp(rng.normal(0.0002, 0.006))
            path.append(price)
        if rng.random() < 0.08:  # a wick mid-bar that recovers
            k = int(rng.integers(1, ticks_per_bar - 1))
            path[k] *= 0.97 if rng.random() < 0.6 else 1.03
        bars.append(path)
        price = path[-1]
    return bars


def bars_frame(ticks: list[list[float]], period: int, t0: int = 1_700_000_000) -> pd.DataFrame:
    """Final OHLCV bars of a tick path; ``t0`` is aligned down to the period."""
    t0 -= t0 % period
    rows = []
    for i, path in enumerate(ticks):
        rows.append((t0 + i * period, path[0], max(path), min(path), path[-1], 100.0 + i % 7))
    return pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])


class FakeFundingExchange:
    """ccxt-like funding history: ``settlements`` are ``(ms stamp, rate)``, published once ``clock()`` passes them.

    ``newest_page``: like a venue with shallow history, ``since`` is ignored and
    the newest ``limit`` settlements come back. ``fail`` raises on every fetch.
    ``interval_ms``: like ccxt's Bybit, a page holds only stamps before
    ``since + limit * interval_ms``. ``max_calls``: a fetch beyond it raises, so a
    pager that never stops fails instead of hanging.
    """

    id = "fake"

    def __init__(self, settlements, clock=None, market="TKN/QUOTE:QUOTE", newest_page=False, has=True,
                 fail=None, extra=None, interval_ms=None, max_calls=None) -> None:
        self.settlements = sorted(settlements)
        self.clock = clock or (lambda: float("inf"))
        self.market = market
        self.newest_page = newest_page
        self.has = {"fetchFundingRateHistory": has}
        self.fail = fail
        self.extra = extra or []  # raw rows added to every page (malformed, future)
        self.interval_ms = interval_ms
        self.max_calls = max_calls
        self.calls: list[tuple] = []

    def load_markets(self):
        return {self.market: {"swap": True}}

    def fetch_funding_rate_history(self, symbol, since=None, limit=100):
        self.calls.append((symbol, since, limit))
        if self.max_calls is not None and len(self.calls) > self.max_calls:
            raise AssertionError(f"more than {self.max_calls} funding requests")
        if self.fail is not None:
            raise self.fail
        published = [s for s in self.settlements if s[0] / 1000 <= self.clock()]
        if self.newest_page:
            rows = published[-limit:]
        else:
            rows = [s for s in published if since is None or s[0] >= since][:limit]
            if self.interval_ms is not None and since is not None:
                rows = [s for s in rows if s[0] < since + limit * self.interval_ms]
        out = [{"symbol": symbol, "timestamp": ms, "fundingRate": rate} for ms, rate in rows]
        return out + list(self.extra)


class FakeExchange:
    """ccxt-like ``fetch_ohlcv`` over a tick path, as of ``clock()``.

    Closed bars come back complete; the bar still forming comes back with the
    high, low and close of the ticks seen so far, like a real exchange.
    """

    id = "fake"

    def __init__(
        self, ticks: list[list[float]], period: int, clock, t0: int = 1_700_000_000, windowed: bool = False
    ) -> None:
        self.timeframes = {"1m": "1m", "5m": "5m", "1h": "1h", "1d": "1d"}
        # Like OKX: a page covers [since, since + limit bars) only, so it's empty before the history starts.
        self.windowed = windowed
        self.ticks = ticks
        self.period = period
        self.clock = clock
        self.t0 = t0 - t0 % period
        self.calls: list[tuple] = []

    def fetch_ohlcv(self, pair, timeframe="1m", since=None, limit=100):
        self.calls.append((pair, timeframe, since, limit))
        now = self.clock()
        current = int(now // self.period) * self.period
        requested = int((since or 0) // 1000)
        start = max(requested, self.t0)
        if self.windowed and start >= requested + limit * self.period:
            return []
        first = max((start - self.t0 + self.period - 1) // self.period, 0)
        out = []
        for i in range(first, len(self.ticks)):
            ts = self.t0 + i * self.period
            if ts > current:
                break
            path = self.ticks[i]
            if ts == current:  # forming: only the ticks seen so far
                seen = max(1, min(len(path), int((now - ts) / self.period * len(path)) + 1))
                path = path[:seen]
            out.append([ts * 1000, path[0], max(path), min(path), path[-1], 100.0 + i % 7])
            if len(out) >= limit:
                break
        return out
