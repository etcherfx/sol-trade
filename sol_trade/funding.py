"""Perpetual futures funding rates as a strategy input.

A token's funding comes from its candle source (:func:`sol_trade.history.source_for`):
the perpetual swap ``BASE/QUOTE:QUOTE`` on the same ccxt exchange. Settlements
are stored in the candle store (``candles_path``), table ``funding``, keyed by
exchange, market and settlement time, so two venues' series never mix.

A bar closing at ``t`` reads only settlements stamped strictly before ``t``
(the live loop decides a bar at its close, before the venue may have
published a settlement stamped then), and a settlement is read for at most
``funding.max_age_hours``. Backtests, held-out periods, paper books and the
live loop all read through :func:`values`; :func:`refresh` keeps the store
current while the bot runs. Exchange HTTP only, no Solana RPC.
"""

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from sol_trade import data_source, history
from sol_trade.config import config

_SCHEMA = """
CREATE TABLE IF NOT EXISTS funding (
    exchange   TEXT    NOT NULL,
    market     TEXT    NOT NULL,
    ts         INTEGER NOT NULL,
    rate       REAL    NOT NULL,
    fetched_at REAL    NOT NULL,
    PRIMARY KEY (exchange, market, ts)
)
"""


@dataclass(frozen=True)
class FundingSource:
    exchange: str
    market: str  # ccxt unified perpetual swap symbol, BASE/QUOTE:QUOTE

    def as_dict(self) -> dict[str, str]:
        return {"exchange": self.exchange, "market": self.market}


def source_for(symbol: str) -> FundingSource:
    """The perpetual swap of the token's candle exchange and quote."""
    candles = history.source_for(symbol)
    return FundingSource(candles.exchange, f"{candles.base}/{candles.quote}:{candles.quote}")


def max_age_seconds() -> float:
    return float(config().funding["max_age_hours"]) * 3600


def _connect() -> Any:
    conn = data_source._connect()
    conn.execute(_SCHEMA)
    return conn


def _store_exists() -> bool:
    return Path(config().candles_path).exists()


def _iso(ts: float | None) -> str | None:
    return None if ts is None else history._iso(int(ts))


# ------------------------------------------------------------------ fetching


def parse(page: Any, now: float) -> tuple[list[tuple[int, float]], int, int]:
    """``(ts, rate)`` rows of a ccxt funding history page, the malformed rows and the rows after ``now``.

    Stamps are rounded up to the second, so a settlement is never read by a
    bar that closed before it.
    """
    rows: list[tuple[int, float]] = []
    malformed = future = 0
    for entry in page or []:
        try:
            stamp = entry["timestamp"]
            rate = float(entry["fundingRate"])
            ts = math.ceil(int(stamp) / 1000)
        except (KeyError, TypeError, ValueError, ArithmeticError):  # missing, non-numeric, NaN, infinite, huge
            malformed += 1
            continue
        if not math.isfinite(rate):
            malformed += 1
            continue
        if ts > now:
            future += 1
            continue
        rows.append((ts, rate))
    return rows, malformed, future


def _exchange_for(source: FundingSource) -> Any:
    exchange = data_source.get_exchange(source.exchange)
    if not (getattr(exchange, "has", None) or {}).get("fetchFundingRateHistory"):
        raise ValueError(f"{source.exchange} offers no funding rate history through ccxt")
    markets = exchange.load_markets()
    if source.market not in (markets or {}):
        raise ValueError(f"{source.exchange} lists no perpetual market {source.market}")
    return exchange


# Shortest settlement interval assumed when skipping an empty page. Some venues
# (ccxt's Bybit) answer only ``limit`` intervals after ``since``, so a step of
# ``limit`` hours never jumps past a window they would have answered.
_MIN_INTERVAL = 3600


def _page_limit() -> int:
    """``backfill.page_limit`` as a whole number of rows; below 1 an empty page would not move the cursor forward."""
    value = config().backfill.get("page_limit", 100)
    if (isinstance(value, bool) or not isinstance(value, (int, float)) or not value >= 1
            or (isinstance(value, float) and not math.isfinite(value))):
        raise ValueError(f"backfill.page_limit must be a number of at least 1, not {value!r}")
    return int(value)


def _since(days: Any, now: float) -> int:
    """Start of a backfill of ``days`` before ``now``, not before the Unix epoch; refuses days that aren't positive."""
    if (isinstance(days, bool) or not isinstance(days, (int, float)) or not days > 0
            or (isinstance(days, float) and not math.isfinite(days))):
        raise ValueError(f"funding backfill days must be a positive number, not {days!r}")
    span = days * 86400
    return 0 if span >= now else int(now - span)


def _fetch(
    exchange: Any, source: FundingSource, since: int, now: float, page_limit: int, report: dict[str, Any]
) -> list[tuple[int, float]]:
    """Page forward from ``since`` by the stamps returned; stops when a page makes no progress.

    An empty page moves the cursor ``page_limit`` hours on (a market listed
    after the first window), so the pages are bounded by the range until ``now``.
    """
    seen: dict[int, float] = {}
    cursor = since
    while cursor <= now:
        page = exchange.fetch_funding_rate_history(source.market, since=cursor * 1000, limit=page_limit)
        report["pages"] += 1
        rows, malformed, future = parse(page, now)
        report["received"] += len(rows)
        report["skipped"] += malformed
        report["future"] += future
        newest = max((ts for ts, _ in rows), default=None)
        for ts, rate in rows:
            if ts >= since:
                seen[ts] = rate
        if newest is None:
            cursor += page_limit * _MIN_INTERVAL  # nothing in this window; try the next one
            continue
        if newest < cursor:
            break  # the venue ignored `since` and returned what we already have
        cursor = newest + 1
    return sorted(seen.items())


def store(source: FundingSource, rows: list[tuple[int, float]], now: float) -> tuple[int, int]:
    """Upsert settlements; returns how many were inserted and how many changed."""
    if not rows:
        return 0, 0
    conn = _connect()
    try:
        stamps = [ts for ts, _ in rows]
        stored = dict(conn.execute(
            "SELECT ts, rate FROM funding WHERE exchange = ? AND market = ? AND ts >= ? AND ts <= ?",
            (source.exchange, source.market, min(stamps), max(stamps)),
        ).fetchall())
        new = [r for r in rows if r[0] not in stored]
        changed = [r for r in rows if r[0] in stored and stored[r[0]] != r[1]]
        conn.executemany(
            """
            INSERT INTO funding (exchange, market, ts, rate, fetched_at) VALUES (?, ?, ?, ?, ?)
            ON CONFLICT (exchange, market, ts) DO UPDATE SET rate = excluded.rate, fetched_at = excluded.fetched_at
            """,
            [(source.exchange, source.market, ts, rate, now) for ts, rate in new + changed],
        )
        conn.commit()
    finally:
        conn.close()
    return len(new), len(changed)


def _stamps(source: FundingSource, start: float | None = None, end: float | None = None) -> np.ndarray:
    if not _store_exists():
        return np.zeros(0)
    conn = _connect()
    try:
        rows = conn.execute(
            "SELECT ts FROM funding WHERE exchange = ? AND market = ? AND ts >= ? AND ts <= ? ORDER BY ts",
            (source.exchange, source.market, -(2**62) if start is None else int(start),
             2**62 if end is None else int(end)),
        ).fetchall()
    finally:
        conn.close()
    return np.array([r[0] for r in rows], dtype=float)


def _gaps(stamps: np.ndarray) -> int:
    """Holes between stored settlements longer than ``funding.max_age_hours``: bars there read missing."""
    return int((np.diff(stamps) > max_age_seconds()).sum()) if stamps.size > 1 else 0


def _interval(stamps: np.ndarray) -> float | None:
    """The usual settlement interval, or None when it can't be inferred reliably.

    It is the median spacing, which needs at least two spacings, must be shared
    (within 1%) by more than half of them, and must be at most
    ``funding.max_age_hours``: the middle of a mixed set of spacings is no
    interval, and a longer "usual" spacing is a hole.
    """
    if stamps.size < 3:
        return None
    spacings = np.diff(stamps)
    interval = float(np.median(spacings))
    if 2 * int((np.abs(spacings - interval) <= max(1.0, interval / 100)).sum()) <= spacings.size:
        return None
    return interval if interval <= max_age_seconds() else None


def _coverage(stamps: np.ndarray, interval: float, start: float, end: float) -> float:
    """Share of ``[start, end]`` within ``interval`` after a stored settlement; overlaps count once."""
    covered = np.minimum(np.append(np.diff(stamps), interval), interval)
    covered[-1] = min(covered[-1], max(0.0, end - stamps[-1]))
    return float(covered.sum()) / (end - start)


def _new_report(symbol: str, source: FundingSource) -> dict[str, Any]:
    return {"symbol": symbol, **source.as_dict(), "pages": 0, "received": 0, "inserted": 0, "updated": 0,
            "skipped": 0, "future": 0, "settlements": 0, "first": None, "last": None, "interval_hours": None,
            "gaps": 0, "coverage": None, "notes": [], "errors": []}


def backfill_symbol(symbol: str, days: float | None = None, now: float | None = None) -> dict[str, Any]:
    """Fetch ``days`` of settlements (default ``backfill.default_days``) and report the stored range.

    Days that aren't positive raise ValueError; a range reaching before 1970
    starts at the epoch. An invalid ``backfill.page_limit`` is reported as an
    error before any request.

    ``coverage`` is the share of the requested range the stored settlements
    span at their usual interval (see :func:`_coverage`), None when that
    interval can't be inferred (see :func:`_interval`) and 0.0 when nothing is
    stored; a venue with less history notes where it starts.
    """
    now = time.time() if now is None else now
    since = _since(config().backfill["default_days"] if days is None else days, now)
    source = source_for(symbol)
    report = _new_report(symbol, source)
    try:
        page_limit = _page_limit()
        exchange = _exchange_for(source)
        rows = _fetch(exchange, source, since, now, page_limit, report)
        report["inserted"], report["updated"] = store(source, rows, now)
    except Exception as e:  # noqa: BLE001 - reported per symbol
        report["errors"].append(f"{type(e).__name__}: {e}")
    stamps = _stamps(source, since, now)
    report["settlements"] = int(stamps.size)
    report["gaps"] = _gaps(stamps)
    if stamps.size:
        report["first"], report["last"] = _iso(stamps[0]), _iso(stamps[-1])
    interval = _interval(stamps)
    if interval is not None:
        report["interval_hours"] = round(interval / 3600, 4)
        report["coverage"] = round(min(1.0, _coverage(stamps, interval, since, now)), 6)
    elif not stamps.size and not report["errors"]:
        report["coverage"] = 0.0
    if stamps.size and stamps[0] - since > (interval or max_age_seconds()):
        report["notes"].append(
            f"{source.exchange} funding history of {source.market} starts at {_iso(stamps[0])}, "
            f"after the requested {_iso(since)}"
        )
    return report


def backfill(symbols: list[str], days: float | None = None, now: float | None = None) -> list[dict[str, Any]]:
    """:func:`backfill_symbol` for each symbol; one report each, errors included."""
    return [backfill_symbol(symbol, days, now) for symbol in symbols]


def refresh(symbol: str, start: float, now: float | None = None) -> int:
    """Fetch settlements from the newest stored one (or ``start``) up to ``now``; returns how many were new.

    Exchange errors and an invalid ``backfill.page_limit`` raise; the live loop
    logs them and decides on stored rows. A ``start`` before 1970 (a huge
    ``funding.max_age_hours``) starts at the epoch.
    """
    now = time.time() if now is None else now
    start = min(max(start, 0.0), now)
    source = source_for(symbol)
    page_limit = _page_limit()
    stored = _stamps(source, start, now)
    since = int(stored[-1]) + 1 if stored.size else int(start)
    exchange = _exchange_for(source)
    report = _new_report(symbol, source)
    rows = _fetch(exchange, source, since, now, page_limit, report)
    return store(source, rows, now)[0]


# ------------------------------------------------------------------ reading


def values(symbol: str | None, closes: np.ndarray, period: int = 1) -> np.ndarray:
    """The funding rate known at each bar close, as the mean of the last ``period`` settlements.

    Only settlements stamped strictly before the close count. NaN when fewer
    than ``period`` exist, when the newest is older than ``funding.max_age_hours``,
    or when two consecutive settlements among the ``period`` are further apart
    than that (each gap, not the span of all ``period``).
    """
    closes = np.asarray(closes, dtype=float)
    out = np.full(closes.shape, np.nan)
    flat = closes.ravel()
    finite = np.isfinite(flat)
    if symbol is None or not finite.any() or not _store_exists():
        return out
    source = source_for(symbol)
    max_age = max_age_seconds()
    wanted, inverse = np.unique(flat[finite], return_inverse=True)
    conn = _connect()
    try:
        rows = conn.execute(
            "SELECT ts, rate FROM funding WHERE exchange = ? AND market = ? AND ts >= ? AND ts < ? ORDER BY ts",
            (source.exchange, source.market, int(math.floor(max(-(2.0**62), wanted[0] - period * max_age))),
             int(math.ceil(wanted[-1]))),
        ).fetchall()
    finally:
        conn.close()
    if len(rows) < period:
        return out
    stamps = np.array([r[0] for r in rows], dtype=float)
    rates = np.array([r[1] for r in rows], dtype=float)
    last = np.searchsorted(stamps, wanted, side="left") - 1  # newest settlement strictly before each close
    first = last - period + 1
    ok = first >= 0
    safe_last = np.maximum(last, 0)
    ok &= wanted - stamps[safe_last] <= max_age
    # Holes longer than max_age between consecutive settlements, counted up to each row.
    holes = np.concatenate([[0], np.cumsum(np.diff(stamps) > max_age)])
    safe_first = np.maximum(first, 0)
    ok &= holes[safe_last] == holes[safe_first]
    means = np.lib.stride_tricks.sliding_window_view(rates, period).mean(axis=1)
    result = np.where(ok, means[np.minimum(safe_first, means.size - 1)], np.nan)
    out.ravel()[np.flatnonzero(finite)] = result[inverse]
    return out


def stats(symbols: list[str]) -> dict[str, Any]:
    """Per symbol: its funding market, stored settlements, range, newest rate and gaps."""
    out: dict[str, Any] = {}
    for symbol in symbols:
        source = source_for(symbol)
        entry: dict[str, Any] = {**source.as_dict(), "settlements": 0, "first": None, "last": None,
                                 "latest": None, "gaps": 0}
        if _store_exists():
            conn = _connect()
            try:
                count, first, last = conn.execute(
                    "SELECT COUNT(*), MIN(ts), MAX(ts) FROM funding WHERE exchange = ? AND market = ?",
                    (source.exchange, source.market),
                ).fetchone()
                latest = conn.execute(
                    "SELECT rate FROM funding WHERE exchange = ? AND market = ? ORDER BY ts DESC LIMIT 1",
                    (source.exchange, source.market),
                ).fetchone()
            finally:
                conn.close()
            entry.update(settlements=count, first=_iso(first), last=_iso(last),
                         latest=latest[0] if latest else None, gaps=_gaps(_stamps(source)))
        out[symbol] = entry
    return out
