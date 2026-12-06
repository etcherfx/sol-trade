"""Backtester: replays stored closed bars through the live decision engine.

Signals come from :meth:`Strategy.evaluate` on the same ``lookback``-bar
windows the live loop builds, and every bar runs the engine's three steps
(:meth:`Book.on_open`, :meth:`Book.on_low`, :meth:`Book.on_close`) with the
shared cost model. The book holds the capital the live bot risks,
``risk.max_live_capital``, and each entry spends ``risk.max_trade_size``
times the strategy's ``position_size``, as live; equity (and so drawdown) is
marked on that capital at every close. Nothing here calls the Solana RPC.
"""

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from sol_trade import costs as cost_module
from sol_trade import history, ledger
from sol_trade.config import config
from sol_trade.costs import CostModel
from sol_trade.engine import FORCED, Book, SimExecutor, Trade
from sol_trade.spec import COLUMNS, Strategy, windows

_CHUNK = 4000  # windows evaluated per batch
SECONDS_PER_YEAR = 365.25 * 86400


def compute_signals(
    strategy: Strategy,
    frame: pd.DataFrame,
    symbol: str | None = None,
    sentiment: Callable[..., Any] | None = None,
    fear_greed: Callable[..., Any] | None = None,
    references: Callable[..., Any] | None = None,
    funding: Callable[..., Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Entry and exit flags per bar of ``frame``; bar ``i`` uses the window ending at ``i``.

    Bars without a full window of history get no signal. Strategies that
    read sentiment, the Fear & Greed index, funding rates or other symbols'
    candles get the stored values unless ``sentiment``, ``fear_greed``,
    ``funding`` or ``references`` is given; a referenced symbol with no stored candles raises
    :class:`~sol_trade.history.MissingReference`.
    """
    entry = np.zeros(len(frame), dtype=bool)
    exit_ = np.zeros(len(frame), dtype=bool)
    for bars, result in _evaluate_frame(strategy, frame, symbol, sentiment, fear_greed, references, funding):
        entry[bars] = result.entry
        exit_[bars] = result.exit
    return entry, exit_


def book_references(
    strategy: Strategy, symbol: str, book: str, references: history.References | None = None
) -> history.References | None:
    """The strategy's references with the values ``book`` decided ``symbol`` without read as missing.

    None for a strategy without references. Only the live loop and replays
    of that book use this; research reads the candle store as it is.
    """
    if not strategy.references:
        return None
    if references is None:
        references = history.load_references(strategy.references, strategy.timeframe, required=False)
    references.mark(ledger.reference_marks(book, strategy.hash, symbol))
    return references


def book_signals(
    strategy: Strategy, frame: pd.DataFrame, symbol: str, book: str
) -> tuple[np.ndarray, np.ndarray]:
    """Signals a replay of ``book`` uses: its own reference marks, and no entry where it blocked one.

    For a strategy without references this is :func:`compute_signals`.
    """
    if not strategy.references:
        return compute_signals(strategy, frame, symbol)
    entry, exit_ = compute_signals(strategy, frame, symbol, references=book_references(strategy, symbol, book))
    blocked = np.isin(frame["ts"].to_numpy(), ledger.blocked_entries(book, strategy.hash, symbol))
    entry[blocked] = False
    return entry, exit_


def reference_usable(
    strategy: Strategy,
    frame: pd.DataFrame,
    references: Callable[..., Any] | None = None,
    symbol: str | None = None,
) -> dict[str, np.ndarray]:
    """Per reference symbol and bar of ``frame``: every rule operand reading it has a value there.

    ``symbol`` is the traded token, which operands that also read its
    sentiment need (as in :func:`compute_signals`).

    Bars without a full window of history are False. This is what a rule
    that reads the reference actually sees, so a gap inside an indicator's
    window counts as missing.
    """
    usable = {s: np.zeros(len(frame), dtype=bool) for s in strategy.references}
    for bars, result in _evaluate_frame(strategy, frame, symbol, None, None, references):
        for reference, flags in result.reference_usable.items():
            usable[reference][bars] = flags
    return usable


def _evaluate_frame(
    strategy: Strategy,
    frame: pd.DataFrame,
    symbol: str | None,
    sentiment: Callable[..., Any] | None,
    fear_greed: Callable[..., Any] | None,
    references: Callable[..., Any] | None,
    funding: Callable[..., Any] | None = None,
) -> Iterator[tuple[slice, Any]]:
    """Evaluate every full window of ``frame`` in chunks; yields the bars each result covers."""
    if references is None and strategy.references:
        references = history.load_references(strategy.references, strategy.timeframe)
    if sentiment is None and strategy.uses_sentiment:
        from sol_trade.sentiment import features as sentiment
    if fear_greed is None and strategy.uses_fear_greed:
        from sol_trade.fear_greed import values as fear_greed
    if funding is None and strategy.uses_funding:
        from sol_trade.funding import values as funding
    n = len(frame)
    length = strategy.lookback
    if n < length:
        return
    series = {c: frame[c].to_numpy(dtype=float) for c in COLUMNS}
    times = frame["ts"].to_numpy(dtype=float)
    for start in range(0, n - length + 1, _CHUNK):
        stop = min(start + _CHUNK, n - length + 1)  # window starts in [start, stop)
        span = slice(start, stop + length - 1)
        bars = {c: windows(v[span], length) for c, v in series.items()}
        result = strategy.evaluate(
            bars, windows(times[span], length), symbol, sentiment, fear_greed, references, funding
        )
        yield slice(start + length - 1, stop + length - 1), result


def sizing() -> tuple[float, float]:
    """``(capital, max trade size)`` of every simulation: the live bot's, so gates judge what live risks."""
    risk = config().risk
    return float(risk["max_live_capital"]), float(risk["max_trade_size"])


def position_notional(strategy: Strategy) -> float:
    """What one entry of ``strategy`` spends (before the cash and capital caps)."""
    capital, trade_size = sizing()
    return min(trade_size * strategy.risk.position_size, capital)


@dataclass
class Simulation:
    equity: np.ndarray  # marked at each close of the simulated bars
    trades: list[Trade]
    exposure: float
    costs_paid: float
    capital: float
    ts: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))


def simulate(
    strategy: Strategy,
    symbol: str,
    frame: pd.DataFrame,
    entry: np.ndarray,
    exit_: np.ndarray,
    start: int,
    end: int,
    model: CostModel,
    capital: float,
    trade_size: float,
    force_close: bool = True,
) -> Simulation:
    """Run bars ``[start, end)`` of ``frame`` through a fresh book that starts flat with ``capital``."""
    book = Book("backtest", capital, SimExecutor(lambda _symbol: model), trade_size, capital)
    risk = strategy.risk
    ts = frame["ts"].to_numpy()
    opens, highs, lows, closes = (frame[c].to_numpy(dtype=float) for c in ("open", "high", "low", "close"))
    equity = np.empty(max(end - start, 0))
    in_position = 0
    for k, i in enumerate(range(start, end)):
        bar_ts = int(ts[i])
        book.on_open(symbol, bar_ts, opens[i], risk)
        book.on_low(symbol, bar_ts, opens[i], lows[i], risk)
        book.on_close(
            symbol, bar_ts, highs[i], closes[i], bool(entry[i]), bool(exit_[i]), risk,
            strategy.name, strategy.hash,
        )
        if book.position(symbol) is not None:
            in_position += 1
        equity[k] = book.equity({symbol: closes[i]})
    if force_close and end > start and book.position(symbol) is not None:
        book.close_position(symbol, int(ts[end - 1]), closes[end - 1], FORCED)
        equity[-1] = book.cash
    return Simulation(
        equity=equity,
        trades=list(book.trades),
        exposure=in_position / max(end - start, 1),
        costs_paid=sum(f.cost for f in book.fills),
        capital=capital,
        ts=ts[start:end].astype(np.int64),
    )


# ----------------------------------------------------------------- metrics


def bar_returns(equity: np.ndarray, capital: float) -> np.ndarray:
    path = np.concatenate([[capital], equity])
    return path[1:] / path[:-1] - 1


def max_drawdown(equity: np.ndarray, capital: float) -> float:
    path = np.concatenate([[capital], equity])
    peaks = np.maximum.accumulate(path)
    return float(np.max(1 - path / peaks)) if path.size else 0.0


def sharpe_per_bar(returns: np.ndarray) -> float:
    if returns.size < 2:
        return 0.0
    sd = float(np.std(returns, ddof=1))
    return float(np.mean(returns)) / sd if sd > 0 else 0.0


def metrics(sim: Simulation, period_seconds: int) -> dict[str, Any]:
    """After-cost metrics of a simulation (returns and drawdown in percent)."""
    returns = bar_returns(sim.equity, sim.capital)
    annual = math.sqrt(SECONDS_PER_YEAR / period_seconds)
    sr = sharpe_per_bar(returns)
    downside = math.sqrt(float(np.mean(np.minimum(returns, 0.0) ** 2))) if returns.size else 0.0
    wins = [t.pnl for t in sim.trades if t.pnl > 0]
    losses = [-t.pnl for t in sim.trades if t.pnl <= 0]
    final = float(sim.equity[-1]) if sim.equity.size else sim.capital
    return {
        "total_return_pct": round((final / sim.capital - 1) * 100, 4),
        "max_drawdown_pct": round(max_drawdown(sim.equity, sim.capital) * 100, 4),
        "sharpe": round(sr * annual, 4),
        "sortino": round(float(np.mean(returns)) / downside * annual, 4) if downside > 0 else 0.0,
        "sharpe_per_bar": sr,
        "trades": len(sim.trades),
        "exposure_pct": round(sim.exposure * 100, 2),
        "win_rate_pct": round(len(wins) / len(sim.trades) * 100, 2) if sim.trades else 0.0,
        "profit_factor": round(float(sum(wins) / sum(losses)), 4) if losses and sum(losses) > 0 else None,
        "costs_paid": round(float(sim.costs_paid), 4),
        "bars": int(sim.equity.size),
        **moments(returns),
    }


def moments(returns: np.ndarray) -> dict[str, float]:
    """Population skewness and (non-excess) kurtosis of bar returns; normal is 0 and 3."""
    if returns.size < 3:
        return {"skew": 0.0, "kurtosis": 3.0}
    centered = returns - returns.mean()
    m2 = float(np.mean(centered**2))
    if m2 <= 0:
        return {"skew": 0.0, "kurtosis": 3.0}
    return {
        "skew": float(np.mean(centered**3)) / m2**1.5,
        "kurtosis": float(np.mean(centered**4)) / m2**2,
    }


def buy_and_hold(
    frame: pd.DataFrame, start: int, end: int, model: CostModel, capital: float, notional: float | None = None
) -> Simulation:
    """Buy ``notional`` (default: all of ``capital``) at the first open, hold, sell at the last close.

    One round trip of costs; the rest of the capital stays in cash.
    """
    opens, closes = frame["open"].to_numpy(dtype=float), frame["close"].to_numpy(dtype=float)
    notional = min(capital if notional is None else notional, capital - model.network_fee_usd)
    entry_cost = model.cost_usd(notional)
    size = notional * (1 - model.bps(notional) / 1e4) / opens[start]
    cash = capital - notional - model.network_fee_usd
    equity = cash + size * closes[start:end]
    if equity.size:
        exit_cost = model.cost_usd(size * closes[end - 1])
        equity[-1] = cash + size * closes[end - 1] - exit_cost
    else:
        exit_cost = 0.0
    return Simulation(equity, [], 1.0, entry_cost + exit_cost, capital)


def benchmarks(
    frame: pd.DataFrame, start: int, end: int, model: CostModel, capital: float, period_seconds: int, notional: float
) -> dict[str, Any]:
    """Buy-and-hold of the same position size on the same capital, and cash."""
    hold = metrics(buy_and_hold(frame, start, end, model, capital, notional), period_seconds)
    return {
        "buy_and_hold": {
            **{k: hold[k] for k in ("total_return_pct", "max_drawdown_pct", "sharpe", "sortino")},
            "notional": round(notional, 4),
        },
        "cash": {"total_return_pct": 0.0, "max_drawdown_pct": 0.0, "sharpe": 0.0, "sortino": 0.0},
    }


def run(
    strategy: Strategy,
    symbol: str,
    frame: pd.DataFrame,
    start: int,
    end: int,
    model: CostModel | None = None,
    signals: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Backtest bars ``[start, end)`` of ``frame`` and return metrics plus benchmarks.

    ``start`` must leave ``lookback - 1`` bars of history before it.
    """
    model = model or cost_module.model_for(symbol)
    capital, trade_size = sizing()
    entry, exit_ = signals or compute_signals(strategy, frame, symbol)
    sim = simulate(strategy, symbol, frame, entry, exit_, start, end, model, capital, trade_size)
    return {
        "metrics": metrics(sim, strategy.period_seconds),
        "benchmarks": benchmarks(
            frame, start, end, model, capital, strategy.period_seconds, position_notional(strategy)
        ),
        "trades": [t.to_dict() for t in sim.trades],
        "simulation": sim,
        "costs": model.as_dict(),
    }
