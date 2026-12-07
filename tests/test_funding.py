"""Perp funding rates: the store and backfill, no look-ahead, and the `funding` indicator everywhere."""

import json
import logging
import sqlite3

import numpy as np
import pytest

from sol_trade import backtest, cli, costs, data_source, evaluation, funding, history, rpc, spec, trading
from sol_trade.config import config
from sol_trade.engine import SELL, STOPLOSS, Book, Position, SimExecutor
from tests.fakes import FakeExchange, FakeFundingExchange, bars_frame, make_ticks
from tests.test_evaluation import _market
from tests.test_parity import FIXTURE, MODEL, PERIOD, _fills, _trades

HOUR = 3600
EIGHT = 8 * HOUR
T0 = 1_700_006_400  # on the 8-hour settlement grid
MARKET = "TKN/QUOTE:QUOTE"


@pytest.fixture(autouse=True)
def _source(monkeypatch):
    monkeypatch.setattr(config(), "primary_mint_symbol", "QUOTE")
    monkeypatch.setattr(config(), "token_exchanges", {})
    monkeypatch.setattr(cli, "setup_file_logging", lambda: None)


def _put(*rows, source=None):
    funding.store(source or funding.source_for("TKN"), [(int(ts), float(rate)) for ts, rate in rows], now=0.0)


def _filter_spec(period=1, threshold=0.0005, lookback=3):
    return spec.compile_spec({
        "schema": 1, "name": "fund", "timeframe": "1h", "lookback": lookback,
        "indicators": {"f": {"fn": "funding", "period": period}},
        "entry": {"not": ["f", ">", threshold]},
    }, "fund")


def _feed(monkeypatch, **kwargs):
    settlements = kwargs.pop("settlements", [])
    feed = FakeFundingExchange(settlements, market=kwargs.pop("market", MARKET), **kwargs)
    monkeypatch.setattr(data_source, "get_exchange", lambda *_a, **_k: feed)
    return feed


def _grid(start, stop, rate=0.0001, step=EIGHT):
    return [(ts * 1000, rate) for ts in range(start, stop, step)]


def _stored():
    conn = funding._connect()
    try:
        return conn.execute("SELECT exchange, market, ts, rate FROM funding ORDER BY ts").fetchall()
    finally:
        conn.close()


def _run(*argv):
    lines = []
    code = cli.run(list(argv), out=lines.append)
    assert len(lines) == 1
    return code, json.loads(lines[0])


# ------------------------------------------------------------------ grammar


def test_funding_compiles_with_a_default_period_and_rejects_bad_ones():
    strategy = spec.compile_spec({
        "schema": 1, "name": "x", "timeframe": "1h", "lookback": 2,
        "indicators": {"f": {"fn": "funding"}}, "entry": ["f", ">", 0],
    })
    assert strategy.uses_funding and strategy.funding_period == 1
    assert _filter_spec(period=6).funding_period == 6
    plain = spec.compile_spec({**FIXTURE})
    assert not plain.uses_funding and plain.funding_period == 0
    for bad in (0, 1001, 1.5, "3"):
        with pytest.raises(spec.SpecError, match=r"indicators\.f\.period"):
            spec.compile_spec({
                "schema": 1, "name": "x", "timeframe": "1h", "lookback": 2,
                "indicators": {"f": {"fn": "funding", "period": bad}}, "entry": ["f", ">", 0],
            })
    with pytest.raises(spec.SpecError, match=r"indicators\.f\.input"):
        spec.compile_spec({
            "schema": 1, "name": "x", "timeframe": "1h", "lookback": 2,
            "indicators": {"f": {"fn": "funding", "input": "close"}}, "entry": ["f", ">", 0],
        })


def test_funding_is_missing_when_not_supplied():
    strategy = spec.compile_spec({
        "schema": 1, "name": "x", "timeframe": "1h", "lookback": 2,
        "indicators": {"f": {"fn": "funding"}}, "entry": ["f", ">", 0], "exit": {"not": ["f", ">", 0]},
    })
    frame = _market(4)
    result = strategy.evaluate({c: frame[c].to_numpy()[-2:, None] for c in spec.COLUMNS},
                               frame["ts"].to_numpy(dtype=float)[-2:, None], "TKN")
    assert np.isnan(result.values["f"][0])
    assert not result.entry[0] and result.exit[0]


def test_funding_feeds_indicator_inputs_and_rules():
    indicators = {"f": {"fn": "funding", "period": 4}, "z": {"fn": "zscore", "period": 3, "input": "f"}}
    body = {"schema": 1, "name": "x", "timeframe": "1h", "indicators": indicators,
            "entry": {"all": [["z", ">", 0], ["f", ">", 0.0002]]}}
    with pytest.raises(spec.SpecError, match="warm-up of 3 bars"):
        spec.compile_spec({**body, "lookback": 2})
    strategy = spec.compile_spec({**body, "lookback": 3})
    assert strategy.warmup == 3 and strategy.funding_period == 4
    seen = []

    def feed(symbol, closes, period):
        seen.append((symbol, period, closes.shape))
        return (closes - closes.min()) / 3600 * 0.0001

    frame = _market(5)
    times = spec.windows(frame["ts"].to_numpy(dtype=float), 3)
    bars = {c: spec.windows(frame[c].to_numpy(dtype=float), 3) for c in spec.COLUMNS}
    result = strategy.evaluate(bars, times, "TKN", funding=feed)
    assert seen == [("TKN", 4, (3, 3))]
    assert np.isfinite(result.values["z"]).all()
    np.testing.assert_array_equal(result.entry, [False, True, True])  # rising funding: z > 0; only later bars clear 0.0002


# ---------------------------------------------------------------- alignment


def test_a_settlement_is_read_only_by_bars_that_close_after_it():
    _put((T0, 0.001))
    closes = np.array([T0 - 1, T0, T0 + 1, T0 + HOUR, np.nan])
    np.testing.assert_array_equal(funding.values("TKN", closes), [np.nan, np.nan, 0.001, 0.001, np.nan])
    assert funding.values("TKN", closes.reshape(1, 5)).shape == (1, 5)


def test_a_later_settlement_does_not_change_earlier_signals():
    frame = _market(48, t0=T0)
    strategy = _filter_spec()
    _put(*[(T0 + k * EIGHT, 0.0) for k in range(2)])  # settlements before the late one read 0
    before, _ = backtest.compute_signals(strategy, frame, "TKN")
    late = T0 + 2 * EIGHT  # exactly the close of bar 15
    _put((late, 0.001))
    after, _ = backtest.compute_signals(strategy, frame, "TKN")
    closes = frame["ts"].to_numpy() + HOUR
    unchanged = closes <= late
    np.testing.assert_array_equal(after[unchanged], before[unchanged])
    assert before[unchanged][strategy.lookback - 1 :].all()
    assert not after[~unchanged][:8].any()  # read from the next bar on


def test_subsecond_stamps_never_round_into_an_earlier_bar():
    close = T0 + EIGHT
    rows, malformed, future = funding.parse([{"timestamp": (close - 1) * 1000 + 900, "fundingRate": 0.001}], now=close + 60)
    assert rows == [(close, 0.001)] and malformed == future == 0
    _put(*rows)
    np.testing.assert_array_equal(funding.values("TKN", np.array([close, close + HOUR])), [np.nan, 0.001])


def test_period_mean_needs_n_settlements():
    _put((T0, 1e-4), (T0 + EIGHT, 2e-4), (T0 + 2 * EIGHT, 3e-4))
    last = T0 + 2 * EIGHT
    np.testing.assert_allclose(funding.values("TKN", np.array([last, last + 1]), period=3), [np.nan, 2e-4])
    np.testing.assert_allclose(funding.values("TKN", np.array([last, last + 1]), period=2), [1.5e-4, 2.5e-4])
    assert np.isnan(funding.values("TKN", np.array([last + 1]), period=4)).all()


def test_a_hole_in_the_stored_settlements_reads_as_missing(monkeypatch):
    stamps = [T0 + k * EIGHT for k in (0, 1, 2, 3, 9, 10, 11)]  # 48 hours missing after the fourth
    _put(*[(ts, 1e-4 * (i + 1)) for i, ts in enumerate(stamps)])
    fourth, fifth, sixth = stamps[3], stamps[4], stamps[5]
    closes = np.array([fourth + 23 * HOUR, fourth + 24 * HOUR, fourth + 25 * HOUR, fifth + 1, sixth + 1])
    np.testing.assert_allclose(funding.values("TKN", closes), [4e-4, 4e-4, np.nan, 5e-4, 6e-4])
    np.testing.assert_allclose(funding.values("TKN", closes, period=2), [3.5e-4, 3.5e-4, np.nan, np.nan, 5.5e-4])
    assert funding.stats(["TKN"])["TKN"]["gaps"] == 1
    monkeypatch.setitem(config().funding, "max_age_hours", 72)  # hot-reloadable
    assert funding.values("TKN", closes[2:3])[0] == pytest.approx(4e-4)


def test_funding_without_a_symbol_is_missing(monkeypatch):
    def no_exchange(*_a, **_k):
        raise AssertionError("fetched funding")

    monkeypatch.setattr(data_source, "get_exchange", no_exchange)
    _put((T0, 0.001))
    assert np.isnan(funding.values(None, np.array([T0 + HOUR]))).all()
    frame = _market(24, t0=T0)
    strategy = spec.compile_spec({
        "schema": 1, "name": "x", "timeframe": "1h", "lookback": 2,
        "indicators": {"f": {"fn": "funding"}}, "entry": ["f", ">", 0],
    })
    entry, _ = backtest.compute_signals(strategy, frame)
    assert not entry.any()
    assert np.isnan(funding.values("NOPE", np.array([T0 + HOUR]))).all()


# --------------------------------------------------------- store and backfill


def test_funding_backfill_is_idempotent(monkeypatch):
    now = T0 + 30 * 86400
    feed = _feed(monkeypatch, settlements=_grid(T0 - 10 * 86400, now))
    first = funding.backfill_symbol("TKN", days=20, now=now)
    assert first["errors"] == [] and first["inserted"] == 60 and first["updated"] == 0
    assert (first["exchange"], first["market"]) == ("okx", MARKET)
    assert first["settlements"] == 60 and first["coverage"] == 1.0 and first["interval_hours"] == 8
    assert first["first"] == history._iso(now - 20 * 86400 + (EIGHT - (now - 20 * 86400 - T0) % EIGHT) % EIGHT)
    again = funding.backfill_symbol("TKN", days=20, now=now)
    assert (again["inserted"], again["updated"]) == (0, 0)
    feed.settlements[-1] = (feed.settlements[-1][0], 0.003)
    assert funding.backfill_symbol("TKN", days=20, now=now)["updated"] == 1
    assert _stored()[-1][3] == 0.003


def test_backfill_refuses_a_venue_without_funding_history(monkeypatch):
    _put((T0 - 86400, 0.0001))
    _feed(monkeypatch, has=False)
    report = funding.backfill_symbol("TKN", days=5, now=T0)
    assert report["errors"] and "offers no funding rate history" in report["errors"][0]
    assert report["coverage"] is None and report["interval_hours"] is None
    assert report["settlements"] == 1 and _stored() == [("okx", MARKET, T0 - 86400, 0.0001)]
    _feed(monkeypatch, market="OTHER/QUOTE:QUOTE")
    report = funding.backfill_symbol("TKN", days=5, now=T0)
    assert "lists no perpetual market TKN/QUOTE:QUOTE" in report["errors"][0]
    code, payload = _run("backfill", "--funding", "--symbols", "TKN")
    assert code == 1 and payload["error"] == "funding_incomplete"


def test_backfill_reports_the_real_range_when_the_venue_returns_its_newest_page(monkeypatch):
    now = T0 + 365 * 86400
    settlements = _grid(T0, now)
    _feed(monkeypatch, settlements=settlements, newest_page=True, max_calls=2)
    report = funding.backfill_symbol("TKN", days=200, now=now)
    assert report["errors"] == [] and report["settlements"] == 100
    assert report["first"] == history._iso(settlements[-100][0] // 1000)
    assert report["coverage"] < 0.2 and report["interval_hours"] == 8
    assert any("starts at" in note for note in report["notes"])
    assert report["pages"] == 2  # the second page made no progress


@pytest.mark.parametrize("offsets", [(2, 6), (1.5, 4, 6.5), (2, 2 + 1 / 3)], ids=["two_far_apart", "spacing_too_long", "one_spacing"])
def test_backfill_coverage_is_unknown_when_the_interval_cannot_be_inferred(monkeypatch, offsets):
    now = T0 + 7 * 86400
    since = now - 7 * 86400
    _feed(monkeypatch, settlements=[(int(since + d * 86400) * 1000, 0.0001) for d in offsets])
    report = funding.backfill_symbol("TKN", days=7, now=now)
    assert report["errors"] == [] and report["settlements"] == len(offsets)
    assert report["coverage"] is None and report["interval_hours"] is None
    assert any("starts at" in note for note in report["notes"])


def test_backfill_coverage_is_unknown_when_no_spacing_is_usual(monkeypatch):
    now = T0 + 3 * 86400
    _feed(monkeypatch, settlements=[((T0 + h * HOUR) * 1000, 0.0001) for h in (0, 8, 48)])
    report = funding.backfill_symbol("TKN", days=3, now=now)
    assert report["errors"] == [] and report["settlements"] == 3 and report["gaps"] == 1
    assert report["coverage"] is None and report["interval_hours"] is None  # median 24 h, but no spacing is 24 h


def test_backfill_coverage_is_unknown_when_only_half_the_spacings_are_usual(monkeypatch):
    now = T0 + 3 * 86400
    _feed(monkeypatch, settlements=[((T0 + h * HOUR) * 1000, 0.0001) for h in (0, 4, 12, 20, 44)])
    report = funding.backfill_symbol("TKN", days=3, now=now)
    assert report["errors"] == [] and report["settlements"] == 5
    assert report["coverage"] is None and report["interval_hours"] is None  # median 8 h, shared by 2 of 4 spacings


def test_backfill_coverage_counts_dense_settlements_once(monkeypatch):
    now = T0 + 3 * 86400
    hours = (0, 8, 16, 24, 32, 40, 41, 42, 43, 44)  # five 8-hour spacings, then four 1-hour ones
    _feed(monkeypatch, settlements=[((T0 + h * HOUR) * 1000, 0.0001) for h in hours])
    report = funding.backfill_symbol("TKN", days=3, now=now)
    assert report["errors"] == [] and report["interval_hours"] == 8
    assert report["coverage"] == pytest.approx(52 / 72, abs=1e-6)  # hours 0 to 52 of 72, not 10 x 8 h


def test_backfill_notes_a_late_start_with_a_single_settlement(monkeypatch):
    now = T0 + 7 * 86400
    _feed(monkeypatch, settlements=[((now - 2 * 86400) * 1000, 0.0001)])
    report = funding.backfill_symbol("TKN", days=7, now=now)
    assert report["errors"] == [] and report["settlements"] == 1
    assert report["coverage"] is None and report["interval_hours"] is None
    assert any("starts at" in note for note in report["notes"])


def test_pager_stops_when_a_page_makes_no_progress(monkeypatch):
    now = T0 + 30 * 86400
    feed = _feed(monkeypatch, settlements=_grid(T0, T0 + 5 * 86400), newest_page=True, max_calls=1)  # all older than asked
    report = funding.backfill_symbol("TKN", days=1, now=now)
    assert report["pages"] == 1 and report["settlements"] == 0
    assert report["coverage"] == 0.0 and report["interval_hours"] is None
    assert len(feed.calls) == 1 and _stored() == []


def test_backfill_reaches_a_market_listed_after_the_first_window(monkeypatch):
    now = T0 + 200 * 86400
    listed = now - 60 * 86400  # the first window of 100 x 8 hours (about 33 days) is empty
    _feed(monkeypatch, settlements=_grid(listed, now), interval_ms=EIGHT * 1000)
    report = funding.backfill_symbol("TKN", days=200, now=now)
    assert report["errors"] == [] and report["settlements"] == 180
    assert report["interval_hours"] == 8 and report["coverage"] == pytest.approx(0.3, abs=0.01)
    assert any("starts at" in note for note in report["notes"])


def test_pager_stops_against_a_venue_that_never_returns_anything(monkeypatch):
    now = T0 + 30 * 86400
    feed = _feed(monkeypatch, interval_ms=HOUR * 1000, max_calls=9)
    report = funding.backfill_symbol("TKN", days=30, now=now)
    assert report["errors"] == [] and report["settlements"] == 0
    assert report["coverage"] == 0.0 and report["interval_hours"] is None
    assert report["pages"] == len(feed.calls) == 8  # 720 hours in steps of 100
    assert funding.refresh("TKN", start=now - EIGHT, now=now) == 0
    assert len(feed.calls) == 9  # one window covers the gap since the last bar


def test_refresh_reaches_settlements_after_a_long_hole(monkeypatch):
    now = T0 + 70 * 86400
    _put((T0, 0.0001))
    _feed(monkeypatch, settlements=[(T0 * 1000, 0.0001), *_grid(T0 + 60 * 86400, now)], interval_ms=EIGHT * 1000)
    assert funding.refresh("TKN", start=T0, now=now) == 30
    assert len(_stored()) == 31


def test_malformed_rows_are_skipped(monkeypatch):
    now = T0 + 2 * 86400
    bad = [{"timestamp": None, "fundingRate": 0.1}, {"timestamp": T0 * 1000}, {"fundingRate": 0.1},
           {"timestamp": T0 * 1000 + 1, "fundingRate": float("nan")},
           {"timestamp": T0 * 1000 + 2, "fundingRate": float("inf")},
           {"timestamp": "x", "fundingRate": 0.1}, {"timestamp": T0 * 1000 + 3, "fundingRate": None},
           {"timestamp": float("inf"), "fundingRate": 0.1}, {"timestamp": float("-inf"), "fundingRate": 0.1},
           {"timestamp": float("nan"), "fundingRate": 0.1}, {"timestamp": 10**400, "fundingRate": 0.1},
           {"timestamp": T0 * 1000 + 4, "fundingRate": 10**400}, None, "row"]
    rows, malformed, future = funding.parse(bad, now)
    assert rows == [] and malformed == len(bad) and future == 0
    _feed(monkeypatch, settlements=_grid(T0, now), extra=bad)
    report = funding.backfill_symbol("TKN", days=2, now=now)
    assert report["errors"] == [] and report["skipped"] >= len(bad) and report["settlements"] == 6
    assert all(rate == 0.0001 for *_, rate in _stored())


def test_future_stamped_rows_are_not_stored(monkeypatch):
    now = T0 + 2 * 86400 + 60
    _feed(monkeypatch, settlements=_grid(T0, now + 2 * EIGHT))  # the venue lists the next settlements
    report = funding.backfill_symbol("TKN", days=2, now=now)
    assert report["future"] >= 2
    assert max(ts for _, _, ts, _ in _stored()) <= now


def test_a_huge_max_age_reads_without_overflow(monkeypatch):
    _put((T0, 0.001), (T0 + EIGHT, 0.003))
    monkeypatch.setattr(config(), "funding", {"max_age_hours": 1e300})
    np.testing.assert_array_equal(funding.values("TKN", np.array([T0 + 10**9]), period=2), [0.002])


@pytest.mark.parametrize("limit", [0.5, 0, -100, "0", float("inf"), float("nan"), True, None])
def test_an_invalid_page_limit_is_refused_before_any_request(monkeypatch, limit):
    now = T0 + 2 * 86400
    monkeypatch.setitem(config().backfill, "page_limit", limit)
    feed = _feed(monkeypatch, max_calls=2)
    report = funding.backfill_symbol("TKN", days=2, now=now)
    assert len(report["errors"]) == 1 and "backfill.page_limit" in report["errors"][0]
    with pytest.raises(ValueError, match=r"backfill\.page_limit"):
        funding.refresh("TKN", start=T0, now=now)
    assert feed.calls == []


@pytest.mark.parametrize("days", [0, -3, float("nan"), float("inf"), float("-inf"), True, "7"])
def test_backfill_refuses_days_that_are_not_positive(monkeypatch, days):
    feed = _feed(monkeypatch, max_calls=2)
    with pytest.raises(ValueError, match="days must be a positive number"):
        funding.backfill_symbol("TKN", days=days, now=T0)
    assert feed.calls == []


def test_backfill_refuses_default_days_that_are_not_positive(monkeypatch):
    monkeypatch.setitem(config().backfill, "default_days", -1)
    feed = _feed(monkeypatch, max_calls=2)
    with pytest.raises(ValueError, match="days must be a positive number"):
        funding.backfill_symbol("TKN", now=T0)
    code, payload = _run("backfill", "--funding", "--symbols", "TKN", "--days", "0")
    assert code == 1 and payload["error"] == "failed" and "days" in payload["message"]
    assert feed.calls == []


@pytest.mark.parametrize("days", [1e300, 10**400], ids=["float", "int"])
def test_backfill_of_more_days_than_since_1970_starts_at_the_epoch(monkeypatch, days):
    now = T0 + 2 * 86400
    feed = _feed(monkeypatch, settlements=_grid(T0, now), max_calls=3)
    report = funding.backfill_symbol("TKN", days=days, now=now)
    assert report["errors"] == [] and report["settlements"] == 6
    assert feed.calls[0][1] == 0 and len(feed.calls) == 2


@pytest.mark.parametrize("hours", [1e300, 1e308])
def test_a_huge_max_age_still_lets_refresh_fetch(monkeypatch, caplog, hours):
    now = T0 + 2 * 86400 + 60
    feed = _feed(monkeypatch, settlements=_grid(T0, now), max_calls=3)
    monkeypatch.setattr(config(), "funding", {"max_age_hours": hours})
    config()._validate_config()  # the age is accepted
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        trading._refresh_funding("TKN", _filter_spec(period=2), T0 + 86400, now)
    assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []
    assert len(_stored()) == 7 and feed.calls[0][1] == 0  # hours 0 to 48 every 8 hours


def test_funding_series_are_keyed_by_venue_and_market(monkeypatch):
    _put((T0, 0.001))
    _put((T0, -0.002), source=funding.FundingSource("okx", "TKN/USD:USD"))
    _put((T0, 0.005), source=funding.FundingSource("deep", MARKET))
    close = np.array([T0 + 1])
    assert funding.values("TKN", close)[0] == 0.001
    monkeypatch.setattr(config(), "token_exchanges", {"TKN": {"quote": "USD"}})
    assert funding.source_for("TKN") == funding.FundingSource("okx", "TKN/USD:USD")
    assert funding.values("TKN", close)[0] == -0.002
    monkeypatch.setattr(config(), "token_exchanges", {"TKN": "deep"})
    assert funding.values("TKN", close)[0] == 0.005


# ----------------------------------------------------------------- the CLI


def test_cli_backfill_funding_reports_a_failing_symbol(monkeypatch):
    _feed(monkeypatch, settlements=_grid(T0, T0 + 3 * 86400))
    code, payload = _run("backfill", "--funding", "--symbols", "TKN", "--days", "3")
    assert code == 0, payload
    assert payload["funding"][0]["market"] == MARKET and payload["funding"][0]["errors"] == []
    _put((T0, 0.0001))
    _feed(monkeypatch, fail=ConnectionError("venue down"))
    code, payload = _run("backfill", "--funding", "--symbols", "TKN,OTHER")
    assert code == 1 and payload["error"] == "funding_incomplete"
    assert payload["details"][0]["errors"] == ["ConnectionError: venue down"]
    assert len(payload["details"][-1]["reports"]) == 2
    assert _stored() == [("okx", MARKET, T0, 0.0001)]  # the failure kept the settlement stored before it
    code, payload = _run("status")
    assert code == 0 and set(payload["funding"]) == set(config().secondary_mint_symbols)
    assert {"exchange", "market", "settlements", "first", "last", "latest", "gaps"} <= set(payload["funding"]["SOL"])


def test_backfill_input_flags_are_exclusive():
    code, payload = _run("backfill", "--funding", "--fear-greed")
    assert code == 2 and payload["error"] == "usage"
    code, payload = _run("backfill", "--funding", "--timeframes", "1h")
    assert code == 2 and payload["error"] == "usage"


# ------------------------------------------------- research and the live loop


def _funded_store(fraction=1.0, n=1500):
    """Hourly TKN candles and 8-hourly funding over the newest ``fraction`` of them, some of it extreme."""
    frame = _market(n, t0=T0)
    history._store(history.source_for("TKN"), "1h", [history.Bar(*row) for row in frame.itertuples(index=False)])
    end = T0 + n * HOUR
    start = int(end - fraction * n * HOUR) // EIGHT * EIGHT
    _put(*[(ts, 0.001 if (ts // EIGHT) % 3 == 0 else 0.0) for ts in range(start, end, EIGHT)])
    return frame


SWING_FUNDED = {
    "schema": 1, "name": "swing_funded", "timeframe": "1h", "lookback": 40,
    "risk": {"stoploss": 8},
    "indicators": {"mean": {"fn": "sma", "period": 30}, "fund": {"fn": "funding"}},
    "entry": {"all": [["close", "<", {"mul": [0.975, "mean"]}], {"not": ["fund", ">", 0.0005]}]},
    "exit": ["close", ">", {"mul": [1.02, "mean"]}],
}


def test_book_signals_and_holdout_read_the_stored_funding(monkeypatch):
    monkeypatch.setitem(config().gates, "holdout_days", 20)
    frame = _funded_store()
    strategy = spec.compile_spec(SWING_FUNDED)
    stored, _ = backtest.compute_signals(strategy, frame, "TKN", funding=funding.values)
    blind, _ = backtest.compute_signals(strategy, frame, "TKN", funding=lambda _s, c, _p: np.full(c.shape, np.nan))
    assert (blind & ~stored).any(), "funding should block some entries"
    np.testing.assert_array_equal(backtest.compute_signals(strategy, frame, "TKN")[0], stored)
    np.testing.assert_array_equal(backtest.book_signals(strategy, frame, "TKN", "paper:x")[0], stored)
    result = evaluation.holdout(strategy, "TKN", frame, MODEL)
    assert result["funding"]["coverage"] == 1.0 and result["funding"]["source"]["market"] == MARKET


def test_backtest_reports_funding_coverage(tmp_path, monkeypatch):
    monkeypatch.setattr(config(), "confluence_enabled", False)
    monkeypatch.setitem(config().gates, "holdout_days", 20)
    _funded_store(fraction=0.5, n=2000)
    folder = tmp_path / "strategies"
    folder.mkdir()
    (folder / "swing_funded.json").write_text(json.dumps(SWING_FUNDED))
    code, payload = _run("backtest", "swing_funded", "TKN")
    assert code == 0, payload
    info = payload["data"]["funding"]
    assert info["source"] == {"exchange": "okx", "market": MARKET} and info["period"] == 1
    assert 0.0 < info["coverage"] < 1.0 and info["settlements"] > 0
    assert "funding_inputs_only_cover_the_stored_period" in payload["warnings"]
    assert payload["rpc"] == {"calls": 0, "cu": 0}


def test_funding_research_makes_no_rpc_calls(monkeypatch):
    class _NoRpc:
        def __getattr__(self, name):
            raise AssertionError(f"research called the RPC: {name}")

    monkeypatch.setattr(config(), "_client", _NoRpc())
    before = rpc.usage.snapshot()
    now = T0 + 100 * HOUR
    _feed(monkeypatch, settlements=_grid(T0, now))
    assert funding.backfill_symbol("TKN", days=4, now=now)["errors"] == []
    frame = _funded_store(n=600)
    result = evaluation.evaluate(spec.compile_spec(SWING_FUNDED), "TKN", frame, MODEL, record=False)
    assert result["rpc"] == {"calls": 0, "cu": 0}
    assert rpc.usage.snapshot() == before


class _LiveExchange(FakeExchange):
    """Candles and funding from one fake venue, as one ccxt client serves both."""

    def __init__(self, ticks, clock, t0, feed: FakeFundingExchange) -> None:
        super().__init__(ticks, PERIOD, clock, t0)
        self.feed = feed
        self.has = feed.has

    def load_markets(self):
        return self.feed.load_markets()

    def fetch_funding_rate_history(self, *args, **kwargs):
        return self.feed.fetch_funding_rate_history(*args, **kwargs)


def _live_exchange(monkeypatch, ticks, clock, t0, settlements, delay=30):
    feed = FakeFundingExchange(settlements, clock=lambda: clock["now"] - delay, market=MARKET)
    exchange = _LiveExchange(ticks, lambda: clock["now"], t0, feed)
    monkeypatch.setattr(data_source, "get_exchange", lambda *_a, **_k: exchange)
    return exchange, feed


FUNDED_PARITY = {
    **FIXTURE,
    "name": "parity_funding",
    "indicators": {**FIXTURE["indicators"], "fund": {"fn": "funding", "period": 2}},
    "entry": {"all": [FIXTURE["entry"], {"not": ["fund", ">", 0.0005]}]},
}


@pytest.mark.parametrize("seed", [11, 23])
def test_backtest_and_live_loop_trade_identically_with_funding(monkeypatch, seed):
    n_bars = 200
    ticks = make_ticks(n_bars, ticks_per_bar=6, seed=seed)
    frame = bars_frame(ticks, PERIOD)
    t0 = int(frame["ts"].iat[0])
    rng = np.random.default_rng(seed)
    # A settlement every 5 bars, stamped on a bar close and published 30 s later.
    stamps = range(t0 - 3600, t0 + n_bars * PERIOD, 5 * PERIOD)
    settlements = [(ts * 1000, 0.001 if rng.random() < 0.6 else 0.0) for ts in stamps]
    clock = {"now": 0.0}
    _, feed = _live_exchange(monkeypatch, ticks, clock, t0, settlements)
    monkeypatch.setattr(costs, "model_for", lambda _symbol: MODEL)
    strategy = spec.compile_spec(FUNDED_PARITY)

    live = Book("dry_run", 100.0, SimExecutor(costs.model_for), 100.0, 100.0)
    start_bar = 40
    now = t0 + start_bar * PERIOD + 1
    end = t0 + (n_bars - 1) * PERIOD
    while now < end:
        clock["now"] = now
        trading.run_symbol(live, "TKN", strategy, now=now)
        now += 20
    last_closed = int(clock["now"] // PERIOD) * PERIOD - PERIOD
    assert feed.calls, "the live loop fetched funding"

    entry, exit_ = backtest.compute_signals(strategy, frame, "TKN")
    blind, _ = backtest.compute_signals(strategy, frame, "TKN", funding=lambda _s, c, _p: np.full(c.shape, np.nan))
    first = start_bar - 1
    stop = int((last_closed - t0) // PERIOD) + 1
    assert (blind[first:stop] & ~entry[first:stop]).any(), "funding should block an entry"
    sim = Book("backtest", 100.0, SimExecutor(costs.model_for), 100.0, 100.0)
    risk = strategy.risk
    for i in range(first, stop):
        row = frame.iloc[i]
        ts = int(row.ts)
        sim.on_open("TKN", ts, row.open, risk)
        sim.on_low("TKN", ts, row.open, row.low, risk)
        sim.on_close("TKN", ts, row.high, row.close, bool(entry[i]), bool(exit_[i]), risk, strategy.name, strategy.hash)

    assert len(sim.trades) >= 2, "fixture should trade"
    assert _trades(live, last_closed) == _trades(sim, last_closed)
    assert _fills(live, last_closed) == _fills(sim, last_closed)


def test_a_failed_funding_refresh_decides_the_bar_on_stored_funding(monkeypatch, caplog):
    ticks = make_ticks(80, seed=5)
    frame = bars_frame(ticks, PERIOD)
    t0 = int(frame["ts"].iat[0])
    bar = t0 + 59 * PERIOD
    clock = {"now": bar + PERIOD + 1}
    _, feed = _live_exchange(monkeypatch, ticks, clock, t0, [])
    feed.fail = ConnectionError("venue down")
    _put((t0 + 50 * PERIOD, 0.0002), (t0 + 55 * PERIOD, 0.0004))
    strategy = spec.compile_spec(FUNDED_PARITY)
    book = Book("dry_run", 100.0, SimExecutor(lambda _s: MODEL), 100.0, 100.0)
    state = book.state("TKN")
    state.last_bar_ts = bar - PERIOD
    price = float(frame["open"].iat[59])
    state.position = Position("TKN", strategy.name, strategy.hash, price, 1.0, price, bar - 5 * PERIOD,
                              stop=2 * price)  # every low of the bar reaches it
    with caplog.at_level(logging.WARNING):
        view = trading.run_symbol(book, "TKN", strategy, now=clock["now"])
    assert view["bars"] == 1 and state.last_bar_ts == bar and feed.calls
    assert view["values"]["fund"] == pytest.approx(0.0003)  # the two stored settlements, period 2
    assert state.position is None
    assert [(f.side, f.reason, f.ts, f.price) for f in book.fills] == [(SELL, STOPLOSS, bar, price)]
    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1 and "funding refresh failed" in warnings[0] and "venue down" in warnings[0]
    assert len(_stored()) == 2

    def broken(*_a, **_k):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(funding, "refresh", broken)
    clock["now"] += PERIOD
    with pytest.raises(sqlite3.OperationalError):
        trading.run_symbol(book, "TKN", strategy, now=clock["now"])


def test_strategies_without_funding_never_fetch_it(monkeypatch):
    ticks = make_ticks(80, seed=5)
    frame = bars_frame(ticks, PERIOD)
    t0 = int(frame["ts"].iat[0])
    clock = {"now": t0 + 60 * PERIOD + 1}
    _, feed = _live_exchange(monkeypatch, ticks, clock, t0, [(t0 * 1000, 0.001)])

    def no_values(*_a, **_k):
        raise AssertionError("read funding")

    monkeypatch.setattr(funding, "values", no_values)
    strategy = spec.compile_spec(FIXTURE)
    book = Book("dry_run", 100.0, SimExecutor(lambda _s: MODEL), 100.0, 100.0)
    for _ in range(5):
        clock["now"] += PERIOD
        trading.run_symbol(book, "TKN", strategy, now=clock["now"])
    backtest.compute_signals(strategy, frame, "TKN")
    assert feed.calls == []
