"""Perp funding rates: the store and backfill, no look-ahead, and the `funding` indicator everywhere."""

import json

import numpy as np
import pytest

from sol_trade import cli, data_source, funding, history
from sol_trade.config import config
from tests.fakes import FakeFundingExchange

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


# ---------------------------------------------------------------- alignment


def test_a_settlement_is_read_only_by_bars_that_close_after_it():
    _put((T0, 0.001))
    closes = np.array([T0 - 1, T0, T0 + 1, T0 + HOUR, np.nan])
    np.testing.assert_array_equal(funding.values("TKN", closes), [np.nan, np.nan, 0.001, 0.001, np.nan])
    assert funding.values("TKN", closes.reshape(1, 5)).shape == (1, 5)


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
    _feed(monkeypatch, has=False)
    report = funding.backfill_symbol("TKN", days=5, now=T0)
    assert report["errors"] and "offers no funding rate history" in report["errors"][0]
    assert report["coverage"] is None
    _feed(monkeypatch, market="OTHER/QUOTE:QUOTE")
    report = funding.backfill_symbol("TKN", days=5, now=T0)
    assert "lists no perpetual market TKN/QUOTE:QUOTE" in report["errors"][0]
    code, payload = _run("backfill", "--funding", "--symbols", "TKN")
    assert code == 1 and payload["error"] == "funding_incomplete"


def test_backfill_reports_the_real_range_when_the_venue_returns_its_newest_page(monkeypatch):
    now = T0 + 365 * 86400
    settlements = _grid(T0, now)
    _feed(monkeypatch, settlements=settlements, newest_page=True)
    report = funding.backfill_symbol("TKN", days=200, now=now)
    assert report["errors"] == [] and report["settlements"] == 100
    assert report["first"] == history._iso(settlements[-100][0] // 1000)
    assert report["coverage"] < 0.2
    assert any("starts at" in note for note in report["notes"])
    assert report["pages"] == 2  # the second page made no progress


def test_pager_stops_when_a_page_makes_no_progress(monkeypatch):
    now = T0 + 30 * 86400
    feed = _feed(monkeypatch, settlements=_grid(T0, T0 + 5 * 86400), newest_page=True)  # all older than asked
    report = funding.backfill_symbol("TKN", days=1, now=now)
    assert report["pages"] == 1 and report["settlements"] == 0 and report["coverage"] == 0.0
    assert len(feed.calls) == 1 and _stored() == []


def test_malformed_rows_are_skipped(monkeypatch):
    now = T0 + 2 * 86400
    bad = [{"timestamp": None, "fundingRate": 0.1}, {"timestamp": T0 * 1000}, {"fundingRate": 0.1},
           {"timestamp": T0 * 1000 + 1, "fundingRate": float("nan")},
           {"timestamp": T0 * 1000 + 2, "fundingRate": float("inf")},
           {"timestamp": "x", "fundingRate": 0.1}, {"timestamp": T0 * 1000 + 3, "fundingRate": None}]
    rows, malformed, future = funding.parse(bad, now)
    assert rows == [] and malformed == len(bad) and future == 0
    _feed(monkeypatch, settlements=_grid(T0, now), extra=bad)
    report = funding.backfill_symbol("TKN", days=2, now=now)
    assert report["skipped"] >= len(bad) and report["settlements"] == 6
    assert all(rate == 0.0001 for *_, rate in _stored())


def test_future_stamped_rows_are_not_stored(monkeypatch):
    now = T0 + 2 * 86400 + 60
    _feed(monkeypatch, settlements=_grid(T0, now + 2 * EIGHT))  # the venue lists the next settlements
    report = funding.backfill_symbol("TKN", days=2, now=now)
    assert report["future"] >= 2
    assert max(ts for _, _, ts, _ in _stored()) <= now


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
    _feed(monkeypatch, fail=ConnectionError("venue down"))
    code, payload = _run("backfill", "--funding", "--symbols", "TKN,OTHER")
    assert code == 1 and payload["error"] == "funding_incomplete"
    assert payload["details"][0]["errors"] == ["ConnectionError: venue down"]
    assert len(payload["details"][-1]["reports"]) == 2
    code, payload = _run("status")
    assert code == 0 and set(payload["funding"]) == set(config().secondary_mint_symbols)
    assert {"exchange", "market", "settlements", "first", "last", "latest", "gaps"} <= set(payload["funding"]["SOL"])


def test_backfill_input_flags_are_exclusive():
    code, payload = _run("backfill", "--funding", "--fear-greed")
    assert code == 2 and payload["error"] == "usage"
    code, payload = _run("backfill", "--funding", "--timeframes", "1h")
    assert code == 2 and payload["error"] == "usage"
