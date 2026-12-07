"""The agent CLI contract: one JSON object on stdout, exit codes 0/1/2."""

import io
import json

import pytest

from sol_trade import cli, heartbeat, history, promotion
from sol_trade.config import config
from tests.test_evaluation import SPEC, _market


@pytest.fixture(autouse=True)
def _no_log_files(monkeypatch):
    monkeypatch.setattr(cli, "setup_file_logging", lambda: None)


def _run(*argv):
    lines = []
    code = cli.run(list(argv), out=lines.append)
    assert len(lines) == 1
    return code, json.loads(lines[0])


@pytest.fixture
def stored_strategy(tmp_path):
    folder = tmp_path / "strategies"
    folder.mkdir()
    (folder / "swing.json").write_text(json.dumps(SPEC))
    frame = _market()
    history._store(history.source_for("TKN"), "1h", [history.Bar(*row) for row in frame.itertuples(index=False)])
    return "swing"


def test_usage_errors_exit_2_with_json():
    code, payload = _run("bogus")
    assert code == 2
    assert payload["ok"] is False and payload["error"] == "usage"
    code, payload = _run("backtest", "only_one_arg")
    assert code == 2


def test_help_is_json_too():
    code, payload = _run("--help")
    assert code == 2
    assert "backtest" in payload["details"][0]


def test_status_without_a_running_bot():
    code, payload = _run("status")
    assert code == 0
    assert payload["ok"] and payload["mode"] is None
    assert "bot_not_running: no heartbeat" in payload["warnings"]


def test_healthcheck_follows_the_heartbeat():
    assert _run("status", "--healthcheck")[0] == 1
    heartbeat.write("dry_run", 60)
    code, payload = _run("status", "--healthcheck")
    assert code == 0 and payload["heartbeat"]["mode"] == "dry_run"


def test_import_sentiment_reports_each_file(monkeypatch):
    from tests.test_sentiment import ARCHIVE

    assert _run("import-sentiment", str(ARCHIVE))[1]["error"] == "no_subreddits"
    monkeypatch.setitem(config().sentiment, "subreddits", ["solana"])
    code, payload = _run("import-sentiment", str(ARCHIVE), "--after", "2026-10-09")
    assert code == 0, payload
    assert payload["subreddits"] == ["solana"]
    assert payload["files"][0]["inserted"] == 6 and payload["files"][0]["bad_lines"] == 2
    code, payload = _run("import-sentiment", str(ARCHIVE), "missing.ndjson")
    assert code == 1 and payload["error"] == "file_not_found" and payload["details"] == ["missing.ndjson"]
    assert _run("import-sentiment", str(ARCHIVE), "--before", "10/09/2026")[0] == 2
    assert _run("import-sentiment", str(ARCHIVE), "--after", "2026-10-09", "--before", "2026-10-01")[0] == 2


def test_backtest_reports_a_verdict_with_zero_rpc(stored_strategy, monkeypatch):
    monkeypatch.setattr(config(), "confluence_enabled", False)
    code, payload = _run("backtest", stored_strategy, "TKN")
    assert code == 0, payload
    assert payload["verdict"] in ("PASS", "FAIL", "INSUFFICIENT_EVIDENCE")
    assert payload["rpc"] == {"calls": 0, "cu": 0}
    assert payload["trial"] == 1 and payload["n_trials"] == 1
    assert "COSTS_DEFAULT" in payload["flags"]
    assert payload["candidate"]["state"] in ("candidate", "backtest_passed")
    assert "simulation" not in payload


def test_backtest_names_spec_errors(tmp_path):
    folder = tmp_path / "strategies"
    folder.mkdir()
    (folder / "broken.json").write_text(json.dumps({**SPEC, "name": "broken", "lookback": 1}))
    code, payload = _run("backtest", "broken", "TKN")
    assert code == 1
    assert payload["error"] == "invalid_strategy"
    assert payload["details"][0].startswith("lookback:")


def test_backtest_names_an_integer_over_the_json_digit_limit(tmp_path, int_digit_limit):
    folder = tmp_path / "strategies"
    folder.mkdir()
    (folder / "huge.json").write_text('{"schema": ' + "1" * 5000 + "}")
    code, payload = _run("backtest", "huge", "TKN")
    assert code == 1
    assert payload["error"] == "invalid_strategy"
    assert payload["details"][0].startswith("$: invalid JSON:")


def test_promote_refusal_has_a_code(stored_strategy):
    code, payload = _run("promote", stored_strategy, "TKN")
    assert code == 1
    assert payload["error"] == "not_passed"


def test_human_commands_need_a_terminal(stored_strategy, monkeypatch):
    monkeypatch.setattr("sys.stdin", io.StringIO())
    for argv in (("approve", stored_strategy, "TKN"), ("reopen", stored_strategy, "TKN"), ("resume",)):
        code, payload = _run(*argv)
        assert code == 1 and payload["error"] == "tty_required"


def test_report_fits_discord(stored_strategy, monkeypatch):
    _run("backtest", stored_strategy, "TKN")
    candidate = promotion.candidates()[0]
    for i in range(80):
        promotion._transition(candidate, "candidate", f"long reason {i} " + "x" * 200, {})
    promotion._set_setting("paused", {"at": "now", "drawdown_pct": 16.0})
    code, payload = _run("report")
    assert code == 0
    assert len(payload["text"]) <= cli.REPORT_LIMIT
    assert "KILL SWITCH" in payload["text"]


def test_candidates_lists_trials(stored_strategy):
    _run("backtest", stored_strategy, "TKN")
    code, payload = _run("candidates", "--symbol", "TKN")
    assert code == 0
    assert payload["candidates"][0]["strategy"] == "swing"
    assert len(payload["trials"]) == 1


def test_unexpected_errors_still_print_json(monkeypatch):
    def boom(_args):
        raise RuntimeError("kaput")

    monkeypatch.setattr(cli, "cmd_status", boom)
    code, payload = _run("status")
    assert code == 1 and payload["error"] == "internal" and "kaput" in payload["message"]


def test_measure_costs_names_every_token_it_could_not_measure(monkeypatch):
    """Keyless Jupiter rate limits: tokens that got no quotes used to come back ok with the default cost."""
    import httpx

    from sol_trade import costs, jupiter
    from sol_trade.config import config

    cfg = config()
    mints = {"SOL": "SOLMINT", "BONK": "BONKMINT", "WIF": "WIFMINT"}
    monkeypatch.setattr(cfg, "token_mints", mints)
    monkeypatch.setattr(costs.time, "sleep", lambda _s: None)
    response = httpx.Response(429, request=httpx.Request("GET", "https://api.jup.ag/swap/v2/order"))
    limited = httpx.HTTPStatusError("429 Too Many Requests", request=response.request, response=response)
    seen = {}

    def fake_quote(input_mint, output_mint, amount):
        mint = output_mint if input_mint == cfg.primary_mint else input_mint
        seen[mint] = seen.get(mint, 0) + 1
        if mint == "WIFMINT" or (mint == "BONKMINT" and seen[mint] > 2):
            raise limited
        return {"inUsdValue": 100, "outUsdValue": 99.8, "gasless": True, "outAmount": "1"}

    monkeypatch.setattr(jupiter, "quote", fake_quote)
    monkeypatch.setattr(jupiter, "fetch_prices", lambda mints, **_: dict.fromkeys(mints, 1.0))
    monkeypatch.setattr(jupiter, "decimals", lambda mint: 6)

    code, payload = _run("measure-costs", "--symbols", "SOL,BONK,WIF")

    assert code == 1 and payload["ok"] is False
    assert payload["error"] == "measure_incomplete"
    assert payload["message"].endswith("BONK, WIF")
    problems = {d["symbol"]: d for d in payload["details"] if "symbol" in d}
    assert set(problems) == {"BONK", "WIF"}
    assert problems["BONK"]["measured_sizes_usd"] == [25.0]
    assert problems["WIF"]["model_source"] == "default"
    assert problems["WIF"]["error"] == "every probe failed; nothing stored"
    measured = payload["details"][-1]["measured"]
    assert [m["symbol"] for m in measured] == ["SOL", "BONK"]
