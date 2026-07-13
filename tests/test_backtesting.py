from __future__ import annotations

from pathlib import Path

import pandas as pd


def _bars(dates: list[str], symbols: list[str], prices: dict[tuple[str, str], float] | None = None) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for trade_date in dates:
        for symbol in symbols:
            close = (prices or {}).get((trade_date, symbol), 10.0)
            rows.append(
                {
                    "trade_date": pd.Timestamp(trade_date),
                    "symbol": symbol,
                    "open": close,
                    "high": close,
                    "low": close,
                    "close": close,
                    "volume": 10_000.0,
                    "amount": close * 10_000.0,
                }
            )
    return pd.DataFrame(rows)


def _scores(rows: list[tuple[str, str, float, int]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["trade_date", "symbol", "score_probability", "score_rank"]).assign(
        trade_date=lambda frame: pd.to_datetime(frame["trade_date"])
    )


def test_weekly_backtest_uses_last_weekly_scores_and_next_session_open() -> None:
    from a_share_quant.backtesting import BacktestSettings, WeeklyBacktester

    scores = _scores(
        [
            ("2025-01-10", "000001", 0.90, 1),
            ("2025-01-10", "000002", 0.80, 2),
            ("2025-01-10", "000003", 0.70, 3),
        ]
    )
    bars = _bars(
        ["2025-01-06", "2025-01-07", "2025-01-08", "2025-01-09", "2025-01-10", "2025-01-13"],
        ["000001", "000002", "000003"],
    )

    result = WeeklyBacktester(
        BacktestSettings(initial_cash=100_000.0, target_count=2, minimum_commission=0.0, slippage_rate=0.0)
    ).run(scores, bars)

    buys = result.trades_frame.loc[result.trades_frame["side"] == "BUY"]
    assert buys["execution_date"].unique().tolist() == [pd.Timestamp("2025-01-13")]
    assert buys["signal_date"].unique().tolist() == [pd.Timestamp("2025-01-10")]
    assert buys["symbol"].tolist() == ["000001", "000002"]
    assert result.nav_frame["trade_date"].tolist() == sorted(result.nav_frame["trade_date"].tolist())


def test_backtest_applies_adverse_slippage_commission_and_sell_stamp_duty() -> None:
    from a_share_quant.backtesting import BacktestSettings, WeeklyBacktester

    scores = _scores(
        [
            ("2025-01-10", "000001", 0.90, 1),
            ("2025-01-17", "000002", 0.90, 1),
        ]
    )
    bars = _bars(
        [
            "2025-01-06", "2025-01-07", "2025-01-08", "2025-01-09", "2025-01-10", "2025-01-13",
            "2025-01-14", "2025-01-15", "2025-01-16", "2025-01-17", "2025-01-20",
        ],
        ["000001", "000002"],
    )

    result = WeeklyBacktester(
        BacktestSettings(initial_cash=10_000.0, target_count=1, minimum_commission=0.0, slippage_rate=0.001)
    ).run(scores, bars)

    buy = result.trades_frame.loc[(result.trades_frame["execution_date"] == pd.Timestamp("2025-01-13"))].iloc[0]
    sell = result.trades_frame.loc[(result.trades_frame["execution_date"] == pd.Timestamp("2025-01-20"))].iloc[0]
    assert buy["side"] == "BUY"
    assert round(float(buy["execution_price"]), 2) == 10.01
    assert buy["commission"] > 0
    assert sell["side"] == "SELL"
    assert round(float(sell["execution_price"]), 2) == 9.99
    assert sell["stamp_duty"] > 0
    assert result.metrics["total_commission"] == result.trades_frame["commission"].sum()
    assert result.metrics["total_stamp_duty"] == result.trades_frame["stamp_duty"].sum()


def test_backtest_skips_suspended_and_limit_locked_orders_without_changing_positions() -> None:
    from a_share_quant.backtesting import BacktestSettings, WeeklyBacktester

    scores = _scores(
        [
            ("2025-01-10", "000001", 0.90, 1),
            ("2025-01-17", "000002", 0.90, 1),
        ]
    )
    bars = _bars(
        [
            "2025-01-06", "2025-01-07", "2025-01-08", "2025-01-09", "2025-01-10", "2025-01-13",
            "2025-01-14", "2025-01-15", "2025-01-16", "2025-01-17", "2025-01-20",
        ],
        ["000001", "000002"],
        {("2025-01-20", "000002"): 11.0},
    )
    bars = bars.loc[~((bars["trade_date"] == pd.Timestamp("2025-01-20")) & (bars["symbol"] == "000001"))]

    result = WeeklyBacktester(
        BacktestSettings(initial_cash=10_000.0, target_count=1, minimum_commission=0.0, slippage_rate=0.0)
    ).run(scores, bars)

    skipped = set(result.skipped_orders_frame[["symbol", "side", "reason"]].itertuples(index=False, name=None))
    assert ("000001", "SELL", "suspended") in skipped
    assert ("000002", "BUY", "limit_up_locked") in skipped
    latest_holding = result.holdings_frame.loc[
        (result.holdings_frame["trade_date"] == pd.Timestamp("2025-01-20"))
        & (result.holdings_frame["symbol"] == "000001")
    ]
    assert latest_holding["quantity"].iloc[0] > 0


def test_board_limit_rates_distinguish_growth_and_star_market_symbols() -> None:
    from a_share_quant.backtesting import daily_limit_rate

    assert daily_limit_rate("000001") == 0.10
    assert daily_limit_rate("300001") == 0.20
    assert daily_limit_rate("688001") == 0.20


def test_persist_backtest_run_writes_all_auditable_artifacts(tmp_path: Path) -> None:
    from a_share_quant.backtesting import BacktestSettings, WeeklyBacktester, persist_backtest_run

    scores = _scores([("2025-01-10", "000001", 0.90, 1)])
    bars = _bars(
        ["2025-01-06", "2025-01-07", "2025-01-08", "2025-01-09", "2025-01-10", "2025-01-13"], ["000001"]
    )
    settings = BacktestSettings(initial_cash=10_000.0, target_count=1, minimum_commission=0.0)
    result = WeeklyBacktester(settings).run(scores, bars)

    run = persist_backtest_run(result, settings, tmp_path / "backtests", tmp_path / "metadata")

    assert run.nav_path.exists()
    assert run.trades_path.exists()
    assert run.holdings_path.exists()
    assert run.skipped_orders_path.exists()
    assert run.report_path.exists()
