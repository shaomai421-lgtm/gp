from __future__ import annotations

from datetime import date

import pandas as pd

from a_share_quant.data.integrity import DataIntegrityChecker


def test_check_reports_valid_bars_and_missing_internal_trade_day_as_warning() -> None:
    frame = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(["2024-01-02", "2024-01-04"]),
            "symbol": ["000001", "000001"],
            "open": [10.0, 10.5],
            "high": [10.6, 10.7],
            "low": [9.9, 10.0],
            "close": [10.5, 10.2],
            "volume": [1000.0, 1200.0],
            "amount": [10500.0, 12240.0],
        }
    )

    report = DataIntegrityChecker().check(
        frame,
        expected_trading_days=pd.DatetimeIndex(pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])),
    )

    assert report.is_valid
    assert report.profile.row_count == 2
    assert report.profile.symbol_count == 1
    assert [issue.code for issue in report.warnings] == ["missing_internal_trade_days"]


def test_check_marks_duplicate_invalid_ohlc_and_future_dates_as_errors() -> None:
    frame = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(["2024-01-02", "2024-01-02", "2099-01-01"]),
            "symbol": ["000001", "000001", "000002"],
            "open": [10.0, 10.0, 10.0],
            "high": [10.6, 10.6, 9.0],
            "low": [9.9, 9.9, 8.0],
            "close": [10.5, 10.5, 10.0],
            "volume": [1000.0, 1000.0, 1000.0],
            "amount": [10500.0, 10500.0, 10000.0],
        }
    )

    report = DataIntegrityChecker(today=date(2026, 7, 13)).check(frame)

    assert not report.is_valid
    assert {issue.code for issue in report.errors} == {"duplicate_primary_key", "invalid_ohlc", "future_trade_date"}
