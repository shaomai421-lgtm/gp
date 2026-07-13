from __future__ import annotations

import pandas as pd

from a_share_quant.data.cleaner import MarketDataCleaner


def test_clean_maps_types_deduplicates_and_preserves_source_frame() -> None:
    raw = pd.DataFrame(
        {
            "日期": ["2024-01-03", "2024-01-02", "2024-01-02"],
            "股票代码": ["1", "000001", "000001"],
            "开盘": ["10.5", "10", "10"],
            "最高": ["10.7", "10.6", "10.6"],
            "最低": ["10.0", "9.9", "9.9"],
            "收盘": ["10.2", "10.5", "10.5"],
            "成交量": ["1200", "1000", "1000"],
            "成交额": ["12240", "10500", "10500"],
        }
    )

    result = MarketDataCleaner().clean(raw)

    assert raw.shape == (3, 8)
    assert result.clean_frame.columns.tolist() == [
        "trade_date",
        "symbol",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "amount",
    ]
    assert result.clean_frame["symbol"].tolist() == ["000001", "000001"]
    assert result.clean_frame["trade_date"].dt.strftime("%Y-%m-%d").tolist() == ["2024-01-02", "2024-01-03"]
    assert result.quarantine_frame.empty
    assert result.dropped_duplicate_rows == 1


def test_clean_quarantines_unparseable_and_invalid_ohlc_rows() -> None:
    raw = pd.DataFrame(
        {
            "日期": ["bad-date", "2024-01-03", "2024-01-04"],
            "股票代码": ["000001", "000001", "000001"],
            "开盘": [10, 10, 10],
            "最高": [11, 9, 11],
            "最低": [9, 8, 9],
            "收盘": [10, 10, "not-a-number"],
            "成交量": [100, 100, 100],
            "成交额": [1000, 1000, 1000],
        }
    )

    result = MarketDataCleaner().clean(raw)

    assert result.clean_frame.empty
    assert len(result.quarantine_frame) == 3
    assert set(result.quarantine_frame["quarantine_reason"]) == {"invalid_required_value", "invalid_ohlc"}


def test_clean_uses_legacy_symbol_column_when_raw_stock_code_is_absent() -> None:
    raw = pd.DataFrame(
        {
            "日期": ["2024-01-02"],
            "symbol": ["000001"],
            "开盘": [10.0],
            "最高": [10.6],
            "最低": [9.9],
            "收盘": [10.5],
            "成交量": [1000.0],
            "成交额": [10500.0],
        }
    )

    result = MarketDataCleaner().clean(raw)

    assert result.clean_frame["symbol"].tolist() == ["000001"]
