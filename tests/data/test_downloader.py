from __future__ import annotations

import logging
import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from a_share_quant.data.downloader import AkShareProvider, MarketDataDownloader
from a_share_quant.exceptions import ProviderDataError


class FakeProvider:
    def __init__(self) -> None:
        self.history_attempts: dict[str, int] = {}

    def get_constituents(self, index_code: str) -> pd.DataFrame:
        if index_code == "000300":
            return pd.DataFrame({"成分券代码": ["000001", "000002"], "成分券名称": ["甲", "乙"]})
        return pd.DataFrame({"成分券代码": ["000002", "600000"], "成分券名称": ["乙", "丙"]})

    def get_daily_history(self, symbol: str, start_date: date, end_date: date | None) -> pd.DataFrame:
        self.history_attempts[symbol] = self.history_attempts.get(symbol, 0) + 1
        if symbol == "000002":
            raise RuntimeError("temporary upstream failure")
        return pd.DataFrame(
            {
                "日期": ["2024-01-02", "2024-01-03"],
                "股票代码": [symbol, symbol],
                "开盘": [10.0, 10.5],
                "收盘": [10.5, 10.2],
                "最高": [10.6, 10.7],
                "最低": [9.9, 10.0],
                "成交量": [1000, 1200],
                "成交额": [10500, 12240],
            }
        )


def test_download_universe_deduplicates_constituents_and_records_partial_failure(tmp_path: Path) -> None:
    provider = FakeProvider()
    downloader = MarketDataDownloader(
        provider=provider,
        raw_dir=tmp_path / "raw",
        metadata_dir=tmp_path / "metadata",
        max_retries=2,
        retry_delay_seconds=0.0,
    )

    report = downloader.download_universe(
        index_codes=["000300", "000905"],
        start_date=date(2024, 1, 1),
        end_date=None,
        snapshot_date=date(2024, 1, 5),
    )

    assert report.constituent_count == 3
    assert report.downloaded_symbols == ("000001", "600000")
    assert report.failed_symbols == ("000002",)
    assert provider.history_attempts["000002"] == 2
    assert report.snapshot_path.exists()
    assert report.manifest_path.exists()
    assert (tmp_path / "raw" / "symbol=000001" / "year=2024" / "data.parquet").exists()


def test_download_universe_rejects_constituent_response_without_symbol_column(tmp_path: Path) -> None:
    class InvalidProvider(FakeProvider):
        def get_constituents(self, index_code: str) -> pd.DataFrame:
            return pd.DataFrame({"错误列": ["000001"]})

    downloader = MarketDataDownloader(
        provider=InvalidProvider(),
        raw_dir=tmp_path / "raw",
        metadata_dir=tmp_path / "metadata",
        max_retries=1,
        retry_delay_seconds=0.0,
    )

    with pytest.raises(ProviderDataError, match="成分股数据缺少股票代码列"):
        downloader.download_universe(
            index_codes=["000300"],
            start_date=date(2024, 1, 1),
            end_date=None,
            snapshot_date=date(2024, 1, 5),
        )


def test_akshare_provider_uses_sina_daily_interface_with_exchange_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, str]] = []

    def fake_daily(**kwargs: str) -> pd.DataFrame:
        calls.append(kwargs)
        return pd.DataFrame({"date": ["2024-01-02"], "open": [10.0]})

    monkeypatch.setitem(sys.modules, "akshare", SimpleNamespace(stock_zh_a_daily=fake_daily))

    result = AkShareProvider().get_daily_history("000001", date(2024, 1, 1), date(2024, 1, 10))

    assert result["date"].tolist() == ["2024-01-02"]
    assert calls == [
        {"symbol": "sz000001", "start_date": "20240101", "end_date": "20240110", "adjust": ""}
    ]


def test_download_universe_normalizes_english_source_columns_before_writing(tmp_path: Path) -> None:
    class EnglishHistoryProvider(FakeProvider):
        def get_daily_history(self, symbol: str, start_date: date, end_date: date | None) -> pd.DataFrame:
            return pd.DataFrame(
                {
                    "date": ["2024-01-02"],
                    "open": [10.0],
                    "high": [10.6],
                    "low": [9.9],
                    "close": [10.5],
                    "volume": [1000.0],
                    "amount": [10500.0],
                }
            )

    downloader = MarketDataDownloader(
        provider=EnglishHistoryProvider(),
        raw_dir=tmp_path / "raw",
        metadata_dir=tmp_path / "metadata",
        max_retries=1,
        retry_delay_seconds=0.0,
    )

    report = downloader.download_universe(
        index_codes=["000300"],
        start_date=date(2024, 1, 1),
        end_date=None,
        snapshot_date=date(2024, 1, 5),
    )

    stored = pd.read_parquet(tmp_path / "raw" / "symbol=000001" / "year=2024" / "data.parquet")
    assert report.downloaded_symbols == ("000001", "000002")
    assert {"日期", "股票代码", "开盘", "最高", "最低", "收盘", "成交量", "成交额"}.issubset(stored.columns)
    assert stored["股票代码"].tolist() == ["000001"]


def test_download_universe_logs_progress_for_each_symbol(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    downloader = MarketDataDownloader(
        provider=FakeProvider(),
        raw_dir=tmp_path / "raw",
        metadata_dir=tmp_path / "metadata",
        max_retries=1,
        retry_delay_seconds=0.0,
    )
    caplog.set_level(logging.INFO)

    downloader.download_universe(
        index_codes=["000300", "000905"],
        start_date=date(2024, 1, 1),
        end_date=None,
        snapshot_date=date(2024, 1, 5),
    )

    assert "下载进度 1/3：000001" in caplog.messages
    assert "下载进度 3/3：600000" in caplog.messages
