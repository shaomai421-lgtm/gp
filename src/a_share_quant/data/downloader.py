"""Download current index constituents and A-share daily market data."""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import asdict, dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Protocol
from uuid import uuid4

import pandas as pd

from a_share_quant.exceptions import ProviderDataError, StorageError

LOGGER = logging.getLogger(__name__)
CONSTITUENT_SYMBOL_COLUMN = "成分券代码"
CONSTITUENT_NAME_COLUMN = "成分券名称"
SINA_RAW_COLUMN_MAPPING = {
    "date": "日期",
    "open": "开盘",
    "high": "最高",
    "low": "最低",
    "close": "收盘",
    "volume": "成交量",
    "amount": "成交额",
}


class MarketDataProvider(Protocol):
    """Minimal provider contract used by the downloader."""

    def get_constituents(self, index_code: str) -> pd.DataFrame:
        """Return latest constituents for an index."""

    def get_daily_history(
        self, symbol: str, start_date: date, end_date: date | None
    ) -> pd.DataFrame:
        """Return unadjusted daily bars for one stock."""


class AkShareProvider:
    """AkShare implementation of the market-data provider contract."""

    def get_constituents(self, index_code: str) -> pd.DataFrame:
        try:
            import akshare as ak  # type: ignore[import-untyped]

            return pd.DataFrame(ak.index_stock_cons_csindex(symbol=index_code))
        except Exception as error:  # pragma: no cover - upstream integration
            raise ProviderDataError(f"获取指数 {index_code} 成分股失败: {error}") from error

    def get_daily_history(
        self, symbol: str, start_date: date, end_date: date | None
    ) -> pd.DataFrame:
        try:
            import akshare as ak

            return pd.DataFrame(
                ak.stock_zh_a_daily(
                    symbol=self._sina_symbol(symbol),
                    start_date=start_date.strftime("%Y%m%d"),
                    end_date=(end_date or date.today()).strftime("%Y%m%d"),
                    adjust="",
                )
            )
        except Exception as error:  # pragma: no cover - upstream integration
            raise ProviderDataError(f"获取股票 {symbol} 日线失败: {error}") from error

    @staticmethod
    def _sina_symbol(symbol: str) -> str:
        """Convert a six-digit A-share code to the Sina market-prefixed form."""
        return f"{'sh' if symbol.startswith(('5', '6', '9')) else 'sz'}{symbol}"


@dataclass(frozen=True)
class DownloadReport:
    """Summary of one universe-download attempt."""

    constituent_count: int
    downloaded_symbols: tuple[str, ...]
    failed_symbols: tuple[str, ...]
    snapshot_path: Path
    manifest_path: Path
    generated_at: datetime


class MarketDataDownloader:
    """Persist current constituent snapshots and daily histories as Parquet."""

    def __init__(
        self,
        provider: MarketDataProvider,
        raw_dir: Path,
        metadata_dir: Path,
        max_retries: int,
        retry_delay_seconds: float,
    ) -> None:
        if max_retries < 1:
            raise ValueError("max_retries 必须大于等于 1")
        self._provider = provider
        self._raw_dir = raw_dir
        self._metadata_dir = metadata_dir
        self._max_retries = max_retries
        self._retry_delay_seconds = retry_delay_seconds

    def download_universe(
        self,
        index_codes: list[str],
        start_date: date,
        end_date: date | None,
        snapshot_date: date | None = None,
    ) -> DownloadReport:
        """Download constituent snapshot and individual daily histories.

        A failed stock does not discard successfully written stocks; its symbol is
        captured in the returned report and manifest for a later retry.
        """
        if not index_codes:
            raise ValueError("至少需要一个指数代码")
        effective_snapshot_date = snapshot_date or date.today()
        constituents = self._collect_constituents(index_codes)
        snapshot_path = self._write_snapshot(constituents, effective_snapshot_date)
        downloaded: list[str] = []
        failed: list[str] = []
        symbols = constituents["symbol"].tolist()
        for position, symbol in enumerate(symbols, start=1):
            LOGGER.info("下载进度 %s/%s：%s", position, len(symbols), symbol)
            try:
                history = self._with_retry(symbol, start_date, end_date)
                self._write_history(symbol, history)
                downloaded.append(symbol)
            except ProviderDataError:
                LOGGER.exception("股票 %s 下载失败，已记录以便后续重试", symbol)
                failed.append(symbol)
        report = DownloadReport(
            constituent_count=len(constituents),
            downloaded_symbols=tuple(downloaded),
            failed_symbols=tuple(failed),
            snapshot_path=snapshot_path,
            manifest_path=self._manifest_path(effective_snapshot_date),
            generated_at=datetime.now(),
        )
        self._write_manifest(report)
        return report

    def _collect_constituents(self, index_codes: list[str]) -> pd.DataFrame:
        frames: list[pd.DataFrame] = []
        for index_code in index_codes:
            frame = self._provider.get_constituents(index_code).copy()
            if CONSTITUENT_SYMBOL_COLUMN not in frame.columns:
                raise ProviderDataError("成分股数据缺少股票代码列")
            selected = pd.DataFrame(
                {
                    "symbol": frame[CONSTITUENT_SYMBOL_COLUMN].astype(str).str.zfill(6),
                    "name": frame.get(CONSTITUENT_NAME_COLUMN, pd.Series("", index=frame.index)).astype(str),
                    "index_code": index_code,
                }
            )
            frames.append(selected)
        combined = pd.concat(frames, ignore_index=True)
        return combined.drop_duplicates(subset=["symbol"], keep="first").sort_values("symbol").reset_index(drop=True)

    def _with_retry(self, symbol: str, start_date: date, end_date: date | None) -> pd.DataFrame:
        last_error: Exception | None = None
        for attempt in range(1, self._max_retries + 1):
            try:
                history = self._provider.get_daily_history(symbol, start_date, end_date)
                if history.empty:
                    raise ProviderDataError(f"股票 {symbol} 未返回日线数据")
                return history
            except Exception as error:
                last_error = error
                LOGGER.warning("股票 %s 第 %s/%s 次下载失败: %s", symbol, attempt, self._max_retries, error)
                if attempt < self._max_retries and self._retry_delay_seconds > 0:
                    time.sleep(self._retry_delay_seconds)
        raise ProviderDataError(f"股票 {symbol} 下载重试耗尽") from last_error

    def _write_snapshot(self, constituents: pd.DataFrame, snapshot_date: date) -> Path:
        destination = (
            self._metadata_dir
            / "constituents"
            / f"snapshot_date={snapshot_date.isoformat()}"
            / "data.parquet"
        )
        self._atomic_write_parquet(constituents, destination)
        return destination

    def _write_history(self, symbol: str, history: pd.DataFrame) -> None:
        working = history.rename(columns=SINA_RAW_COLUMN_MAPPING).copy()
        if "日期" not in working.columns:
            raise ProviderDataError(f"股票 {symbol} 日线数据缺少日期列")
        parsed_dates = pd.to_datetime(working["日期"], errors="coerce")
        if parsed_dates.isna().any():
            raise ProviderDataError(f"股票 {symbol} 日线数据包含无法解析的日期")
        working["股票代码"] = symbol
        working["symbol"] = symbol
        working["year"] = parsed_dates.dt.year
        for year, partition in working.groupby("year", sort=True):
            destination = self._raw_dir / f"symbol={symbol}" / f"year={year}" / "data.parquet"
            if destination.exists():
                previous = pd.read_parquet(destination)
                partition = pd.concat([previous, partition], ignore_index=True)
                partition = partition.drop_duplicates().reset_index(drop=True)
            self._atomic_write_parquet(partition.drop(columns=["year"]), destination)

    def _manifest_path(self, snapshot_date: date) -> Path:
        return self._metadata_dir / "manifests" / f"download_{snapshot_date.isoformat()}.json"

    def _write_manifest(self, report: DownloadReport) -> None:
        payload = asdict(report)
        payload["snapshot_path"] = str(report.snapshot_path)
        payload["manifest_path"] = str(report.manifest_path)
        payload["generated_at"] = report.generated_at.isoformat()
        destination = report.manifest_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
        try:
            temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(temporary, destination)
        except OSError as error:
            raise StorageError(f"无法写入下载清单: {destination}") from error

    @staticmethod
    def _atomic_write_parquet(frame: pd.DataFrame, destination: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.stem}.{uuid4().hex}.tmp.parquet")
        try:
            frame.to_parquet(temporary, index=False)
            os.replace(temporary, destination)
        except (OSError, ValueError) as error:
            raise StorageError(f"无法写入 Parquet 文件: {destination}") from error
