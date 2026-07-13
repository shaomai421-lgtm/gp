"""Clean raw AkShare daily bars into the project canonical schema."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd

from a_share_quant.exceptions import ProviderDataError

LOGGER = logging.getLogger(__name__)

CANONICAL_COLUMNS = [
    "trade_date",
    "symbol",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
]
RAW_COLUMN_MAPPING = {
    "日期": "trade_date",
    "股票代码": "symbol",
    "开盘": "open",
    "最高": "high",
    "最低": "low",
    "收盘": "close",
    "成交量": "volume",
    "成交额": "amount",
}


@dataclass(frozen=True)
class CleanResult:
    """Clean data, quarantined rows, and duplicate-removal metadata."""

    clean_frame: pd.DataFrame
    quarantine_frame: pd.DataFrame
    dropped_duplicate_rows: int


class MarketDataCleaner:
    """Map provider columns, standardize types, and quarantine invalid bars."""

    def clean(self, raw_frame: pd.DataFrame) -> CleanResult:
        """Return canonical daily bars without modifying the provided frame."""
        source_frame = raw_frame
        if "股票代码" not in source_frame.columns and "symbol" in source_frame.columns:
            source_frame = raw_frame.copy()
            source_frame["股票代码"] = source_frame["symbol"]
            LOGGER.info("使用兼容字段 symbol 补充原始股票代码")
        missing_columns = [column for column in RAW_COLUMN_MAPPING if column not in source_frame.columns]
        if missing_columns:
            raise ProviderDataError(f"原始行情缺少字段: {', '.join(missing_columns)}")
        renamed = source_frame.loc[:, list(RAW_COLUMN_MAPPING)].rename(columns=RAW_COLUMN_MAPPING).copy()
        before_deduplication = len(renamed)
        deduplicated = renamed.drop_duplicates().copy()
        dropped_duplicates = before_deduplication - len(deduplicated)
        normalized = self._normalize(deduplicated)
        invalid_required = normalized[CANONICAL_COLUMNS].isna().any(axis=1)
        invalid_ohlc = self._invalid_ohlc(normalized) & ~invalid_required
        quarantine = self._quarantine(normalized, invalid_required, invalid_ohlc)
        clean = normalized.loc[~(invalid_required | invalid_ohlc), CANONICAL_COLUMNS]
        clean = clean.sort_values(["symbol", "trade_date"], kind="stable").reset_index(drop=True)
        LOGGER.info(
            "行情清洗完成: 输入=%s, 有效=%s, 隔离=%s, 去重=%s",
            len(raw_frame),
            len(clean),
            len(quarantine),
            dropped_duplicates,
        )
        return CleanResult(clean, quarantine, dropped_duplicates)

    @staticmethod
    def _normalize(frame: pd.DataFrame) -> pd.DataFrame:
        normalized = frame.copy()
        normalized["trade_date"] = pd.to_datetime(
            normalized["trade_date"], format="%Y-%m-%d", errors="coerce"
        )
        normalized["symbol"] = normalized["symbol"].astype("string").str.strip().str.zfill(6)
        for column in ("open", "high", "low", "close", "volume", "amount"):
            normalized[column] = pd.to_numeric(normalized[column], errors="coerce")
        return normalized

    @staticmethod
    def _invalid_ohlc(frame: pd.DataFrame) -> pd.Series:
        prices = frame[["open", "high", "low", "close"]]
        return (
            (prices <= 0).any(axis=1)
            | (frame["high"] < frame[["open", "close", "low"]].max(axis=1))
            | (frame["low"] > frame[["open", "close", "high"]].min(axis=1))
            | (frame["volume"] < 0)
            | (frame["amount"] < 0)
        )

    @staticmethod
    def _quarantine(
        frame: pd.DataFrame, invalid_required: pd.Series, invalid_ohlc: pd.Series
    ) -> pd.DataFrame:
        quarantine = frame.loc[invalid_required | invalid_ohlc].copy()
        if quarantine.empty:
            quarantine["quarantine_reason"] = pd.Series(dtype="string")
            return quarantine
        quarantine["quarantine_reason"] = "invalid_ohlc"
        quarantine.loc[invalid_required, "quarantine_reason"] = "invalid_required_value"
        return quarantine.reset_index(drop=True)
