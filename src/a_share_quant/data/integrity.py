"""Integrity checks for canonical daily A-share bars."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date

import pandas as pd

LOGGER = logging.getLogger(__name__)
REQUIRED_COLUMNS = ["trade_date", "symbol", "open", "high", "low", "close", "volume", "amount"]


@dataclass(frozen=True)
class QualityIssue:
    """One deterministic data-quality finding."""

    severity: str
    code: str
    message: str
    affected_rows: int


@dataclass(frozen=True)
class DataProfile:
    """Compact profile used to assess a data partition."""

    row_count: int
    symbol_count: int
    minimum_trade_date: date | None
    maximum_trade_date: date | None


@dataclass(frozen=True)
class QualityReport:
    """Quality report separating blocking errors from expected-data warnings."""

    profile: DataProfile
    errors: tuple[QualityIssue, ...]
    warnings: tuple[QualityIssue, ...]

    @property
    def is_valid(self) -> bool:
        """Whether no blocking errors were found."""
        return not self.errors


class DataIntegrityChecker:
    """Check canonical daily bars before later feature or backtest use."""

    def __init__(self, today: date | None = None) -> None:
        self._today = today or date.today()

    def check(
        self, frame: pd.DataFrame, expected_trading_days: pd.DatetimeIndex | None = None
    ) -> QualityReport:
        """Return validation findings without mutating the supplied data frame."""
        missing_columns = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
        if missing_columns:
            issue = QualityIssue("error", "missing_required_columns", f"缺少字段: {', '.join(missing_columns)}", 0)
            return QualityReport(DataProfile(0, 0, None, None), (issue,), ())
        working = frame.loc[:, REQUIRED_COLUMNS].copy()
        working["trade_date"] = pd.to_datetime(working["trade_date"], errors="coerce")
        errors: list[QualityIssue] = []
        warnings: list[QualityIssue] = []
        missing_values = working.isna().any(axis=1)
        if missing_values.any():
            errors.append(
                QualityIssue("error", "missing_required_value", "必填字段存在空值或无效日期", int(missing_values.sum()))
            )
        duplicate_keys = working.duplicated(["symbol", "trade_date"], keep=False)
        if duplicate_keys.any():
            errors.append(
                QualityIssue(
                    "error",
                    "duplicate_primary_key",
                    "symbol 与 trade_date 组合不唯一",
                    int(duplicate_keys.sum()),
                )
            )
        future_dates = working["trade_date"].dt.date > self._today
        if future_dates.any():
            errors.append(QualityIssue("error", "future_trade_date", "存在未来交易日", int(future_dates.sum())))
        valid_value_rows = ~missing_values
        invalid_ohlc = self._invalid_ohlc(working) & valid_value_rows
        if invalid_ohlc.any():
            errors.append(
                QualityIssue("error", "invalid_ohlc", "存在不满足 OHLC 或成交额约束的行情", int(invalid_ohlc.sum()))
            )
        unsorted = self._unsorted_symbols(working.loc[valid_value_rows])
        if unsorted:
            errors.append(QualityIssue("error", "unsorted_trade_date", "部分股票交易日未按升序排列", len(unsorted)))
        if expected_trading_days is not None:
            missing_days = self._missing_internal_days(working.loc[valid_value_rows], expected_trading_days)
            if missing_days:
                warnings.append(
                    QualityIssue(
                        "warning",
                        "missing_internal_trade_days",
                        "存在可能由停牌造成的内部交易日缺口",
                        missing_days,
                    )
                )
        profile = self._profile(working)
        report = QualityReport(profile, tuple(errors), tuple(warnings))
        LOGGER.info("完整性检查完成: 行数=%s, 错误=%s, 警告=%s", profile.row_count, len(errors), len(warnings))
        return report

    @staticmethod
    def _invalid_ohlc(frame: pd.DataFrame) -> pd.Series:
        numeric = frame[["open", "high", "low", "close", "volume", "amount"]].apply(pd.to_numeric, errors="coerce")
        prices = numeric[["open", "high", "low", "close"]]
        result = (
            (prices <= 0).any(axis=1)
            | (numeric["high"] < numeric[["open", "close", "low"]].max(axis=1))
            | (numeric["low"] > numeric[["open", "close", "high"]].min(axis=1))
            | (numeric["volume"] < 0)
            | (numeric["amount"] < 0)
        )
        return pd.Series(result, index=frame.index, dtype="bool")

    @staticmethod
    def _unsorted_symbols(frame: pd.DataFrame) -> list[str]:
        return [
            str(symbol)
            for symbol, group in frame.groupby("symbol", sort=False)
            if not group["trade_date"].is_monotonic_increasing
        ]

    @staticmethod
    def _missing_internal_days(frame: pd.DataFrame, expected_days: pd.DatetimeIndex) -> int:
        normalized_days = pd.DatetimeIndex(pd.to_datetime(expected_days)).normalize()
        missing_total = 0
        for _, group in frame.groupby("symbol", sort=False):
            observed = pd.DatetimeIndex(group["trade_date"]).normalize()
            if observed.empty:
                continue
            expected = normalized_days[(normalized_days >= observed.min()) & (normalized_days <= observed.max())]
            missing_total += len(expected.difference(observed))
        return missing_total

    @staticmethod
    def _profile(frame: pd.DataFrame) -> DataProfile:
        valid_dates = frame["trade_date"].dropna()
        return DataProfile(
            row_count=len(frame),
            symbol_count=frame["symbol"].nunique(dropna=True),
            minimum_trade_date=valid_dates.min().date() if not valid_dates.empty else None,
            maximum_trade_date=valid_dates.max().date() if not valid_dates.empty else None,
        )
