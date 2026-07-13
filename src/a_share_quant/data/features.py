"""Build leakage-safe daily technical features and classification labels."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from math import ceil
from typing import Collection

import pandas as pd

from a_share_quant.exceptions import ProviderDataError

LOGGER = logging.getLogger(__name__)

REQUIRED_COLUMNS = ("trade_date", "symbol", "open", "high", "low", "close", "volume", "amount")
FEATURE_COLUMNS = (
    "return_1d",
    "return_5d",
    "return_20d",
    "ma_ratio_5",
    "ma_ratio_20",
    "volatility_20d",
    "volume_ratio_5",
    "turnover_ratio_5",
)


@dataclass(frozen=True)
class FeatureFrameResult:
    """Feature-label frame with auditable row counts."""

    frame: pd.DataFrame
    input_rows: int
    dropped_rows: int
    feature_columns: tuple[str, ...]


class FeatureLabelBuilder:
    """Compute historical technical features and future-return classification labels."""

    def build_frame(
        self, clean_frame: pd.DataFrame, universe_symbols: Collection[str]
    ) -> FeatureFrameResult:
        """Return a labeled frame without changing the supplied market data."""
        missing_columns = [column for column in REQUIRED_COLUMNS if column not in clean_frame.columns]
        if missing_columns:
            raise ProviderDataError(f"特征输入缺少字段: {', '.join(missing_columns)}")
        working = clean_frame.loc[:, REQUIRED_COLUMNS].copy()
        working["trade_date"] = pd.to_datetime(working["trade_date"], errors="coerce")
        working["symbol"] = working["symbol"].astype("string").str.strip().str.zfill(6)
        for column in ("close", "volume", "amount"):
            working[column] = pd.to_numeric(working[column], errors="coerce")
        if working[["trade_date", "symbol", "close", "volume", "amount"]].isna().any(axis=None):
            raise ProviderDataError("特征输入包含无法解析的必填值")
        if working.duplicated(["symbol", "trade_date"]).any():
            raise ProviderDataError("特征输入包含重复的 symbol 与 trade_date")
        symbols = {str(symbol).strip().zfill(6) for symbol in universe_symbols}
        filtered = working.loc[working["symbol"].isin(symbols)].copy()
        if filtered.empty:
            raise ProviderDataError("股票池与清洗行情没有交集")
        filtered = filtered.sort_values(["symbol", "trade_date"], kind="stable").reset_index(drop=True)
        grouped = filtered.groupby("symbol", group_keys=False, sort=False)
        filtered["return_1d"] = grouped["close"].pct_change(1)
        filtered["return_5d"] = grouped["close"].pct_change(5)
        filtered["return_20d"] = grouped["close"].pct_change(20)
        close_ma_5 = grouped["close"].transform(lambda series: series.rolling(5).mean())
        close_ma_20 = grouped["close"].transform(lambda series: series.rolling(20).mean())
        filtered["ma_ratio_5"] = filtered["close"] / close_ma_5 - 1
        filtered["ma_ratio_20"] = filtered["close"] / close_ma_20 - 1
        filtered["volatility_20d"] = filtered.groupby("symbol", sort=False)["return_1d"].transform(
            lambda series: series.rolling(20).std()
        )
        volume_ma_5 = grouped["volume"].transform(lambda series: series.rolling(5).mean())
        amount_ma_5 = grouped["amount"].transform(lambda series: series.rolling(5).mean())
        filtered["volume_ratio_5"] = filtered["volume"] / volume_ma_5 - 1
        filtered["turnover_ratio_5"] = filtered["amount"] / amount_ma_5 - 1
        filtered["future_return_20d"] = grouped["close"].shift(-20) / filtered["close"] - 1
        complete = filtered.dropna(subset=[*FEATURE_COLUMNS, "future_return_20d"]).copy()
        if complete.empty:
            return FeatureFrameResult(self._empty_frame(), len(clean_frame), len(clean_frame), FEATURE_COLUMNS)
        complete["excess_return_20d"] = complete["future_return_20d"] - complete.groupby("trade_date")[
            "future_return_20d"
        ].transform("mean")
        counts = complete.groupby("trade_date")["symbol"].transform("size")
        complete = complete.loc[counts >= 5].copy()
        if complete.empty:
            return FeatureFrameResult(self._empty_frame(), len(clean_frame), len(clean_frame), FEATURE_COLUMNS)
        ranks = complete.groupby("trade_date")["excess_return_20d"].rank(method="first", ascending=False)
        thresholds = complete.groupby("trade_date")["symbol"].transform("size").map(
            lambda count: ceil(int(count) * 0.2)
        )
        complete["target_top_20pct"] = (ranks <= thresholds).astype("int64")
        columns = [
            "trade_date",
            "symbol",
            "close",
            *FEATURE_COLUMNS,
            "future_return_20d",
            "excess_return_20d",
            "target_top_20pct",
        ]
        output = complete.loc[:, columns].sort_values(["trade_date", "symbol"], kind="stable").reset_index(drop=True)
        LOGGER.info(
            "特征标签构建完成: 输入=%s, 输出=%s, 股票=%s",
            len(clean_frame),
            len(output),
            output["symbol"].nunique(),
        )
        return FeatureFrameResult(output, len(clean_frame), len(clean_frame) - len(output), FEATURE_COLUMNS)

    @staticmethod
    def _empty_frame() -> pd.DataFrame:
        return pd.DataFrame(
            columns=[
                "trade_date",
                "symbol",
                "close",
                *FEATURE_COLUMNS,
                "future_return_20d",
                "excess_return_20d",
                "target_top_20pct",
            ]
        )
