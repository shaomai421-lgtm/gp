from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from a_share_quant.exceptions import ProviderDataError


def _bars(periods: int = 45, symbols: int = 5) -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-01", periods=periods)
    frames: list[pd.DataFrame] = []
    for number in range(1, symbols + 1):
        multiplier = 1.0 + number / 100
        close = pd.Series([10.0 * multiplier**day for day in range(periods)])
        frames.append(
            pd.DataFrame(
                {
                    "trade_date": dates,
                    "symbol": f"{number:06d}",
                    "open": close,
                    "high": close,
                    "low": close,
                    "close": close,
                    "volume": 1000.0,
                    "amount": close * 1000,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_build_frame_calculates_historical_features_and_top_twenty_percent_label() -> None:
    from a_share_quant.data.features import FeatureLabelBuilder

    result = FeatureLabelBuilder().build_frame(_bars(), {f"{number:06d}" for number in range(1, 6)})

    first_day = result.frame["trade_date"].min()
    top_row = result.frame.loc[
        (result.frame["trade_date"] == first_day) & (result.frame["symbol"] == "000005")
    ].iloc[0]
    assert first_day == pd.Timestamp("2024-01-29")
    assert top_row["return_1d"] == pytest.approx(0.05)
    assert top_row["future_return_20d"] == pytest.approx(1.05**20 - 1)
    assert top_row["target_top_20pct"] == 1
    assert result.frame.groupby("trade_date")["target_top_20pct"].sum().eq(1).all()


def test_build_frame_excludes_incomplete_horizon_and_small_cross_sections() -> None:
    from a_share_quant.data.features import FeatureLabelBuilder

    result = FeatureLabelBuilder().build_frame(_bars(), {f"{number:06d}" for number in range(1, 6)})
    too_small = FeatureLabelBuilder().build_frame(_bars(), {"000001", "000002", "000003", "000004"})

    assert result.frame["trade_date"].max() == pd.Timestamp("2024-02-02")
    assert too_small.frame.empty


def test_build_frame_selects_ceil_twenty_percent_of_six_stocks() -> None:
    from a_share_quant.data.features import FeatureLabelBuilder

    result = FeatureLabelBuilder().build_frame(_bars(symbols=6), {f"{number:06d}" for number in range(1, 7)})

    assert result.frame.groupby("trade_date")["target_top_20pct"].sum().eq(2).all()


def test_build_frame_rejects_missing_columns_and_duplicate_keys() -> None:
    from a_share_quant.data.features import FeatureLabelBuilder

    frame = _bars()
    with pytest.raises(ProviderDataError, match="缺少字段"):
        FeatureLabelBuilder().build_frame(frame.drop(columns="amount"), {"000001"})
    with pytest.raises(ProviderDataError, match="重复"):
        FeatureLabelBuilder().build_frame(pd.concat([frame, frame.iloc[[0]]]), {"000001"})


def test_build_scoring_frame_keeps_latest_rows_without_future_labels() -> None:
    from a_share_quant.data.features import FeatureLabelBuilder

    frame = _bars()
    result = FeatureLabelBuilder().build_scoring_frame(frame, {f"{number:06d}" for number in range(1, 6)})

    assert result["trade_date"].max() == frame["trade_date"].max()
    assert "target_top_20pct" not in result.columns
    assert result["trade_date"].min() == pd.Timestamp("2024-01-29")


def test_build_writes_year_partition_report_and_manifest(tmp_path: Path) -> None:
    from a_share_quant.data.features import FeatureLabelBuilder

    clean_path = tmp_path / "clean" / "symbol=000001" / "year=2024" / "data.parquet"
    clean_path.parent.mkdir(parents=True)
    _bars().to_parquet(clean_path, index=False)

    result = FeatureLabelBuilder(metadata_dir=tmp_path / "metadata").build(
        tmp_path / "clean", {f"{number:06d}" for number in range(1, 6)}, tmp_path / "features"
    )

    assert result.output_paths == (tmp_path / "features" / "year=2024" / "data.parquet",)
    assert pd.read_parquet(result.output_paths[0])["target_top_20pct"].isin([0, 1]).all()
    assert result.report_path.exists()
    assert result.manifest_path.exists()
