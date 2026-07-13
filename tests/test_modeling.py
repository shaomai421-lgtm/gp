from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def _labeled_frame() -> pd.DataFrame:
    dates = pd.bdate_range("2022-11-01", periods=600)
    rows: list[dict[str, object]] = []
    for date_position, trade_date in enumerate(dates):
        for symbol_number in range(1, 7):
            rows.append(
                {
                    "trade_date": trade_date,
                    "symbol": f"{symbol_number:06d}",
                    "return_1d": symbol_number / 100 + date_position / 10000,
                    "return_5d": symbol_number / 50,
                    "return_20d": date_position / 1000,
                    "ma_ratio_5": symbol_number / 1000,
                    "ma_ratio_20": date_position / 10000,
                    "volatility_20d": 0.01 * symbol_number,
                    "volume_ratio_5": 0.1,
                    "turnover_ratio_5": 0.2,
                    "target_top_20pct": int(symbol_number == 6),
                }
            )
    return pd.DataFrame(rows)


def test_time_split_purges_twenty_trade_days_before_boundaries() -> None:
    from a_share_quant.modeling import TemporalSplitConfig, split_labeled_frame

    frame = _labeled_frame()
    result = split_labeled_frame(
        frame,
        TemporalSplitConfig(train_end="2022-12-31", validation_end="2023-12-31", purge_trade_days=20),
    )

    assert result.train["trade_date"].max() < pd.Timestamp("2022-12-31")
    assert result.validation["trade_date"].min() >= pd.Timestamp("2023-01-01")
    assert result.validation["trade_date"].max() < pd.Timestamp("2023-12-31")
    assert result.test["trade_date"].min() >= pd.Timestamp("2024-01-01")
    assert set(result.train["trade_date"]).isdisjoint(result.validation["trade_date"])
    assert set(result.validation["trade_date"]).isdisjoint(result.test["trade_date"])


def test_trainer_returns_probability_scores_and_metrics_for_test_period() -> None:
    from a_share_quant.modeling import LightGBMTrainer, TemporalSplitConfig

    result = LightGBMTrainer().train(
        _labeled_frame(),
        TemporalSplitConfig(train_end="2022-12-31", validation_end="2023-12-31", purge_trade_days=20),
    )

    assert set(result.metrics) == {"roc_auc", "pr_auc", "log_loss", "accuracy", "top_decile_hit_rate"}
    assert result.test_scores["score_probability"].between(0, 1).all()
    assert result.test_scores["score_rank"].ge(1).all()
    assert result.test_scores["trade_date"].min() >= pd.Timestamp("2024-01-01")


def test_trainer_refits_and_scores_latest_clean_trade_date() -> None:
    from a_share_quant.modeling import LightGBMTrainer, TemporalSplitConfig

    trainer = LightGBMTrainer()
    trained = trainer.train(
        _labeled_frame(),
        TemporalSplitConfig(train_end="2022-12-31", validation_end="2023-12-31", purge_trade_days=20),
    )
    latest = trainer.refit_and_score_latest(
        _labeled_frame(),
        _clean_bars(),
        {f"{number:06d}" for number in range(1, 7)},
        trained,
    )

    assert latest["trade_date"].nunique() == 1
    assert latest["trade_date"].iloc[0] == pd.Timestamp("2024-03-01")
    assert latest["score_probability"].between(0, 1).all()
    assert latest["score_rank"].tolist() == list(range(1, 7))


def test_persist_training_run_writes_model_scores_and_report(tmp_path: Path) -> None:
    from a_share_quant.modeling import LightGBMTrainer, TemporalSplitConfig, persist_training_run

    trainer = LightGBMTrainer()
    trained = trainer.train(
        _labeled_frame(), TemporalSplitConfig(train_end="2022-12-31", validation_end="2023-12-31", purge_trade_days=20)
    )
    latest = trainer.refit_and_score_latest(
        _labeled_frame(), _clean_bars(), {f"{number:06d}" for number in range(1, 7)}, trained
    )

    result = persist_training_run(trained, latest, tmp_path / "models", tmp_path / "scores", tmp_path / "metadata")

    assert result.model_path.exists()
    assert result.test_score_paths
    assert result.latest_score_path.exists()
    assert result.report_path.exists()
    report = json.loads(result.report_path.read_text(encoding="utf-8"))
    assert report["model_parameters"]["objective"] == "binary"
    assert set(report["feature_importance"]) == {"split", "gain"}
    assert set(report["feature_importance"]["split"]) == set(trained.model.feature_name_)


def _clean_bars() -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-01", periods=45)
    rows: list[dict[str, object]] = []
    for day, trade_date in enumerate(dates):
        for number in range(1, 7):
            close = 10.0 * (1.0 + number / 100) ** day
            rows.append(
                {"trade_date": trade_date, "symbol": f"{number:06d}", "open": close, "high": close, "low": close,
                 "close": close, "volume": 1000.0, "amount": close * 1000}
            )
    return pd.DataFrame(rows)
