"""Time-safe LightGBM model training and stock-score generation."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime
from math import ceil
from pathlib import Path
from uuid import uuid4

import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from sklearn.metrics import (  # type: ignore[import-untyped]
    accuracy_score,
    average_precision_score,
    log_loss,
    roc_auc_score,
)

from a_share_quant.data.features import FEATURE_COLUMNS, FeatureLabelBuilder
from a_share_quant.exceptions import ProviderDataError, StorageError


@dataclass(frozen=True)
class TemporalSplitConfig:
    """Year boundaries and label-horizon purge window for model evaluation."""

    train_end: str = "2022-12-31"
    validation_end: str = "2024-12-31"
    purge_trade_days: int = 20


@dataclass(frozen=True)
class TemporalSplit:
    """Leakage-safe chronological data partitions."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


@dataclass(frozen=True)
class TrainingResult:
    """Fitted estimator, independent scores, and evaluation metrics."""

    model: LGBMClassifier
    split: TemporalSplit
    metrics: dict[str, float]
    test_scores: pd.DataFrame
    best_iteration: int


@dataclass(frozen=True)
class ModelRunResult:
    """Persisted model, score, and metric artifact locations."""

    model_path: Path
    test_score_paths: tuple[Path, ...]
    latest_score_path: Path
    report_path: Path
    generated_at: datetime


class LightGBMTrainer:
    """Fit a binary classifier using chronological train-validation-test data."""

    def train(self, frame: pd.DataFrame, config: TemporalSplitConfig) -> TrainingResult:
        """Fit on the training partition and evaluate only on the independent test partition."""
        required = [*FEATURE_COLUMNS, "target_top_20pct"]
        missing = [column for column in required if column not in frame.columns]
        if missing:
            raise ProviderDataError(f"模型数据缺少字段: {', '.join(missing)}")
        split = split_labeled_frame(frame, config)
        if split.train.empty or split.validation.empty or split.test.empty:
            raise ProviderDataError("模型时间分段为空")
        model = LGBMClassifier(
            objective="binary",
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=31,
            random_state=42,
            n_jobs=1,
            verbosity=-1,
        )
        model.fit(
            split.train.loc[:, FEATURE_COLUMNS],
            split.train["target_top_20pct"],
            eval_set=[(split.validation.loc[:, FEATURE_COLUMNS], split.validation["target_top_20pct"])],
            eval_metric="binary_logloss",
            callbacks=[early_stopping(30, verbose=False)],
        )
        best_iteration = int(model.best_iteration_ or model.n_estimators)
        probabilities = model.predict_proba(split.test.loc[:, FEATURE_COLUMNS], num_iteration=best_iteration)[:, 1]
        scores = split.test.loc[:, ["trade_date", "symbol", "target_top_20pct"]].copy()
        scores["score_probability"] = probabilities
        scores["score_rank"] = scores.groupby("trade_date")["score_probability"].rank(
            method="first", ascending=False
        ).astype("int64")
        metrics = self._metrics(scores)
        return TrainingResult(model, split, metrics, scores, best_iteration)

    def refit_and_score_latest(
        self,
        labeled_frame: pd.DataFrame,
        clean_frame: pd.DataFrame,
        universe_symbols: set[str],
        trained: TrainingResult,
    ) -> pd.DataFrame:
        """Refit on non-test labels and score the latest trade date from clean bars."""
        refit_frame = pd.concat([trained.split.train, trained.split.validation], ignore_index=True)
        model = LGBMClassifier(
            objective="binary",
            n_estimators=trained.best_iteration,
            learning_rate=0.05,
            num_leaves=31,
            random_state=42,
            n_jobs=1,
            verbosity=-1,
        )
        model.fit(refit_frame.loc[:, FEATURE_COLUMNS], refit_frame["target_top_20pct"])
        feature_frame = FeatureLabelBuilder().build_scoring_frame(clean_frame, universe_symbols)
        latest_date = feature_frame["trade_date"].max()
        latest = feature_frame.loc[
            feature_frame["trade_date"] == latest_date, ["trade_date", "symbol", *FEATURE_COLUMNS]
        ].copy()
        latest["score_probability"] = model.predict_proba(latest.loc[:, FEATURE_COLUMNS])[:, 1]
        latest["score_rank"] = latest["score_probability"].rank(method="first", ascending=False).astype("int64")
        return latest.loc[:, ["trade_date", "symbol", "score_probability", "score_rank"]].sort_values(
            "score_rank"
        ).reset_index(drop=True)

    @staticmethod
    def _metrics(scores: pd.DataFrame) -> dict[str, float]:
        target = scores["target_top_20pct"]
        probability = scores["score_probability"]
        daily_count = scores.groupby("trade_date")["symbol"].transform("size")
        top_decile = scores.loc[scores["score_rank"] <= daily_count.map(lambda count: ceil(int(count) * 0.1))]
        return {
            "roc_auc": float(roc_auc_score(target, probability)),
            "pr_auc": float(average_precision_score(target, probability)),
            "log_loss": float(log_loss(target, probability, labels=[0, 1])),
            "accuracy": float(accuracy_score(target, probability >= 0.5)),
            "top_decile_hit_rate": float(top_decile["target_top_20pct"].mean()),
        }


def split_labeled_frame(frame: pd.DataFrame, config: TemporalSplitConfig) -> TemporalSplit:
    """Split label rows by date and purge the horizon preceding each boundary."""
    if "trade_date" not in frame.columns:
        raise ProviderDataError("模型数据缺少 trade_date 字段")
    working = frame.copy()
    working["trade_date"] = pd.to_datetime(working["trade_date"], errors="coerce")
    if working["trade_date"].isna().any():
        raise ProviderDataError("模型数据包含无法解析的 trade_date")
    dates = pd.DatetimeIndex(sorted(working["trade_date"].unique()))
    train_boundary = pd.Timestamp(config.train_end)
    validation_boundary = pd.Timestamp(config.validation_end)
    if train_boundary >= validation_boundary or config.purge_trade_days < 1:
        raise ValueError("时间切分边界或净化窗口无效")
    train_dates = dates[dates <= train_boundary]
    validation_dates = dates[(dates > train_boundary) & (dates <= validation_boundary)]
    test_dates = dates[dates > validation_boundary]
    if (
        len(train_dates) <= config.purge_trade_days
        or len(validation_dates) <= config.purge_trade_days
        or test_dates.empty
    ):
        raise ProviderDataError("模型数据不足以完成时间切分")
    train_keep = train_dates[: -config.purge_trade_days]
    validation_keep = validation_dates[: -config.purge_trade_days]
    return TemporalSplit(
        train=working.loc[working["trade_date"].isin(train_keep)].reset_index(drop=True),
        validation=working.loc[working["trade_date"].isin(validation_keep)].reset_index(drop=True),
        test=working.loc[working["trade_date"].isin(test_dates)].reset_index(drop=True),
    )


def persist_training_run(
    trained: TrainingResult, latest_scores: pd.DataFrame, model_dir: Path, scores_dir: Path, metadata_dir: Path
) -> ModelRunResult:
    """Atomically persist the fitted test model, sample-out scores, and metrics report."""
    model_path = model_dir / "lightgbm_model.txt"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_model = model_path.with_name(f".{model_path.name}.{uuid4().hex}.tmp")
    try:
        trained.model.booster_.save_model(str(temporary_model))
        os.replace(temporary_model, model_path)
    except OSError as error:
        raise StorageError(f"无法写入 LightGBM 模型: {model_path}") from error
    score_paths: list[Path] = []
    working = trained.test_scores.assign(year=trained.test_scores["trade_date"].dt.year)
    for year, partition in working.groupby("year", sort=True):
        destination = scores_dir / "test" / f"year={year}" / "data.parquet"
        _atomic_write_parquet(partition.drop(columns="year"), destination)
        score_paths.append(destination)
    latest_path = scores_dir / "latest" / "data.parquet"
    _atomic_write_parquet(latest_scores, latest_path)
    generated_at = datetime.now()
    report_path = metadata_dir / "models" / f"training_report_{generated_at:%Y%m%d_%H%M%S}.json"
    feature_names = trained.model.booster_.feature_name()
    feature_importance = {
        importance_type: {
            feature_name: float(importance)
            for feature_name, importance in zip(
                feature_names,
                trained.model.booster_.feature_importance(importance_type=importance_type),
                strict=True,
            )
        }
        for importance_type in ("split", "gain")
    }
    payload = {
        "metrics": trained.metrics,
        "best_iteration": trained.best_iteration,
        "feature_columns": list(FEATURE_COLUMNS),
        "model_parameters": trained.model.get_params(deep=False),
        "feature_importance": feature_importance,
        "sample_counts": {
            "train": len(trained.split.train),
            "validation": len(trained.split.validation),
            "test": len(trained.split.test),
        },
        "model_path": str(model_path),
        "test_score_paths": [str(path) for path in score_paths],
        "latest_score_path": str(latest_path),
        "generated_at": generated_at.isoformat(),
    }
    _atomic_write_json(payload, report_path)
    return ModelRunResult(model_path, tuple(score_paths), latest_path, report_path, generated_at)


def _atomic_write_parquet(frame: pd.DataFrame, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.stem}.{uuid4().hex}.tmp.parquet")
    try:
        frame.to_parquet(temporary, index=False)
        os.replace(temporary, destination)
    except (OSError, ValueError) as error:
        raise StorageError(f"无法写入模型评分: {destination}") from error


def _atomic_write_json(payload: dict[str, object], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.stem}.{uuid4().hex}.tmp.json")
    try:
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        os.replace(temporary, destination)
    except OSError as error:
        raise StorageError(f"无法写入模型报告: {destination}") from error
