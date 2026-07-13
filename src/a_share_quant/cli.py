"""Command-line entry points for first-version data operations."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Sequence, cast
from uuid import uuid4

import pandas as pd

from a_share_quant.backtesting import BacktestRunResult, BacktestSettings, WeeklyBacktester, persist_backtest_run
from a_share_quant.config import load_config
from a_share_quant.data.cleaner import MarketDataCleaner
from a_share_quant.data.downloader import AkShareProvider, DownloadReport, MarketDataDownloader
from a_share_quant.data.features import FeatureLabelBuilder, FeatureLabelResult
from a_share_quant.data.integrity import DataIntegrityChecker, QualityReport
from a_share_quant.exceptions import AShareQuantError, ProviderDataError
from a_share_quant.modeling import LightGBMTrainer, ModelRunResult, TemporalSplitConfig, persist_training_run

LOGGER = logging.getLogger(__name__)


def main(arguments: Sequence[str] | None = None) -> int:
    """Run a data command and return a process-compatible exit code."""
    parser = _build_parser()
    args = parser.parse_args(arguments)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    try:
        if args.command == "download":
            return _download(Path(args.config))
        if args.command == "clean":
            return _clean(Path(args.input), Path(args.output), Path(args.quarantine))
        if args.command == "check":
            return _check(Path(args.input))
        if args.command == "batch-clean":
            return _batch_clean(
                raw_dir=Path(args.raw_dir),
                clean_dir=Path(args.clean_dir),
                quarantine_dir=Path(args.quarantine_dir),
                quality_dir=Path(args.quality_dir),
            )
        if args.command == "features":
            return _features(Path(args.config), args.snapshot)
        if args.command == "train":
            return _train(Path(args.config))
        if args.command == "backtest":
            return _backtest(Path(args.config))
        parser.error(f"未知命令: {args.command}")
    except (AShareQuantError, OSError, ValueError, RuntimeError) as error:
        LOGGER.exception("命令执行失败: %s", error)
        return 1
    return 2


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="A股量化选股项目的数据工具")
    subparsers = parser.add_subparsers(dest="command", required=True)
    download = subparsers.add_parser("download", help="下载最新成分股快照与日线")
    download.add_argument("--config", default="config.yaml", help="YAML 配置文件路径")
    clean = subparsers.add_parser("clean", help="清洗一个原始 Parquet 文件")
    clean.add_argument("--input", required=True, help="原始 Parquet 文件")
    clean.add_argument("--output", required=True, help="清洗后 Parquet 文件")
    clean.add_argument("--quarantine", required=True, help="隔离行 Parquet 文件")
    check = subparsers.add_parser("check", help="检查一个清洗后 Parquet 文件")
    check.add_argument("--input", required=True, help="清洗后 Parquet 文件")
    batch_clean = subparsers.add_parser("batch-clean", help="批量清洗并检查全部原始 Parquet 分区")
    batch_clean.add_argument("--raw-dir", default="data/raw", help="原始分区根目录")
    batch_clean.add_argument("--clean-dir", default="data/clean", help="清洗后分区根目录")
    batch_clean.add_argument("--quarantine-dir", default="data/quarantine", help="隔离分区根目录")
    batch_clean.add_argument("--quality-dir", default="data/metadata/quality", help="质量报告根目录")
    features = subparsers.add_parser("features", help="Build technical features and 20-day labels")
    features.add_argument("--config", default="config.yaml", help="YAML configuration path")
    features.add_argument("--snapshot", type=Path, default=None, help="Constituent snapshot Parquet path")
    train = subparsers.add_parser("train", help="Train LightGBM and generate stock scores")
    train.add_argument("--config", default="config.yaml", help="YAML configuration path")
    backtest = subparsers.add_parser("backtest", help="Run the weekly test-period portfolio backtest")
    backtest.add_argument("--config", default="config.yaml", help="YAML configuration path")
    return parser


def _download(config_path: Path) -> int:
    config = load_config(config_path)
    downloader = MarketDataDownloader(
        provider=AkShareProvider(),
        raw_dir=config.raw_dir,
        metadata_dir=config.metadata_dir,
        max_retries=config.max_retries,
        retry_delay_seconds=config.retry_delay_seconds,
    )
    report = downloader.download_universe(
        index_codes=list(config.universe_index_codes),
        start_date=config.start_date,
        end_date=config.end_date,
        snapshot_date=date.today(),
    )
    print(json.dumps(_serializable_dict(report), ensure_ascii=False, indent=2))
    return 0 if not report.failed_symbols else 1


def _clean(input_path: Path, output_path: Path, quarantine_path: Path) -> int:
    raw_frame = pd.read_parquet(input_path)
    result = MarketDataCleaner().clean(raw_frame)
    _atomic_write(result.clean_frame, output_path)
    _atomic_write(result.quarantine_frame, quarantine_path)
    LOGGER.info("清洗文件已写入: %s", output_path)
    return 0


def _check(input_path: Path) -> int:
    report = DataIntegrityChecker().check(pd.read_parquet(input_path))
    print(json.dumps(_serializable_dict(report), ensure_ascii=False, indent=2))
    return 0 if report.is_valid else 1


def _features(config_path: Path, snapshot_path: Path | None) -> int:
    config = load_config(config_path)
    selected_snapshot = snapshot_path or _latest_snapshot_path(config.metadata_dir)
    snapshot = pd.read_parquet(selected_snapshot)
    if "symbol" not in snapshot.columns:
        raise ProviderDataError(f"Constituent snapshot has no symbol column: {selected_snapshot}")
    symbols = set(snapshot["symbol"].astype("string").str.strip().str.zfill(6))
    report = FeatureLabelBuilder(metadata_dir=config.metadata_dir).build(
        config.clean_dir, symbols, config.features_dir
    )
    print(json.dumps(_serializable_dict(report), ensure_ascii=False, indent=2))
    return 0


def _latest_snapshot_path(metadata_dir: Path) -> Path:
    snapshots = sorted((metadata_dir / "constituents").glob("snapshot_date=*/data.parquet"))
    if not snapshots:
        raise ProviderDataError(f"No constituent snapshot found: {metadata_dir / 'constituents'}")
    return snapshots[-1]


def _train(config_path: Path) -> int:
    config = load_config(config_path)
    feature_paths = sorted(config.features_dir.rglob("data.parquet"))
    clean_paths = sorted(config.clean_dir.rglob("data.parquet"))
    if not feature_paths or not clean_paths:
        raise ProviderDataError("缺少特征或清洗行情分区，无法训练模型")
    labeled_frame = pd.concat([pd.read_parquet(path) for path in feature_paths], ignore_index=True)
    clean_frame = pd.concat([pd.read_parquet(path) for path in clean_paths], ignore_index=True)
    snapshot = pd.read_parquet(_latest_snapshot_path(config.metadata_dir))
    if "symbol" not in snapshot.columns:
        raise ProviderDataError("成分股快照缺少 symbol 字段")
    symbols = set(snapshot["symbol"].astype("string").str.strip().str.zfill(6))
    trainer = LightGBMTrainer()
    trained = trainer.train(labeled_frame, TemporalSplitConfig())
    latest_scores = trainer.refit_and_score_latest(labeled_frame, clean_frame, symbols, trained)
    result = persist_training_run(trained, latest_scores, config.model_dir, config.scores_dir, config.metadata_dir)
    print(json.dumps(_serializable_dict(result), ensure_ascii=False, indent=2))
    return 0


def _backtest(config_path: Path) -> int:
    config = load_config(config_path)
    score_paths = sorted((config.scores_dir / "test").rglob("data.parquet"))
    clean_paths = sorted(config.clean_dir.rglob("data.parquet"))
    if not score_paths or not clean_paths:
        raise ProviderDataError("Missing test scores or clean price partitions for backtest")
    scores = pd.concat([pd.read_parquet(path) for path in score_paths], ignore_index=True)
    bars = pd.concat([pd.read_parquet(path) for path in clean_paths], ignore_index=True)
    scores["trade_date"] = pd.to_datetime(scores["trade_date"], errors="coerce")
    bars["trade_date"] = pd.to_datetime(bars["trade_date"], errors="coerce")
    if scores["trade_date"].isna().any() or bars["trade_date"].isna().any():
        raise ProviderDataError("Backtest inputs contain an invalid trade date")
    first_signal_date = scores["trade_date"].min()
    last_signal_date = scores["trade_date"].max()
    execution_dates = bars.loc[bars["trade_date"] > last_signal_date, "trade_date"]
    if execution_dates.empty:
        raise ProviderDataError("No next market session exists after the final score date")
    backtest_end_date = execution_dates.min()
    bars = bars.loc[(bars["trade_date"] >= first_signal_date) & (bars["trade_date"] <= backtest_end_date)].copy()
    settings = BacktestSettings(
        initial_cash=config.backtest_initial_cash,
        target_count=config.backtest_target_count,
        commission_rate=config.commission_rate,
        minimum_commission=config.minimum_commission,
        sell_stamp_duty_rate=config.sell_stamp_duty_rate,
        slippage_rate=config.slippage_rate,
        lot_size=config.backtest_lot_size,
    )
    result = WeeklyBacktester(settings).run(scores, bars)
    run = persist_backtest_run(result, settings, config.backtest_dir, config.metadata_dir)
    print(json.dumps(_serializable_dict(run), ensure_ascii=False, indent=2))
    return 0


def _batch_clean(raw_dir: Path, clean_dir: Path, quarantine_dir: Path, quality_dir: Path) -> int:
    raw_paths = sorted(raw_dir.rglob("data.parquet"))
    processed_partitions = 0
    skipped_partitions = 0
    processing_failures: list[str] = []
    quality_failures: list[str] = []
    total_partitions = len(raw_paths)
    for position, raw_path in enumerate(raw_paths, start=1):
        relative_path = raw_path.relative_to(raw_dir)
        clean_path = clean_dir / relative_path
        quarantine_path = quarantine_dir / relative_path
        quality_path = (quality_dir / relative_path).with_suffix(".json")
        if clean_path.exists() and quarantine_path.exists() and quality_path.exists():
            skipped_partitions += 1
            continue
        if position == 1 or position % 100 == 0 or position == total_partitions:
            LOGGER.info("批量处理进度 %s/%s: %s", position, total_partitions, relative_path)
        try:
            result = MarketDataCleaner().clean(pd.read_parquet(raw_path))
            _atomic_write(result.clean_frame, clean_path)
            _atomic_write(result.quarantine_frame, quarantine_path)
            quality_report = DataIntegrityChecker().check(result.clean_frame)
            _atomic_write_json(_serializable_dict(quality_report), quality_path)
            if not quality_report.is_valid:
                quality_failures.append(str(relative_path))
            processed_partitions += 1
        except (AShareQuantError, OSError, ValueError, RuntimeError) as error:
            LOGGER.exception("批处理分区失败 %s: %s", relative_path, error)
            processing_failures.append(str(relative_path))
    summary = {
        "total_partitions": total_partitions,
        "processed_partitions": processed_partitions,
        "skipped_partitions": skipped_partitions,
        "processing_failure_count": len(processing_failures),
        "quality_failure_count": len(quality_failures),
        "processing_failures": processing_failures,
        "quality_failures": quality_failures,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if not processing_failures and not quality_failures else 1


def _atomic_write(frame: pd.DataFrame, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.stem}.{uuid4().hex}.tmp.parquet")
    try:
        frame.to_parquet(temporary, index=False)
        os.replace(temporary, destination)
    except OSError as error:
        raise RuntimeError(f"无法写入 Parquet 文件: {destination}") from error


def _atomic_write_json(payload: dict[str, object], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.stem}.{uuid4().hex}.tmp.json")
    try:
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        os.replace(temporary, destination)
    except OSError as error:
        raise RuntimeError(f"无法写入质量报告: {destination}") from error


def _serializable_dict(
    value: DownloadReport | QualityReport | FeatureLabelResult | ModelRunResult | BacktestRunResult,
) -> dict[str, object]:
    payload = asdict(value)
    return cast(dict[str, object], json.loads(json.dumps(payload, default=str)))


if __name__ == "__main__":
    sys.exit(main())
