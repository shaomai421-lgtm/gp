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

from a_share_quant.config import load_config
from a_share_quant.data.cleaner import MarketDataCleaner
from a_share_quant.data.downloader import AkShareProvider, DownloadReport, MarketDataDownloader
from a_share_quant.data.integrity import DataIntegrityChecker, QualityReport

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
        parser.error(f"未知命令: {args.command}")
    except (OSError, ValueError, RuntimeError) as error:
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


def _atomic_write(frame: pd.DataFrame, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.stem}.{uuid4().hex}.tmp.parquet")
    try:
        frame.to_parquet(temporary, index=False)
        os.replace(temporary, destination)
    except OSError as error:
        raise RuntimeError(f"无法写入 Parquet 文件: {destination}") from error


def _serializable_dict(value: DownloadReport | QualityReport) -> dict[str, object]:
    payload = asdict(value)
    return cast(dict[str, object], json.loads(json.dumps(payload, default=str)))


if __name__ == "__main__":
    sys.exit(main())
