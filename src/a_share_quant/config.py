"""Typed loading for the project YAML configuration."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import yaml

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class AppConfig:
    """Runtime settings required by the first-version data pipeline."""

    universe_index_codes: tuple[str, ...]
    start_date: date
    end_date: date | None
    raw_dir: Path
    clean_dir: Path
    features_dir: Path
    model_dir: Path
    scores_dir: Path
    metadata_dir: Path
    quarantine_dir: Path
    max_retries: int
    retry_delay_seconds: float


def load_config(path: Path) -> AppConfig:
    """Load and validate the settings needed by command-line data jobs."""
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise ValueError(f"无法读取配置文件 {path}: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError("配置根节点必须是映射")
    try:
        universe = _mapping(payload, "universe")
        market_data = _mapping(payload, "market_data")
        storage = _mapping(payload, "storage")
        source = _mapping(payload, "source")
        index_codes = tuple(str(item["code"]) for item in universe["indices"])
        if not index_codes:
            raise ValueError("至少配置一个指数")
        end_date_value = market_data.get("end_date")
        config = AppConfig(
            universe_index_codes=index_codes,
            start_date=date.fromisoformat(str(market_data["start_date"])),
            end_date=date.fromisoformat(str(end_date_value)) if end_date_value else None,
            raw_dir=Path(str(storage["raw_dir"])),
            clean_dir=Path(str(storage["clean_dir"])),
            features_dir=Path(str(storage["features_dir"])),
            model_dir=Path(str(storage["model_dir"])),
            scores_dir=Path(str(storage["scores_dir"])),
            metadata_dir=Path(str(storage["metadata_dir"])),
            quarantine_dir=Path(str(storage["quarantine_dir"])),
            max_retries=int(source["max_retries"]),
            retry_delay_seconds=float(source["retry_delay_seconds"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"配置文件 {path} 内容无效: {error}") from error
    LOGGER.info("已加载配置文件 %s", path)
    return config


def _mapping(payload: dict[str, Any], key: str) -> dict[str, Any]:
    value = payload[key]
    if not isinstance(value, dict):
        raise ValueError(f"配置项 {key} 必须是映射")
    return value
