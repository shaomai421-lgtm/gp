from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

import a_share_quant.cli as cli
from a_share_quant.cli import main


def test_clean_command_writes_clean_and_quarantine_parquet(tmp_path: Path) -> None:
    input_path = tmp_path / "raw.parquet"
    output_path = tmp_path / "clean.parquet"
    quarantine_path = tmp_path / "quarantine.parquet"
    pd.DataFrame(
        {
            "日期": ["2024-01-02"],
            "股票代码": ["000001"],
            "开盘": [10.0],
            "最高": [10.6],
            "最低": [9.9],
            "收盘": [10.5],
            "成交量": [1000],
            "成交额": [10500],
        }
    ).to_parquet(input_path, index=False)

    exit_code = main(
        ["clean", "--input", str(input_path), "--output", str(output_path), "--quarantine", str(quarantine_path)]
    )

    assert exit_code == 0
    assert pd.read_parquet(output_path)["symbol"].tolist() == ["000001"]
    assert pd.read_parquet(quarantine_path).empty


def test_batch_clean_processes_partition_then_skips_it_on_resume(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw_root = tmp_path / "raw"
    clean_root = tmp_path / "clean"
    quarantine_root = tmp_path / "quarantine"
    quality_root = tmp_path / "quality"
    input_path = raw_root / "symbol=000001" / "year=2024" / "data.parquet"
    input_path.parent.mkdir(parents=True)
    pd.DataFrame(
        {
            "日期": ["2024-01-02"],
            "股票代码": ["000001"],
            "开盘": [10.0],
            "最高": [10.6],
            "最低": [9.9],
            "收盘": [10.5],
            "成交量": [1000],
            "成交额": [10500],
        }
    ).to_parquet(input_path, index=False)

    first_exit_code = main(
        [
            "batch-clean",
            "--raw-dir",
            str(raw_root),
            "--clean-dir",
            str(clean_root),
            "--quarantine-dir",
            str(quarantine_root),
            "--quality-dir",
            str(quality_root),
        ]
    )
    first_summary = json.loads(capsys.readouterr().out)

    second_exit_code = main(
        [
            "batch-clean",
            "--raw-dir",
            str(raw_root),
            "--clean-dir",
            str(clean_root),
            "--quarantine-dir",
            str(quarantine_root),
            "--quality-dir",
            str(quality_root),
        ]
    )
    second_summary = json.loads(capsys.readouterr().out)

    assert first_exit_code == 0
    assert first_summary["processed_partitions"] == 1
    assert (quality_root / "symbol=000001" / "year=2024" / "data.json").exists()
    assert second_exit_code == 0
    assert second_summary["skipped_partitions"] == 1


def test_features_command_delegates_config_and_snapshot_path(monkeypatch: pytest.MonkeyPatch) -> None:
    received: dict[str, Path | None] = {}

    def fake_features(config_path: Path, snapshot_path: Path | None) -> int:
        received["config"] = config_path
        received["snapshot"] = snapshot_path
        return 0

    monkeypatch.setattr(cli, "_features", fake_features, raising=False)

    assert main(["features", "--config", "custom.yaml", "--snapshot", "snapshot.parquet"]) == 0
    assert received == {"config": Path("custom.yaml"), "snapshot": Path("snapshot.parquet")}


def test_train_command_delegates_config_path(monkeypatch: pytest.MonkeyPatch) -> None:
    received: list[Path] = []
    monkeypatch.setattr(cli, "_train", lambda config_path: received.append(config_path) or 0, raising=False)

    assert main(["train", "--config", "custom.yaml"]) == 0
    assert received == [Path("custom.yaml")]


def test_backtest_command_delegates_config_path(monkeypatch: pytest.MonkeyPatch) -> None:
    received: list[Path] = []
    monkeypatch.setattr(cli, "_backtest", lambda config_path: received.append(config_path) or 0, raising=False)

    assert main(["backtest", "--config", "custom.yaml"]) == 0
    assert received == [Path("custom.yaml")]
