from __future__ import annotations

from pathlib import Path

import pandas as pd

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
