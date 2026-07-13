from __future__ import annotations

from pathlib import Path

from a_share_quant.config import load_config


def test_load_config_reads_universe_dates_and_resolves_storage_paths() -> None:
    config = load_config(Path("config.yaml"))

    assert config.universe_index_codes == ("000300", "000905")
    assert config.start_date.isoformat() == "2015-01-01"
    assert config.raw_dir == Path("data/raw")
    assert config.features_dir == Path("data/features")
    assert config.model_dir == Path("data/models")
    assert config.scores_dir == Path("data/scores")
    assert config.backtest_dir == Path("data/backtests")
    assert config.backtest_initial_cash == 1_000_000.0
    assert config.backtest_target_count == 10
    assert config.max_retries == 3
