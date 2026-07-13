# 测试执行记录

## 2026-07-13

| 模块 | 命令 | 结果 |
| --- | --- | --- |
| 数据下载 | `.venv\\Scripts\\python.exe -m pytest tests/data/test_downloader.py -q` | 5 passed |
| 数据清洗 | `.venv\\Scripts\\python.exe -m pytest tests/data/test_cleaner.py -q` | 3 passed |
| 完整性检查 | `.venv\\Scripts\\python.exe -m pytest tests/data/test_integrity.py -q` | 2 passed |
| 配置读取 | `.venv\\Scripts\\python.exe -m pytest tests/test_config.py -q` | 1 passed |
| 命令行入口 | `.venv\\Scripts\\python.exe -m pytest tests/test_cli.py -q` | 2 passed |
| 特征与标签 | `.venv\\Scripts\\python.exe -m pytest tests/data/test_features.py -q` | 5 passed |
| 特征命令行 | `.venv\\Scripts\\python.exe -m pytest tests/test_cli.py tests/test_config.py tests/data/test_features.py -q` | 9 passed |
| 特征标签真实数据验证 | `a_share_quant.cli features --config config-feature-run.yaml --snapshot .../snapshot_date=2026-07-13/data.parquet` | 12 个年度分区；1,817,444 行；799 只股票；2015-02-02 至 2026-06-12；正类比例 20.0604% |
| LightGBM 核心 | `.venv\\Scripts\\python.exe -m pytest tests/test_modeling.py -q` | 4 passed |
| 训练命令与配置 | `.venv\\Scripts\\python.exe -m pytest tests/test_config.py tests/test_cli.py tests/test_modeling.py -q` | 9 passed |
| LightGBM 真实数据训练 | `.venv\\Scripts\\python.exe -m a_share_quant.cli train --config config.yaml` | 训练 1,150,967 行；验证 360,374 行；测试 275,256 行；ROC-AUC 0.6242；PR-AUC 0.2757；测试期前10%命中率 0.3254；最新评分日期 2026-07-13 |
| 批量清洗与检查 | `.venv\\Scripts\\python.exe -m a_share_quant.cli batch-clean` | 8,285 个分区齐全；补齐 1,291 个，跳过 6,994 个；处理/质量失败均为 0 |
| 全量单元测试 | `.venv\\Scripts\\python.exe -m pytest` | 13 passed |
| 静态检查 | `.venv\\Scripts\\ruff.exe check .` | All checks passed |
| 类型检查 | `.venv\\Scripts\\python.exe -m mypy` | Success: no issues found in 8 source files |
| 周频回测核心 | `.venv\\Scripts\\python.exe -m pytest tests/test_backtesting.py -q` | 4 passed |
| 回测配置、CLI 与落盘 | `.venv\\Scripts\\python.exe -m pytest tests/test_backtesting.py tests/test_config.py tests/test_cli.py -q` | 11 passed |
| 真实数据回测 | `.venv\\Scripts\\python.exe -m a_share_quant.cli backtest --config config.yaml` | 349 个交易日；2025-01-02 至 2026-06-15；1,341 笔成交；9 笔涨停跳过订单；期末净值 1,797,139.10 元；总收益 79.7139%；年化收益 52.6947%；最大回撤 -26.7213% |
| 最终全量验证 | `.venv\\Scripts\\python.exe -m pytest -q`；`.venv\\Scripts\\ruff.exe check .`；`.venv\\Scripts\\python.exe -m mypy` | 31 passed；All checks passed；Success: no issues found in 11 source files |
| 训练报告完整性与最终真实验证 | `.venv\\Scripts\\python.exe -m a_share_quant.cli train --config config.yaml`；`.venv\\Scripts\\python.exe -m a_share_quant.cli backtest --config config.yaml` | 训练报告含模型参数及 8 个特征的 split/gain 重要性；回测 349 个交易日、1,341 笔成交、9 笔涨停跳过订单；期末净值 1,797,139.10 元；最终全量检查仍为 31 passed、Ruff/Mypy 通过 |
