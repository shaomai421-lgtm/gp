# A股个人量化选股项目

这是第一版的数据底座。它下载沪深300（000300）和中证500（000905）的最新成分股快照、获取自 2015-01-01 起的 A 股日线、保存 Parquet，并提供清洗与完整性检查。

当前已实现未来 20 日收益标签、LightGBM 训练与评分，以及周度调仓的样本外回测；实盘交易仍不在本版本范围内。

## 环境准备（Windows）

已验证本机可使用 Python 3.12。请在项目根目录执行：

```powershell
D:\pythonppp\python.exe -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

如果 PowerShell 阻止激活脚本，可以不激活，直接使用后文的 `.venv\Scripts\python.exe`。`pip install -e .` 会把本项目以可编辑方式安装，之后无需设置 `PYTHONPATH`。

## 配置

根目录的 `config.yaml` 包含：

- 股票池：沪深300 与中证500；每次下载保存“最新成分股”快照。
- 行情：起点为 2015-01-01，日频、不复权。
- 存储：原始数据在 `data/raw`，清洗后数据在 `data/clean`，下载清单与成分股快照在 `data/metadata`。
- 重试：每个股票最多 3 次，失败代码写入下载清单。
- 预留回测默认值：佣金、印花税、滑点、停牌与涨跌停限制；本版本不会执行回测。

## 运行

### 下载成分股与日线

```powershell
.\.venv\Scripts\python.exe -m a_share_quant.cli download --config config.yaml
```

该命令会访问 AkShare，并下载约 800 只股票的多年日线数据，首次运行可能耗时较长。下载成功的原始数据按照 `symbol=<代码>/year=<年份>/data.parquet` 分区写入；单只股票失败不会删除已下载的数据，失败代码会写入 `data/metadata/manifests`。

### 清洗一个原始 Parquet 分区

```powershell
.\.venv\Scripts\python.exe -m a_share_quant.cli clean `
  --input data/raw/symbol=000001/year=2024/data.parquet `
  --output data/clean/symbol=000001/year=2024/data.parquet `
  --quarantine data/quarantine/symbol=000001/year=2024/data.parquet
```

清洗会将 AkShare 中文字段转为稳定英文列：`trade_date`、`symbol`、`open`、`high`、`low`、`close`、`volume`、`amount`。重复记录被移除；不可解析值和不符合 OHLC 关系的记录保存到隔离文件。

### 检查清洗结果

```powershell
.\.venv\Scripts\python.exe -m a_share_quant.cli check `
  --input data/clean/symbol=000001/year=2024/data.parquet
```

命令输出 JSON 质量报告。以下问题会返回失败状态：缺列/空值、重复的 `symbol + trade_date`、未来日期、未排序交易日和无效 OHLC。内部交易日缺口以警告报告，因为它可能由停牌造成。

### 批量清洗与检查全部分区

```powershell
.\.venv\Scripts\python.exe -m a_share_quant.cli batch-clean
```

该命令在同一个 Python 进程内完成清洗和质量检查，保留 `symbol/year` 分区结构，并把质量报告写到 `data/metadata/quality`。已同时拥有清洗文件、隔离文件和质量报告的分区会自动跳过，因此可安全中断后再次运行。

### 构建特征与未来 20 日标签

```powershell
.\.venv\Scripts\python.exe -m a_share_quant.cli features --config config.yaml
```

命令使用最新的沪深300和中证500成分股快照，读取 `data/clean` 日线并写入
`data/features/year=<年份>/data.parquet`。输出包括动量、均线偏离、波动率、成交量和成交额变化；
`target_top_20pct=1` 表示该股票的未来 20 个交易日超额收益位于当日股票池前 20%。运行报告和清单保存于
`data/metadata/features`。

第一版将当前成分股快照用于全部历史日期，存在历史成分股偏差；标签基于不复权价格，除权除息等公司行为可能影响收益率。

### 训练 LightGBM 并生成评分

```powershell
.\.venv\Scripts\python.exe -m a_share_quant.cli train --config config.yaml
```

命令按时间训练、验证和测试：2015–2022 用于训练，2023–2024 用于验证，2025–2026 用于独立测试；每个边界净化 20 个交易日。
它将模型保存到 `data/models`，测试期每日评分写到 `data/scores/test`，最新交易日评分写到 `data/scores/latest`，指标报告写到 `data/metadata/models`。

## 测试与检查

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\ruff check .
.\.venv\Scripts\python.exe -m mypy
```

逐模块与最终验证结果记录在 `docs/test-results.md`。

## 数据与限制

- 日线优先使用 AkShare 的新浪接口 `stock_zh_a_daily`；下载器会把其英文列名规范为统一原始字段。外部数据源仍可能限流、网络异常或调整字段；下载器会记录失败并保留成功分区。
- 成分股只保存当前快照；历史时点的指数成分需要后续接入额外数据源，以避免历史成分偏差。
- 不复权日线适合作为交易约束检查的基础；复权价格、公司行动处理、历史成分股数据和实盘交易仍属于后续阶段。

### Run the weekly top-ten backtest

```powershell
.\.venv\Scripts\python.exe -m a_share_quant.cli backtest --config config.yaml
```

The command reads only `data/scores/test` (the independent 2025–2026 test-period scores) and matching clean daily bars. It selects the highest ten scores on the final score date of each week and submits orders at the next available market-session open. The default initial capital is 1,000,000 CNY; target weights are equal, and orders are rounded down to 100-share lots.

Generated files are not committed: `data/backtests/run_<timestamp>/` contains daily NAV, executed trades, daily holdings, and skipped orders; `data/metadata/backtests/` contains return, annualized return, maximum drawdown, commission, stamp-duty, fill-count, and skipped-order metrics.

The simulator applies 0.03% commission per side (5 CNY minimum), 0.05% sell stamp duty, and 0.1% adverse slippage. It skips a buy when the next-session opening price is at the upper daily limit, skips a sell at the lower daily limit, and skips either side for a missing bar (suspension). The first version uses 10% limits for ordinary A shares and 20% for `300` and `688` board symbols; it has no ST-status data, intraday data, historical constituent snapshots, or corporate-action-adjusted prices.

The LightGBM training report in `data/metadata/models/` records model parameters, split/gain feature importance for all eight registered features, time-split sample counts, and test metrics.
