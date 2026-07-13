# Weekly Rebalance Backtest Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce an auditable out-of-sample, weekly-rebalanced backtest for the top ten LightGBM scores.

**Architecture:** A pure `WeeklyBacktester` consumes daily scores and cleaned OHLCV data, derives weekly signals, and simulates next-session execution with an explicit cash ledger. A persistence function writes NAV, trades, holdings, and JSON metrics; the CLI loads existing test scores and clean prices without retraining the model.

**Tech Stack:** Python 3.12, pandas, PyArrow, pytest, Ruff, Mypy.

## Global Constraints

- Use test-period scores only; do not create signals from labels or use same-day close as an executable price.
- Signal is selected after the final score date of each ISO week and executes at the next available market session open.
- Select at most ten symbols, target equal weights, enforce 100-share lots, commission 0.03% with 5 CNY minimum, 0.05% sell stamp duty, and 0.1% adverse slippage.
- Skip an order for a missing bar (suspension) or a limit-locked execution price; leave existing position and cash unchanged.
- Use 10% daily price limits for ordinary A shares and 20% for `300`/`688` board symbols; record every skipped order with its reason.
- Preserve generated backtest artifacts outside Git, use type annotations, logging, exceptions, and tests.

---

### Task 1: Add the pure simulation API and core tests

**Files:**
- Create: `src/a_share_quant/backtesting.py`
- Create: `tests/test_backtesting.py`
- Modify: `src/a_share_quant/exceptions.py`

**Interfaces:**
- Consumes: daily score frame (`trade_date`, `symbol`, `score_probability`, `score_rank`) and clean bars (`trade_date`, `symbol`, `open`, `close`).
- Produces: `BacktestResult`, containing `nav_frame`, `trades_frame`, `holdings_frame`, `skipped_orders`, and metrics.

- [ ] **Step 1: Write failing tests** for weekly top-ten selection, next-session execution, fees/slippage, suspension/limit skips, and sequential NAV dates.
- [ ] **Step 2: Run** `pytest tests/test_backtesting.py -q`; expect import failure because the module does not exist.
- [ ] **Step 3: Implement** typed result data classes, an immutable settings object, price-limit helpers, and a cash/positions simulation that records fills and skips.
- [ ] **Step 4: Run** `pytest tests/test_backtesting.py -q`; expect all new tests to pass.
- [ ] **Step 5: Commit** the implementation and unit tests.

### Task 2: Add artifact persistence and CLI configuration

**Files:**
- Modify: `config.yaml`
- Modify: `src/a_share_quant/config.py`
- Modify: `src/a_share_quant/cli.py`
- Modify: `tests/test_config.py`
- Modify: `tests/test_cli.py`
- Modify: `tests/test_backtesting.py`

**Interfaces:**
- Consumes: `AppConfig`, `BacktestResult`, and files in `data/scores/test` and `data/clean`.
- Produces: `backtest --config config.yaml`, Parquet outputs under `data/backtests/<run-id>/`, and a report under `data/metadata/backtests/`.

- [ ] **Step 1: Write failing tests** for parsing backtest settings and CLI delegation with a complete `BacktestRunResult`.
- [ ] **Step 2: Run** selected pytest tests; expect missing configuration and command failures.
- [ ] **Step 3: Implement** configuration parsing, atomic Parquet/JSON persistence, `backtest` CLI parser/handler, and an output report containing return, annualized return, maximum drawdown, trade costs, fills and skipped-order counts.
- [ ] **Step 4: Run** selected pytest tests; expect passes.
- [ ] **Step 5: Commit** CLI and persistence changes.

### Task 3: Document and verify the test-period backtest

**Files:**
- Modify: `README.md`
- Modify: `docs/test-results.md`
- Modify: `.gitignore`

- [ ] **Step 1: Update README** with the command, output directories, next-session execution convention, assumptions, and limitations.
- [ ] **Step 2: Run** `python -m pytest`, `ruff check .`, and `python -m mypy` from the project virtual environment.
- [ ] **Step 3: Run** `python -m a_share_quant.cli backtest --config config.yaml` and validate rows, ordering, cash non-negativity, score selection, trade costs, and report fields from real 2025-2026 inputs.
- [ ] **Step 4: Append** the exact commands and outcomes to `docs/test-results.md`; confirm generated outputs are ignored.
- [ ] **Step 5: Commit** documentation and verification records.
