# Feature and Label Module Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (\`- [ ]\`) syntax for tracking.

**Goal:** Build a reproducible Parquet dataset of daily A-share technical features and the future-20-trading-day top-20-percent excess-return label.

**Architecture:** \`FeatureLabelBuilder\` in \`a_share_quant.data.features\` has a pure DataFrame transformation for unit tests and a file-oriented build method. The build method reads canonical clean partitions, filters the latest constituent snapshot, computes historical-only features and future labels, then atomically writes year partitions and JSON metadata.

**Tech Stack:** Python 3.12, Pandas, PyArrow/Parquet, PyYAML, Pytest, Ruff, Mypy.

## Global Constraints

- Use the latest 000300/000905 constituent snapshot across all historical dates and record this historical-constituent bias.
- Use existing unadjusted \`close\` data. Record corporate-action distortion risk; do not download adjusted prices.
- A feature at \`trade_date\` uses only that date and earlier rows for the same \`symbol\`.
- \`future_return_20d\` uses the close exactly 20 rows after \`trade_date\`; the last 20 rows per symbol are excluded.
- A labeled date requires at least five stocks. Its positive rows equal \`ceil(row_count * 0.2)\`.
- All code has type annotations, logging, project exceptions, and a previously observed failing test.
- Do not implement LightGBM training, scoring, backtesting, or live trading.

---

## File Structure

| Path | Responsibility |
| --- | --- |
| \`src/a_share_quant/data/features.py\` | Feature constants, result dataclasses, validation, computation, Parquet/JSON output, and builder. |
| \`src/a_share_quant/config.py\` | Expose \`features_dir\` in \`AppConfig\`. |
| \`src/a_share_quant/cli.py\` | Add the \`features\` command and latest-snapshot lookup. |
| \`config.yaml\` | Define \`storage.features_dir: data/features\`. |
| \`tests/data/test_features.py\` | Tests for leakage-safe calculations, labels, invalid input, and persisted artifacts. |
| \`tests/test_config.py\`, \`tests/test_cli.py\` | Configuration and command tests. |
| \`README.md\`, \`docs/test-results.md\` | User instructions, limitations, and observed test evidence. |

### Task 1: Add feature-storage configuration

**Files:**
- Modify: \`config.yaml\`
- Modify: \`src/a_share_quant/config.py\`
- Modify: \`tests/test_config.py\`

**Interfaces:**
- Consumes: the existing \`storage\` YAML mapping.
- Produces: \`AppConfig.features_dir: Path\`, with repository value \`Path("data/features")\`.

- [ ] **Step 1: Write the failing test**

~~~python
def test_load_config_reads_feature_storage_path(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(_valid_config_yaml(features_dir="data/features"), encoding="utf-8")

    config = load_config(config_path)

    assert config.features_dir == Path("data/features")
~~~

- [ ] **Step 2: Verify RED**

Run: \`.\.venv\Scripts\python.exe -m pytest tests/test_config.py::test_load_config_reads_feature_storage_path -q\`

Expected: FAIL because \`AppConfig\` has no \`features_dir\`.

- [ ] **Step 3: Implement the minimum code**

~~~python
@dataclass(frozen=True)
class AppConfig:
    # Existing fields remain unchanged.
    features_dir: Path

# Named argument in load_config():
features_dir=Path(str(storage["features_dir"])),
~~~

Add to \`config.yaml\`:

~~~yaml
storage:
  features_dir: data/features
~~~

- [ ] **Step 4: Verify GREEN**

Run: \`.\.venv\Scripts\python.exe -m pytest tests/test_config.py -q\`

Expected: PASS.

- [ ] **Step 5: Commit**

~~~powershell
git add config.yaml src/a_share_quant/config.py tests/test_config.py
git commit -m "feat: configure feature dataset storage"
~~~

### Task 2: Implement pure feature and label computation

**Files:**
- Create: \`src/a_share_quant/data/features.py\`
- Create: \`tests/data/test_features.py\`

**Interfaces:**
- Consumes: canonical bars with \`trade_date, symbol, open, high, low, close, volume, amount\`; \`Collection[str]\` snapshot symbols.
- Produces: \`FeatureFrameResult\` from \`FeatureLabelBuilder.build_frame(clean_frame, universe_symbols)\`.
- Final columns: identifiers, \`close\`, eight features, \`future_return_20d\`, \`excess_return_20d\`, and integer \`target_top_20pct\`.

- [ ] **Step 1: Write failing tests**

Build 41 business-day rows for five symbols with deterministic but distinct daily multipliers. Add individual tests for:
- historical feature and future-return arithmetic;
- same-date top-20% label (one positive out of five);
- final 20 rows per symbol excluded;
- fewer-than-five symbols per date excluded;
- missing canonical column, duplicate primary key, and empty snapshot intersection raising \`ProviderDataError\`.

~~~python
def test_build_frame_computes_historical_features_and_cross_sectional_label() -> None:
    frame = _bars_for_five_symbols(periods=41)

    result = FeatureLabelBuilder().build_frame(
        frame, {"000001", "000002", "000003", "000004", "000005"}
    )

    first_day = result.frame["trade_date"].min()
    first_row = result.frame.loc[
        (result.frame["trade_date"] == first_day) & (result.frame["symbol"] == "000005")
    ].iloc[0]
    assert first_day == pd.Timestamp("2024-01-29")
    assert first_row["return_1d"] == pytest.approx(0.05)
    assert first_row["future_return_20d"] == pytest.approx((1.05**20) - 1)
    assert first_row["target_top_20pct"] == 1
    assert result.frame.groupby("trade_date")["target_top_20pct"].sum().eq(1).all()
~~~

- [ ] **Step 2: Verify RED**

Run: \`.\.venv\Scripts\python.exe -m pytest tests/data/test_features.py -q\`

Expected: FAIL with \`ModuleNotFoundError: a_share_quant.data.features\`.

- [ ] **Step 3: Implement the minimal public API**

~~~python
FEATURE_COLUMNS: tuple[str, ...] = (
    "return_1d", "return_5d", "return_20d", "ma_ratio_5", "ma_ratio_20",
    "volatility_20d", "volume_ratio_5", "turnover_ratio_5",
)

@dataclass(frozen=True)
class FeatureFrameResult:
    frame: pd.DataFrame
    input_rows: int
    dropped_rows: int
    feature_columns: tuple[str, ...]

class FeatureLabelBuilder:
    def build_frame(
        self, clean_frame: pd.DataFrame, universe_symbols: Collection[str]
    ) -> FeatureFrameResult:
        ...
~~~

Copy the input, normalize date/symbol values, validate required columns and unique \`symbol, trade_date\`, filter to the universe, and sort by \`symbol, trade_date\`. Use this exact calculation:

~~~python
grouped = working.groupby("symbol", group_keys=False)
working["return_1d"] = grouped["close"].pct_change(1)
working["return_5d"] = grouped["close"].pct_change(5)
working["return_20d"] = grouped["close"].pct_change(20)
working["ma_ratio_5"] = working["close"] / grouped["close"].transform(lambda s: s.rolling(5).mean()) - 1
working["ma_ratio_20"] = working["close"] / grouped["close"].transform(lambda s: s.rolling(20).mean()) - 1
working["volatility_20d"] = grouped["return_1d"].transform(lambda s: s.rolling(20).std())
working["volume_ratio_5"] = working["volume"] / grouped["volume"].transform(lambda s: s.rolling(5).mean()) - 1
working["turnover_ratio_5"] = working["amount"] / grouped["amount"].transform(lambda s: s.rolling(5).mean()) - 1
working["future_return_20d"] = grouped["close"].shift(-20) / working["close"] - 1
~~~

Drop rows with a missing feature or future return. For each date with at least five rows, calculate \`excess_return_20d\` by subtracting the same-date mean. Rank descending using \`method="first"\`, set rows with rank no greater than \`ceil(count * 0.2)\` to \`1\`, and set every other surviving row to \`0\`.

- [ ] **Step 4: Verify GREEN**

Run: \`.\.venv\Scripts\python.exe -m pytest tests/data/test_features.py -q\`

Expected: PASS.

- [ ] **Step 5: Commit**

~~~powershell
git add src/a_share_quant/data/features.py tests/data/test_features.py
git commit -m "feat: build leakage-safe feature labels"
~~~

### Task 3: Persist year partitions, report, and manifest

**Files:**
- Modify: \`src/a_share_quant/data/features.py\`
- Modify: \`tests/data/test_features.py\`

**Interfaces:**
- Consumes: a clean partition root, universe symbols, output root, and \`metadata_dir\` passed to the builder constructor.
- Produces: \`FeatureLabelResult\` and \`data/features/year=<YYYY>/data.parquet\`.

- [ ] **Step 1: Write failing persistence tests**

~~~python
def test_build_writes_year_partition_report_and_manifest(tmp_path: Path) -> None:
    clean_dir = _write_clean_partition_tree(tmp_path / "clean", _bars_for_five_symbols(periods=41))
    builder = FeatureLabelBuilder(metadata_dir=tmp_path / "metadata")

    result = builder.build(
        clean_dir,
        {"000001", "000002", "000003", "000004", "000005"},
        tmp_path / "features",
    )

    assert result.output_paths == (tmp_path / "features" / "year=2024" / "data.parquet",)
    assert pd.read_parquet(result.output_paths[0])["target_top_20pct"].isin([0, 1]).all()
    assert result.report_path.exists()
    assert result.manifest_path.exists()
~~~

Add failing tests for nonexistent clean root and no matching Parquet files. Both must raise \`ProviderDataError\`.

- [ ] **Step 2: Verify RED**

Run: \`.\.venv\Scripts\python.exe -m pytest tests/data/test_features.py -q\`

Expected: FAIL because \`FeatureLabelBuilder.build\` does not exist.

- [ ] **Step 3: Implement file-oriented building**

~~~python
@dataclass(frozen=True)
class FeatureLabelResult:
    input_rows: int
    output_rows: int
    symbol_count: int
    minimum_trade_date: date
    maximum_trade_date: date
    dropped_rows: int
    feature_columns: tuple[str, ...]
    output_paths: tuple[Path, ...]
    report_path: Path
    manifest_path: Path
    warnings: tuple[str, ...]
    generated_at: datetime

def build(
    self, clean_dir: Path, universe_symbols: Collection[str], output_dir: Path
) -> FeatureLabelResult:
    ...
~~~

Read only \`clean_dir.rglob("data.parquet")\`, concatenate frames, call \`build_frame\`, add a temporary \`year\` column, and atomically write one Parquet file per year. Write report and manifest JSON to \`metadata_dir / "features"\` using UUID-named sibling temporary files and \`os.replace\`. Translate any filesystem failure to \`StorageError\`.

- [ ] **Step 4: Verify GREEN**

Run: \`.\.venv\Scripts\python.exe -m pytest tests/data/test_features.py -q\`

Expected: PASS.

- [ ] **Step 5: Commit**

~~~powershell
git add src/a_share_quant/data/features.py tests/data/test_features.py
git commit -m "feat: persist feature label partitions"
~~~

### Task 4: Add command-line workflow and documentation

**Files:**
- Modify: \`src/a_share_quant/cli.py\`
- Modify: \`tests/test_cli.py\`
- Modify: \`README.md\`
- Modify: \`docs/test-results.md\`

**Interfaces:**
- Consumes: \`a_share_quant.cli features --config config.yaml [--snapshot PATH]\`.
- Produces: JSON \`FeatureLabelResult\` and exit code 0 for a successful build.

- [ ] **Step 1: Write failing CLI tests**

~~~python
def test_features_command_uses_latest_snapshot_and_returns_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_snapshot(
        tmp_path / "metadata" / "constituents" / "snapshot_date=2026-07-13" / "data.parquet"
    )
    monkeypatch.setattr(cli, "load_config", lambda _: _config_with_paths(tmp_path))
    monkeypatch.setattr(cli.FeatureLabelBuilder, "build", _successful_build)

    assert cli.main(["features", "--config", "config.yaml"]) == 0
~~~

Add a missing-snapshot test that returns exit code 1.

- [ ] **Step 2: Verify RED**

Run: \`.\.venv\Scripts\python.exe -m pytest tests/test_cli.py -q\`

Expected: FAIL because \`features\` is not a known command.

- [ ] **Step 3: Implement the command**

~~~python
features = subparsers.add_parser("features", help="构建技术特征和未来20日超额收益标签")
features.add_argument("--config", default="config.yaml")
features.add_argument("--snapshot", type=Path, default=None)

def _features(config_path: Path, snapshot_path: Path | None) -> int:
    config = load_config(config_path)
    selected_snapshot = snapshot_path or _latest_snapshot_path(config.metadata_dir)
    symbols = set(pd.read_parquet(selected_snapshot)["symbol"].astype("string").str.zfill(6))
    report = FeatureLabelBuilder(metadata_dir=config.metadata_dir).build(
        config.clean_dir, symbols, config.features_dir
    )
    print(json.dumps(_serializable_dict(report), ensure_ascii=False, indent=2))
    return 0
~~~

\`_latest_snapshot_path\` must sort paths matching \`metadata_dir / "constituents" / "snapshot_date=*" / "data.parquet"\` and raise \`ProviderDataError\` when none exists. Extend \`_serializable_dict\` to accept \`FeatureLabelResult\`.

Update README with the command, output paths, label definition, current-snapshot bias, and unadjusted-price limitation. Only append observed test results to the record.

- [ ] **Step 4: Verify GREEN**

Run: \`.\.venv\Scripts\python.exe -m pytest tests/test_cli.py tests/test_config.py tests/data/test_features.py -q\`

Expected: PASS.

- [ ] **Step 5: Commit**

~~~powershell
git add src/a_share_quant/cli.py tests/test_cli.py README.md docs/test-results.md
git commit -m "feat: add feature dataset command"
~~~

### Task 5: Verify and build the real dataset

**Files:**
- Modify: \`docs/test-results.md\`
- Generated: \`data/features/year=<YYYY>/data.parquet\`
- Generated: \`data/metadata/features/*.json\`

**Interfaces:**
- Consumes: existing clean Parquet partitions and newest constituent snapshot.
- Produces: complete feature/label dataset and recorded evidence.

- [ ] **Step 1: Run all checks**

~~~powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check src tests
.\.venv\Scripts\python.exe -m mypy src
~~~

Expected: all tests pass, Ruff reports \`All checks passed!\`, and Mypy reports no issues.

- [ ] **Step 2: Build the dataset**

Run: \`.\.venv\Scripts\python.exe -m a_share_quant.cli features --config config.yaml\`

Expected: JSON contains nonzero output rows, snapshot path, output partitions, and no exception.

- [ ] **Step 3: Inspect invariants**

Use a read-only validation that checks:
- every target is 0 or 1;
- every output date contains at least five stocks;
- every output date has exactly \`ceil(row_count * 0.2)\` positive labels.

Append actual row count, date range, and label rate to \`docs/test-results.md\`.

- [ ] **Step 4: Commit verification evidence**

~~~powershell
git add docs/test-results.md
git commit -m "test: verify feature label pipeline"
~~~

## Plan Self-Review

- Spec coverage: Tasks 1-4 implement inputs, eight features, exact label rule, output partitions, reports, CLI, exceptions, and tests. Task 5 validates real data and records evidence.
- Placeholder scan: no deferred work remains in this feature-and-label scope.
- Type consistency: \`AppConfig.features_dir\`, \`FeatureLabelBuilder.build_frame\`, \`FeatureLabelBuilder.build\`, \`FeatureFrameResult\`, and \`FeatureLabelResult\` are defined before their consumers.

