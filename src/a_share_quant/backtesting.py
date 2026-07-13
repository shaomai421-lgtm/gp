"""Weekly top-score portfolio simulation with explicit A-share trading constraints."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Final, cast
from uuid import uuid4

import pandas as pd

from a_share_quant.exceptions import BacktestError, StorageError

LOGGER = logging.getLogger(__name__)

SCORE_COLUMNS: Final[tuple[str, ...]] = ("trade_date", "symbol", "score_probability", "score_rank")
BAR_COLUMNS: Final[tuple[str, ...]] = ("trade_date", "symbol", "open", "close")
TRADE_COLUMNS: Final[tuple[str, ...]] = (
    "execution_date",
    "signal_date",
    "symbol",
    "side",
    "quantity",
    "reference_price",
    "execution_price",
    "gross_amount",
    "commission",
    "stamp_duty",
    "cash_change",
)
SKIPPED_ORDER_COLUMNS: Final[tuple[str, ...]] = ("execution_date", "signal_date", "symbol", "side", "reason")
HOLDING_COLUMNS: Final[tuple[str, ...]] = ("trade_date", "symbol", "quantity", "close", "market_value")
NAV_COLUMNS: Final[tuple[str, ...]] = ("trade_date", "cash", "positions_value", "total_value", "daily_return")


@dataclass(frozen=True)
class BacktestSettings:
    """Configurable execution and portfolio assumptions for a single backtest."""

    initial_cash: float = 1_000_000.0
    target_count: int = 10
    commission_rate: float = 0.0003
    minimum_commission: float = 5.0
    sell_stamp_duty_rate: float = 0.0005
    slippage_rate: float = 0.001
    lot_size: int = 100

    def __post_init__(self) -> None:
        if self.initial_cash <= 0:
            raise BacktestError("Initial cash must be positive")
        if self.target_count <= 0 or self.lot_size <= 0:
            raise BacktestError("Target count and lot size must be positive")
        if min(self.commission_rate, self.minimum_commission, self.sell_stamp_duty_rate, self.slippage_rate) < 0:
            raise BacktestError("Trading cost rates cannot be negative")


@dataclass(frozen=True)
class BacktestResult:
    """Complete in-memory result from a deterministic portfolio simulation."""

    nav_frame: pd.DataFrame
    trades_frame: pd.DataFrame
    holdings_frame: pd.DataFrame
    skipped_orders_frame: pd.DataFrame
    metrics: dict[str, float]


@dataclass(frozen=True)
class BacktestRunResult:
    """Locations of the persisted audit trail for one backtest execution."""

    nav_path: Path
    trades_path: Path
    holdings_path: Path
    skipped_orders_path: Path
    report_path: Path
    generated_at: datetime


def daily_limit_rate(symbol: str) -> float:
    """Return the first-version daily price limit rate for an A-share symbol."""
    normalized = str(symbol).strip().zfill(6)
    return 0.20 if normalized.startswith(("300", "688")) else 0.10


class WeeklyBacktester:
    """Simulate weekly top-score rebalancing with next-session open execution."""

    def __init__(self, settings: BacktestSettings | None = None) -> None:
        self.settings = settings or BacktestSettings()

    def run(self, scores: pd.DataFrame, bars: pd.DataFrame) -> BacktestResult:
        """Run the portfolio simulation from daily out-of-sample scores and clean bars."""
        score_frame = self._prepare_scores(scores)
        bar_frame = self._prepare_bars(bars)
        market_dates = list(pd.DatetimeIndex(bar_frame["trade_date"].unique()).sort_values())
        events = self._rebalance_events(score_frame, market_dates)
        positions: dict[str, int] = {}
        last_close: dict[str, float] = {}
        cash = self.settings.initial_cash
        trades: list[dict[str, object]] = []
        skipped: list[dict[str, object]] = []
        holdings: list[dict[str, object]] = []
        nav_rows: list[dict[str, object]] = []

        for trade_date in market_dates:
            today = bar_frame.loc[bar_frame["trade_date"] == trade_date].set_index("symbol")
            if trade_date in events:
                cash = self._rebalance(
                    trade_date,
                    events[trade_date],
                    today,
                    last_close,
                    positions,
                    cash,
                    trades,
                    skipped,
                )
            for symbol, row in today.iterrows():
                last_close[str(symbol)] = float(row["close"])
            positions_value = 0.0
            for symbol, quantity in sorted(positions.items()):
                close = last_close.get(symbol)
                if close is None:
                    raise BacktestError(f"No valuation price available for holding {symbol} on {trade_date.date()}")
                market_value = quantity * close
                positions_value += market_value
                holdings.append(
                    {
                        "trade_date": trade_date,
                        "symbol": symbol,
                        "quantity": quantity,
                        "close": close,
                        "market_value": market_value,
                    }
                )
            nav_rows.append(
                {
                    "trade_date": trade_date,
                    "cash": cash,
                    "positions_value": positions_value,
                    "total_value": cash + positions_value,
                }
            )

        nav_frame = pd.DataFrame(nav_rows, columns=NAV_COLUMNS[:-1])
        nav_frame["daily_return"] = nav_frame["total_value"].pct_change().fillna(0.0)
        result = BacktestResult(
            nav_frame=nav_frame,
            trades_frame=pd.DataFrame(trades, columns=TRADE_COLUMNS),
            holdings_frame=pd.DataFrame(holdings, columns=HOLDING_COLUMNS),
            skipped_orders_frame=pd.DataFrame(skipped, columns=SKIPPED_ORDER_COLUMNS),
            metrics=self._metrics(nav_frame, trades, skipped),
        )
        LOGGER.info(
            "Backtest completed: days=%s fills=%s skipped=%s final_value=%.2f",
            len(result.nav_frame),
            len(result.trades_frame),
            len(result.skipped_orders_frame),
            result.metrics["final_value"],
        )
        return result

    def _rebalance(
        self,
        execution_date: pd.Timestamp,
        event: tuple[pd.Timestamp, list[str]],
        today: pd.DataFrame,
        last_close: dict[str, float],
        positions: dict[str, int],
        cash: float,
        trades: list[dict[str, object]],
        skipped: list[dict[str, object]],
    ) -> float:
        signal_date, targets = event
        portfolio_value = cash + sum(
            quantity * self._valuation_price(symbol, today, last_close) for symbol, quantity in positions.items()
        )
        target_value = portfolio_value / self.settings.target_count
        desired = {
            symbol: (
                self._target_quantity(symbol, target_value, today)
                if symbol in targets and symbol in today.index
                else positions.get(symbol, 0)
                if symbol in targets
                else 0
            )
            for symbol in set(positions).union(targets)
        }
        for symbol in sorted(positions):
            quantity = positions[symbol]
            sell_quantity = quantity - desired.get(symbol, 0)
            if sell_quantity > 0:
                cash = self._execute_or_skip(
                    execution_date,
                    signal_date,
                    symbol,
                    "SELL",
                    sell_quantity,
                    today,
                    last_close,
                    positions,
                    cash,
                    trades,
                    skipped,
                )
        for symbol in targets:
            buy_quantity = desired.get(symbol, 0) - positions.get(symbol, 0)
            if buy_quantity > 0:
                cash = self._execute_or_skip(
                    execution_date,
                    signal_date,
                    symbol,
                    "BUY",
                    buy_quantity,
                    today,
                    last_close,
                    positions,
                    cash,
                    trades,
                    skipped,
                )
        return cash

    def _execute_or_skip(
        self,
        execution_date: pd.Timestamp,
        signal_date: pd.Timestamp,
        symbol: str,
        side: str,
        requested_quantity: int,
        today: pd.DataFrame,
        last_close: dict[str, float],
        positions: dict[str, int],
        cash: float,
        trades: list[dict[str, object]],
        skipped: list[dict[str, object]],
    ) -> float:
        reason = self._blocked_reason(symbol, side, today, last_close)
        if reason is not None:
            skipped.append(
                {
                    "execution_date": execution_date,
                    "signal_date": signal_date,
                    "symbol": symbol,
                    "side": side,
                    "reason": reason,
                }
            )
            return cash
        reference_price = self._bar_value(today, symbol, "open")
        execution_price = reference_price * (
            1 + self.settings.slippage_rate if side == "BUY" else 1 - self.settings.slippage_rate
        )
        quantity = requested_quantity
        if side == "BUY":
            quantity = self._affordable_quantity(requested_quantity, execution_price, cash)
            if quantity == 0:
                skipped.append(
                    {
                        "execution_date": execution_date,
                        "signal_date": signal_date,
                        "symbol": symbol,
                        "side": side,
                        "reason": "insufficient_cash",
                    }
                )
                return cash
        gross_amount = quantity * execution_price
        commission = max(gross_amount * self.settings.commission_rate, self.settings.minimum_commission)
        stamp_duty = gross_amount * self.settings.sell_stamp_duty_rate if side == "SELL" else 0.0
        if side == "BUY":
            cash_change = -(gross_amount + commission)
            positions[symbol] = positions.get(symbol, 0) + quantity
        else:
            if quantity > positions.get(symbol, 0):
                raise BacktestError(f"Sell quantity exceeds position for {symbol}")
            cash_change = gross_amount - commission - stamp_duty
            remaining = positions[symbol] - quantity
            if remaining:
                positions[symbol] = remaining
            else:
                del positions[symbol]
        trades.append(
            {
                "execution_date": execution_date,
                "signal_date": signal_date,
                "symbol": symbol,
                "side": side,
                "quantity": quantity,
                "reference_price": reference_price,
                "execution_price": execution_price,
                "gross_amount": gross_amount,
                "commission": commission,
                "stamp_duty": stamp_duty,
                "cash_change": cash_change,
            }
        )
        return cash + cash_change

    def _target_quantity(self, symbol: str, target_value: float, today: pd.DataFrame) -> int:
        price = self._bar_value(today, symbol, "open") * (1 + self.settings.slippage_rate)
        return int(target_value // (price * self.settings.lot_size)) * self.settings.lot_size

    def _affordable_quantity(self, requested_quantity: int, execution_price: float, cash: float) -> int:
        quantity = requested_quantity
        while quantity > 0:
            gross_amount = quantity * execution_price
            commission = max(gross_amount * self.settings.commission_rate, self.settings.minimum_commission)
            if gross_amount + commission <= cash + 1e-9:
                return quantity
            quantity -= self.settings.lot_size
        return 0

    @staticmethod
    def _valuation_price(symbol: str, today: pd.DataFrame, last_close: dict[str, float]) -> float:
        if symbol in today.index:
            return WeeklyBacktester._bar_value(today, symbol, "open")
        if symbol in last_close:
            return last_close[symbol]
        raise BacktestError(f"No previous close available for {symbol}")

    def _blocked_reason(
        self, symbol: str, side: str, today: pd.DataFrame, last_close: dict[str, float]
    ) -> str | None:
        if symbol not in today.index:
            return "suspended"
        previous_close = last_close.get(symbol)
        if previous_close is None:
            return None
        opening_price = self._bar_value(today, symbol, "open")
        limit_rate = daily_limit_rate(symbol)
        if side == "BUY" and opening_price >= previous_close * (1 + limit_rate) - 1e-9:
            return "limit_up_locked"
        if side == "SELL" and opening_price <= previous_close * (1 - limit_rate) + 1e-9:
            return "limit_down_locked"
        return None

    @staticmethod
    def _bar_value(today: pd.DataFrame, symbol: str, column: str) -> float:
        """Return a validated numeric scalar from a same-day symbol row."""
        return cast(float, today.loc[symbol, column])

    def _rebalance_events(
        self, scores: pd.DataFrame, market_dates: list[pd.Timestamp]
    ) -> dict[pd.Timestamp, tuple[pd.Timestamp, list[str]]]:
        frame = scores.copy()
        frame["week"] = frame["trade_date"].dt.to_period("W-FRI")
        event_map: dict[pd.Timestamp, tuple[pd.Timestamp, list[str]]] = {}
        for _, weekly in frame.groupby("week", sort=True):
            signal_date = pd.Timestamp(weekly["trade_date"].max())
            selection = (
                weekly.loc[weekly["trade_date"] == signal_date]
                .sort_values(["score_rank", "symbol"], kind="stable")
                .head(self.settings.target_count)
            )
            later_dates = [date for date in market_dates if date > signal_date]
            if later_dates and not selection.empty:
                event_map[later_dates[0]] = (signal_date, selection["symbol"].tolist())
        return event_map

    @staticmethod
    def _prepare_scores(scores: pd.DataFrame) -> pd.DataFrame:
        missing = [column for column in SCORE_COLUMNS if column not in scores.columns]
        if missing:
            raise BacktestError(f"Score input is missing columns: {', '.join(missing)}")
        frame = scores.loc[:, SCORE_COLUMNS].copy()
        frame["trade_date"] = pd.to_datetime(frame["trade_date"], errors="coerce")
        frame["symbol"] = frame["symbol"].astype("string").str.strip().str.zfill(6)
        frame["score_probability"] = pd.to_numeric(frame["score_probability"], errors="coerce")
        frame["score_rank"] = pd.to_numeric(frame["score_rank"], errors="coerce")
        if frame.isna().any(axis=None) or frame.duplicated(["trade_date", "symbol"]).any():
            raise BacktestError("Score input contains invalid or duplicate daily symbol rows")
        return frame.sort_values(["trade_date", "score_rank", "symbol"], kind="stable").reset_index(drop=True)

    @staticmethod
    def _prepare_bars(bars: pd.DataFrame) -> pd.DataFrame:
        missing = [column for column in BAR_COLUMNS if column not in bars.columns]
        if missing:
            raise BacktestError(f"Price input is missing columns: {', '.join(missing)}")
        frame = bars.copy()
        frame["trade_date"] = pd.to_datetime(frame["trade_date"], errors="coerce")
        frame["symbol"] = frame["symbol"].astype("string").str.strip().str.zfill(6)
        for column in ("open", "close"):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        if frame[list(BAR_COLUMNS)].isna().any(axis=None) or (frame[["open", "close"]] <= 0).any(axis=None):
            raise BacktestError("Price input contains invalid execution or valuation prices")
        if frame.duplicated(["trade_date", "symbol"]).any() or frame.empty:
            raise BacktestError("Price input is empty or contains duplicate daily symbol rows")
        return frame.sort_values(["trade_date", "symbol"], kind="stable").reset_index(drop=True)

    def _metrics(
        self, nav_frame: pd.DataFrame, trades: list[dict[str, object]], skipped: list[dict[str, object]]
    ) -> dict[str, float]:
        final_value = float(nav_frame["total_value"].iloc[-1])
        total_return = final_value / self.settings.initial_cash - 1
        days = max(len(nav_frame), 1)
        annualized_return = (1 + total_return) ** (252 / days) - 1
        drawdown = nav_frame["total_value"] / nav_frame["total_value"].cummax() - 1
        total_commission = 0.0
        total_stamp_duty = 0.0
        for trade in trades:
            total_commission += cast(float, trade["commission"])
            total_stamp_duty += cast(float, trade["stamp_duty"])
        return {
            "initial_cash": self.settings.initial_cash,
            "final_value": final_value,
            "total_return": total_return,
            "annualized_return": annualized_return,
            "max_drawdown": float(drawdown.min()),
            "filled_orders": float(len(trades)),
            "skipped_orders": float(len(skipped)),
            "total_commission": total_commission,
            "total_stamp_duty": total_stamp_duty,
        }


def persist_backtest_run(
    result: BacktestResult, settings: BacktestSettings, backtest_dir: Path, metadata_dir: Path
) -> BacktestRunResult:
    """Atomically write all portfolio records and a compact metrics report."""
    generated_at = datetime.now()
    run_dir = backtest_dir / f"run_{generated_at:%Y%m%d_%H%M%S}"
    nav_path = run_dir / "nav.parquet"
    trades_path = run_dir / "trades.parquet"
    holdings_path = run_dir / "holdings.parquet"
    skipped_orders_path = run_dir / "skipped_orders.parquet"
    _atomic_write_parquet(result.nav_frame, nav_path)
    _atomic_write_parquet(result.trades_frame, trades_path)
    _atomic_write_parquet(result.holdings_frame, holdings_path)
    _atomic_write_parquet(result.skipped_orders_frame, skipped_orders_path)
    report_path = metadata_dir / "backtests" / f"backtest_report_{generated_at:%Y%m%d_%H%M%S}.json"
    report = {
        "metrics": result.metrics,
        "settings": asdict(settings),
        "nav_start_date": result.nav_frame["trade_date"].min().isoformat(),
        "nav_end_date": result.nav_frame["trade_date"].max().isoformat(),
        "nav_path": str(nav_path),
        "trades_path": str(trades_path),
        "holdings_path": str(holdings_path),
        "skipped_orders_path": str(skipped_orders_path),
        "generated_at": generated_at.isoformat(),
    }
    _atomic_write_json(report, report_path)
    return BacktestRunResult(nav_path, trades_path, holdings_path, skipped_orders_path, report_path, generated_at)


def _atomic_write_parquet(frame: pd.DataFrame, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.stem}.{uuid4().hex}.tmp.parquet")
    try:
        frame.to_parquet(temporary, index=False)
        os.replace(temporary, destination)
    except (OSError, ValueError) as error:
        raise StorageError(f"Unable to write backtest Parquet: {destination}") from error


def _atomic_write_json(payload: dict[str, object], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.stem}.{uuid4().hex}.tmp.json")
    try:
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        os.replace(temporary, destination)
    except OSError as error:
        raise StorageError(f"Unable to write backtest report: {destination}") from error
