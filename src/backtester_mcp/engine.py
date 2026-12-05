from dataclasses import dataclass
import numpy as np
from numba import njit

from backtester_mcp.metrics import TRADING_DAYS


@dataclass(frozen=True)
class BacktestResult:
    """Output of :func:`backtest`.

    ``returns[i]`` is the net (after fees and slippage) return of bar ``i``:
    ``equity_curve[i] / equity_curve[i - 1] - 1``. ``returns[0]`` is a 0.0
    placeholder, so ``returns[1:]`` is the sample used for every
    return-based statistic.
    """

    equity_curve: np.ndarray
    returns: np.ndarray
    positions: np.ndarray
    metrics: dict


@njit(cache=True)
def _rebalance(cash, pos, price, target, cost_rate):
    """Move to ``target`` * equity of notional exposure, paying cost on the traded notional.

    The cost is ``cost_rate * |traded notional|``. Exposure is sized on the
    post-cost equity, so after the trade ``pos * price == target * equity``.
    """
    equity_pre = cash + pos * price
    x0 = pos * price
    # buying (x >= x0): x = target * (equity_pre - (x - x0) * c)
    x = target * (equity_pre + x0 * cost_rate) / (1.0 + target * cost_rate)
    if x < x0:
        # selling: x = target * (equity_pre - (x0 - x) * c)
        x = target * (equity_pre - x0 * cost_rate) / (1.0 - target * cost_rate)
    cost = abs(x - x0) * cost_rate
    new_pos = x / price
    cash = cash - (new_pos - pos) * price - cost
    return cash, new_pos


@njit(cache=True)
def _core_backtest(prices, signals, fees, slippage, initial_capital):
    n = len(prices)
    equity = np.empty(n)
    returns = np.empty(n)
    positions = np.empty(n)
    cost_rate = fees + slippage

    cash = initial_capital
    pos = 0.0
    num_trades = 0
    bust = False

    # Bar 0: equity is recorded before the opening trade, so its cost lands
    # in returns[1] and prod(1 + returns) == equity[-1] / equity[0].
    equity[0] = initial_capital
    returns[0] = 0.0
    positions[0] = signals[0]
    if signals[0] != 0.0:
        cash, pos = _rebalance(cash, pos, prices[0], signals[0], cost_rate)
        num_trades += 1

    for i in range(1, n):
        target = signals[i]
        positions[i] = target

        if not bust and target != signals[i - 1]:
            old_pos = pos
            cash, pos = _rebalance(cash, pos, prices[i], target, cost_rate)
            # a reversal through zero is two orders (close + open)
            num_trades += 2 if old_pos * pos < 0.0 else 1

        # Returns are measured on post-trade equity so transaction costs
        # reach every return-based statistic (Sharpe, bootstrap CI, DSR).
        equity[i] = cash + pos * prices[i]
        if bust:
            returns[i] = 0.0
        else:
            returns[i] = equity[i] / equity[i - 1] - 1.0
            if equity[i] <= 0.0:
                # account wiped out: liquidate and stay flat
                bust = True
                cash = equity[i]
                pos = 0.0

    return equity, returns, positions, num_trades


def backtest(
    prices: np.ndarray,
    signals: np.ndarray,
    fees: float = 0.001,
    slippage: float = 0.0005,
    initial_capital: float = 100_000.0,
    periods_per_year: float = TRADING_DAYS,
) -> BacktestResult:
    """Run a backtest of a target-exposure signal series on a price series.

    ``signals[i]`` is the target exposure (as a multiple of equity; 1 = fully
    long, -1 = fully short, 0.5 = half long) held from the close of bar ``i``
    to the close of bar ``i + 1``. Orders fill at ``prices[i]``, so a signal
    computed from ``prices[: i + 1]`` trades at the same close it observed
    (a "trade on close" assumption). Use only data up to bar ``i`` and, if
    that is too optimistic for your market, lag your signals by one bar.

    The position is rebalanced only when the signal changes. Each rebalance
    pays ``fees + slippage`` times the traded notional. ``periods_per_year``
    sets the annualization of Sharpe, Sortino, volatility and CAGR
    (252 for daily equities, 365 for daily crypto, 8760 for hourly 24/7).
    """
    prices = np.asarray(prices, dtype=np.float64)
    signals = np.asarray(signals, dtype=np.float64)

    if prices.ndim != 1 or signals.ndim != 1:
        raise ValueError("prices and signals must be 1-D arrays")
    if len(prices) != len(signals):
        raise ValueError("prices and signals must have the same length")
    if len(prices) < 2:
        raise ValueError("need at least 2 bars to run a backtest")
    if not np.all(np.isfinite(prices)) or np.any(prices <= 0):
        raise ValueError("prices must be finite and strictly positive")
    if not np.all(np.isfinite(signals)):
        raise ValueError("signals must be finite (replace NaN warm-up values with 0)")
    if fees < 0 or slippage < 0:
        raise ValueError("fees and slippage must be non-negative")
    if np.max(np.abs(signals)) * (fees + slippage) >= 1.0:
        raise ValueError("|signal| * (fees + slippage) must be below 1")
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")

    equity, returns, positions, num_trades = _core_backtest(
        prices, signals, float(fees), float(slippage), float(initial_capital)
    )

    from backtester_mcp.metrics import compute_all
    metrics = compute_all(returns[1:], equity, num_trades, periods_per_year)

    return BacktestResult(
        equity_curve=equity,
        returns=returns,
        positions=positions,
        metrics=metrics,
    )
