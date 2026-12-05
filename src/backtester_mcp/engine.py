from dataclasses import dataclass
import numpy as np
from numba import njit

from backtester_mcp.metrics import TRADING_DAYS

EXECUTION_MODES = ("close", "next_close", "next_open")

# window of the trailing per-bar volatility used by the impact model
_IMPACT_VOL_WINDOW = 20


@dataclass(frozen=True)
class BacktestResult:
    """Output of :func:`backtest`.

    ``returns[i]`` is the net return of bar ``i`` after fees, slippage,
    market impact, borrow and financing:
    ``equity_curve[i] / equity_curve[i - 1] - 1``. ``returns[0]`` is a 0.0
    placeholder, so ``returns[1:]`` is the sample used for every
    return-based statistic. ``positions[i]`` is the target exposure held
    after bar ``i``'s trade (after any execution lag).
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
def _cost_rate(base_rate, impact_coef, sigma, volume, cash, pos, fill, target):
    """Per-unit-notional cost of moving to ``target``: fixed costs plus square-root impact.

    Impact = impact_coef * sigma * sqrt(participation), with participation =
    traded notional / (fill * bar volume), capped at 1. The traded notional is
    estimated before costs, which only matters at second order.
    """
    if impact_coef <= 0.0:
        return base_rate
    equity_pre = cash + pos * fill
    traded = abs(target * equity_pre - pos * fill)
    adv = fill * volume
    if adv > 0.0:
        participation = min(traded / adv, 1.0)
    else:
        participation = 1.0
    return base_rate + impact_coef * sigma * np.sqrt(participation)


@njit(cache=True)
def _core_backtest(prices, fill_prices, targets, base_rate, initial_capital,
                   impact_coef, sigma, volume, borrow_per_bar, financing_per_bar):
    n = len(prices)
    equity = np.empty(n)
    returns = np.empty(n)
    positions = np.empty(n)

    cash = initial_capital
    pos = 0.0
    num_trades = 0
    bust = False

    # Bar 0: equity is recorded before the opening trade, so its cost lands
    # in returns[1] and prod(1 + returns) == equity[-1] / equity[0].
    equity[0] = initial_capital
    returns[0] = 0.0
    positions[0] = targets[0]
    if targets[0] != 0.0:
        c = _cost_rate(base_rate, impact_coef, sigma[0], volume[0], cash, pos,
                       fill_prices[0], targets[0])
        cash, pos = _rebalance(cash, pos, fill_prices[0], targets[0], c)
        num_trades += 1

    for i in range(1, n):
        target = targets[i]
        positions[i] = target

        if not bust:
            # carry over (i-1, i]: borrow fee on the short notional and
            # financing on borrowed cash, both at the previous close
            if pos < 0.0:
                cash -= borrow_per_bar * (-pos) * prices[i - 1]
            if cash < 0.0:
                cash -= financing_per_bar * (-cash)

            if target != targets[i - 1]:
                old_pos = pos
                c = _cost_rate(base_rate, impact_coef, sigma[i], volume[i], cash,
                               pos, fill_prices[i], target)
                cash, pos = _rebalance(cash, pos, fill_prices[i], target, c)
                # a reversal through zero is two orders (close + open)
                num_trades += 2 if old_pos * pos < 0.0 else 1

        # Returns are measured on post-trade equity, marked at the close, so
        # every cost reaches every return-based statistic.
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


def trailing_volatility(prices: np.ndarray, window: int = _IMPACT_VOL_WINDOW) -> np.ndarray:
    """Per-bar return volatility known before each bar trades.

    ``out[i]`` is the population std of the bar returns ending at bars
    ``i - window .. i - 1``, so it never uses bar ``i``'s own return. Bars
    with fewer than two prior returns use the estimate from the first
    ``window`` returns.
    """
    import pandas as pd

    prices = np.asarray(prices, dtype=np.float64)
    n = len(prices)
    r = np.full(n, np.nan)
    r[1:] = prices[1:] / prices[:-1] - 1.0
    # rolling window ending at bar i - 1 (shift), NaN bar 0 is skipped
    out = (pd.Series(r).rolling(window, min_periods=2).std(ddof=0)
           .shift(1).to_numpy().copy())
    head = r[1:window + 1]
    fallback = float(np.std(head)) if len(head) >= 2 else 0.0
    out[np.isnan(out)] = fallback
    return out


def backtest(
    prices: np.ndarray,
    signals: np.ndarray,
    fees: float = 0.001,
    slippage: float = 0.0005,
    initial_capital: float = 100_000.0,
    periods_per_year: float = TRADING_DAYS,
    execution: str = "close",
    open_prices: np.ndarray | None = None,
    volume: np.ndarray | None = None,
    impact_coef: float = 0.0,
    borrow_rate: float = 0.0,
    financing_rate: float = 0.0,
) -> BacktestResult:
    """Run a backtest of a target-exposure signal series on a close-price series.

    ``signals[i]`` is the target exposure (a multiple of equity: 1 = fully
    long, -1 = fully short, 0.5 = half long) decided at the close of bar
    ``i`` from data up to that close. When it trades depends on ``execution``:

    - ``"close"`` (default): at the close of bar ``i`` itself, i.e. the same
      price the signal observed. Optimistic; kept for backward compatibility.
    - ``"next_close"``: at the close of bar ``i + 1`` (a one-bar delay).
    - ``"next_open"``: at ``open_prices[i + 1]``, the first price you could
      realistically trade at after observing the close. Needs ``open_prices``.

    The position is rebalanced only when the target changes. Each rebalance
    pays ``fees + slippage`` plus, if ``impact_coef > 0``, square-root market
    impact ``impact_coef * sigma * sqrt(traded notional / (price * volume))``
    per unit of traded notional (Almgren et al. 2005; Toth et al. 2011 find
    the coefficient is of order 1). ``sigma`` is a trailing 20-bar
    volatility, ``volume`` the bar's traded volume in units (shares,
    contracts), and participation is capped at 1; impact therefore scales
    with ``initial_capital``. Because both sigma and volume are per bar, the
    impact is the same whatever the bar frequency.

    ``borrow_rate`` (annual) is charged on the short notional and
    ``financing_rate`` (annual) on negative cash, i.e. borrowing to hold
    more than 100% long, accrued each bar as rate / ``periods_per_year``.
    Cash balances earn nothing, consistent with Sharpe computed against a
    zero risk-free rate. ``periods_per_year`` also sets the annualization of
    Sharpe, Sortino, volatility and CAGR (252 for daily equities, 365 for
    daily crypto, 8760 for hourly 24/7 data).
    """
    prices = np.asarray(prices, dtype=np.float64)
    signals = np.asarray(signals, dtype=np.float64)

    if prices.ndim != 1 or signals.ndim != 1:
        raise ValueError("prices and signals must be 1-D arrays")
    n = len(prices)
    if len(signals) != n:
        raise ValueError("prices and signals must have the same length")
    if n < 2:
        raise ValueError("need at least 2 bars to run a backtest")
    if not np.all(np.isfinite(prices)) or np.any(prices <= 0):
        raise ValueError("prices must be finite and strictly positive")
    if not np.all(np.isfinite(signals)):
        raise ValueError("signals must be finite (replace NaN warm-up values with 0)")
    if fees < 0 or slippage < 0 or impact_coef < 0:
        raise ValueError("fees, slippage and impact_coef must be non-negative")
    if borrow_rate < 0 or financing_rate < 0:
        raise ValueError("borrow_rate and financing_rate must be non-negative")
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")
    if execution not in EXECUTION_MODES:
        raise ValueError(f"execution must be one of {EXECUTION_MODES}")

    if execution == "close":
        targets = signals
    else:
        targets = np.concatenate([[0.0], signals[:-1]])

    if execution == "next_open":
        if open_prices is None:
            raise ValueError("execution='next_open' needs open_prices")
        fill = np.asarray(open_prices, dtype=np.float64)
        if fill.shape != prices.shape:
            raise ValueError("open_prices must have the same length as prices")
        if not np.all(np.isfinite(fill)) or np.any(fill <= 0):
            raise ValueError("open_prices must be finite and strictly positive")
    else:
        fill = prices

    if impact_coef > 0:
        if volume is None:
            raise ValueError("impact_coef > 0 needs volume")
        vol = np.asarray(volume, dtype=np.float64)
        if vol.shape != prices.shape:
            raise ValueError("volume must have the same length as prices")
        vol = np.where(np.isfinite(vol), vol, 0.0)
        sigma = trailing_volatility(prices)
    else:
        vol = np.ones(n)
        sigma = np.zeros(n)

    max_rate = fees + slippage + impact_coef * float(np.max(sigma))
    if np.max(np.abs(signals)) * max_rate >= 1.0:
        raise ValueError("|signal| * per-trade cost rate must be below 1")

    equity, returns, positions, num_trades = _core_backtest(
        prices, fill, targets, float(fees + slippage), float(initial_capital),
        float(impact_coef), sigma, vol,
        float(borrow_rate) / periods_per_year,
        float(financing_rate) / periods_per_year,
    )

    from backtester_mcp.metrics import compute_all
    metrics = compute_all(returns[1:], equity, num_trades, periods_per_year)

    return BacktestResult(
        equity_curve=equity,
        returns=returns,
        positions=positions,
        metrics=metrics,
    )


def slice_backtest_kwargs(kwargs: dict | None, index) -> dict:
    """Apply ``index`` (a slice or mask) to every per-bar array in backtest kwargs."""
    out = {}
    for k, v in (kwargs or {}).items():
        out[k] = np.asarray(v)[index] if isinstance(v, (np.ndarray, list)) else v
    return out


def execution_kwargs(arrays: dict, execution: str = "auto",
                     borrow_rate: float = 0.0, financing_rate: float = 0.0) -> dict:
    """Backtest keyword arguments for a dataset's arrays.

    ``execution="auto"`` (the CLI and MCP default) fills at the next bar's
    open when the data has an open column, else at the next bar's close.
    """
    if execution == "auto":
        execution = "next_open" if arrays.get("open") is not None else "next_close"
    if execution not in EXECUTION_MODES:
        raise ValueError(f"execution must be 'auto' or one of {EXECUTION_MODES}")
    kw = {"execution": execution, "borrow_rate": float(borrow_rate),
          "financing_rate": float(financing_rate)}
    if execution == "next_open":
        if arrays.get("open") is None:
            raise ValueError("execution='next_open' needs an open column in the data")
        kw["open_prices"] = arrays["open"]
    return kw
