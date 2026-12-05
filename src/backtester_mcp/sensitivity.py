"""Execution scenarios and stress testing."""
from __future__ import annotations

import numpy as np

from backtester_mcp.engine import backtest
from backtester_mcp.metrics import TRADING_DAYS
from backtester_mcp.orderbook import FillModel


# square-root impact coefficient for the base scenario; empirical estimates
# are of order 1 (Almgren et al. 2005; Toth et al. 2011)
BASE_IMPACT_COEF = 1.0


def cost_scenarios(
    prices: np.ndarray,
    high: np.ndarray | None = None,
    low: np.ndarray | None = None,
    volume: np.ndarray | None = None,
    borrow_rate: float = 0.0,
    financing_rate: float = 0.0,
) -> tuple[dict, FillModel]:
    """Backtest cost settings for the optimistic / base / conservative scenarios.

    optimistic: no costs of any kind. base: 10 bp fee + half the estimated
    spread per side, square-root impact with coefficient 1 when volume is
    available, and the given borrow and financing rates. conservative:
    double every base cost (20 bp fee, the full spread, impact coefficient 2,
    twice the borrow and financing rates).
    """
    fm = FillModel(prices, high=high, low=low, volume=volume)
    has_volume = volume is not None and np.nansum(volume) > 0
    impact = BASE_IMPACT_COEF if has_volume else 0.0
    vol_kw = {"volume": volume} if has_volume else {}
    scen = {
        "optimistic": {"fees": 0.0, "slippage": 0.0},
        "base": {"fees": 0.001, "slippage": fm.spread / 2.0,
                 "impact_coef": impact, "borrow_rate": borrow_rate,
                 "financing_rate": financing_rate, **vol_kw},
        "conservative": {"fees": 0.002, "slippage": fm.spread,
                         "impact_coef": 2 * impact, "borrow_rate": 2 * borrow_rate,
                         "financing_rate": 2 * financing_rate, **vol_kw},
    }
    return scen, fm


def run_execution_scenarios(
    prices: np.ndarray,
    signals: np.ndarray,
    high: np.ndarray | None = None,
    low: np.ndarray | None = None,
    volume: np.ndarray | None = None,
    periods_per_year: float = TRADING_DAYS,
    backtest_kwargs: dict | None = None,
) -> dict:
    """Run optimistic / base / conservative backtests side by side.

    See :func:`cost_scenarios` for the cost settings. ``backtest_kwargs``
    sets the execution timing (``execution``, ``open_prices``) and the
    borrow/financing rates of the base scenario; cost keys in it are
    overridden by the scenario.
    """
    kw = dict(backtest_kwargs or {})
    borrow = kw.pop("borrow_rate", 0.0)
    financing = kw.pop("financing_rate", 0.0)
    for k in ("fees", "slippage", "impact_coef", "volume", "periods_per_year"):
        kw.pop(k, None)
    scen, fm = cost_scenarios(prices, high, low, volume, borrow, financing)

    out = {}
    for name, costs in scen.items():
        out[name] = backtest(prices, signals, periods_per_year=periods_per_year,
                             **kw, **costs).metrics
    summary = fm.summary()
    summary["impact_model"] = ("square_root" if scen["base"].get("impact_coef")
                               else "none (no volume data)")
    out["fill_summary"] = summary
    return out


def stress_test(
    prices: np.ndarray,
    signals: np.ndarray,
    periods_per_year: float = TRADING_DAYS,
    backtest_kwargs: dict | None = None,
) -> dict:
    """Run backtest under varied cost and regime assumptions.

    The high-volatility slice concatenates non-contiguous bars, so its
    metrics are indicative only.
    """
    prices = np.asarray(prices, dtype=np.float64)
    signals = np.asarray(signals, dtype=np.float64)
    n = len(prices)
    mid = n // 2

    from backtester_mcp.engine import slice_backtest_kwargs

    ppy = periods_per_year
    kw = dict(backtest_kwargs or {})
    for k in ("fees", "slippage", "periods_per_year"):
        kw.pop(k, None)
    first = slice_backtest_kwargs(kw, slice(None, mid))
    second = slice_backtest_kwargs(kw, slice(mid, None))
    results: dict[str, dict] = {}
    results["high_fees"] = backtest(
        prices, signals, fees=0.003, slippage=0.001, periods_per_year=ppy, **kw
    ).metrics
    results["wide_spread"] = backtest(
        prices, signals, fees=0.001, slippage=0.002, periods_per_year=ppy, **kw
    ).metrics
    results["first_half"] = backtest(
        prices[:mid], signals[:mid], periods_per_year=ppy, **first
    ).metrics
    results["second_half"] = backtest(
        prices[mid:], signals[mid:], periods_per_year=ppy, **second
    ).metrics

    # high-volatility regime filter
    rets = np.diff(prices) / prices[:-1]
    if len(rets) > 20:
        kernel = np.ones(20) / 20
        rolling_var = np.convolve(rets**2, kernel, mode="valid")
        rolling_vol = np.sqrt(rolling_var)
        med_vol = float(np.median(rolling_vol))
        offset = len(prices) - len(rolling_vol)
        mask = np.zeros(n, dtype=bool)
        mask[offset:] = rolling_vol > med_vol
        if np.sum(mask) >= 50:
            results["high_volatility"] = backtest(
                prices[mask], signals[mask], periods_per_year=ppy,
                **slice_backtest_kwargs(kw, mask)
            ).metrics

    return results
