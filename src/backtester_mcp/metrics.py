"""Performance metrics computed from per-bar returns and an equity curve.

All return-based metrics take per-bar simple returns that are already net of
transaction costs (the engine produces them that way). Annualized figures use
``periods_per_year``; the default of 252 is only right for daily equity data.
"""

import numpy as np

TRADING_DAYS = 252


def sharpe(returns: np.ndarray, risk_free: float = 0.0,
           periods_per_year: float = TRADING_DAYS) -> float:
    """Annualized Sharpe ratio: mean / std of per-bar excess returns * sqrt(periods_per_year).

    ``risk_free`` is an annual rate, spread evenly across bars. Pass
    ``periods_per_year=1`` for the per-bar (non-annualized) Sharpe used by
    the probabilistic and deflated Sharpe ratio. The standard deviation is the
    population (ddof=0) estimator.
    """
    returns = np.asarray(returns, dtype=np.float64)
    if len(returns) == 0:
        return 0.0
    excess = returns - risk_free / periods_per_year
    std = np.std(excess)
    if std == 0:
        return 0.0
    return float(np.mean(excess) / std * np.sqrt(periods_per_year))


def sortino(returns: np.ndarray, risk_free: float = 0.0,
            periods_per_year: float = TRADING_DAYS) -> float:
    """Annualized Sortino ratio with a target of ``risk_free``.

    The downside deviation is the target semideviation
    sqrt(mean(min(r - target, 0)^2)) taken over *all* bars, as defined by
    Sortino & Price (1994), not only over the losing bars.
    """
    returns = np.asarray(returns, dtype=np.float64)
    if len(returns) == 0:
        return 0.0
    excess = returns - risk_free / periods_per_year
    if not np.any(excess < 0):
        return float("inf")
    down_std = np.sqrt(np.mean(np.minimum(excess, 0.0) ** 2))
    if down_std == 0:
        return 0.0
    return float(np.mean(excess) / down_std * np.sqrt(periods_per_year))


def max_drawdown(equity: np.ndarray) -> float:
    peak = np.maximum.accumulate(equity)
    dd = (equity - peak) / peak
    return float(np.min(dd))


def max_drawdown_duration(equity: np.ndarray) -> int:
    """Number of periods in the longest drawdown."""
    peak = np.maximum.accumulate(equity)
    in_dd = equity < peak
    if not np.any(in_dd):
        return 0
    longest = 0
    current = 0
    for v in in_dd:
        if v:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def calmar(returns: np.ndarray, equity: np.ndarray,
           periods_per_year: float = TRADING_DAYS) -> float:
    dd = max_drawdown(equity)
    if dd == 0:
        return float("inf")
    cagr_val = cagr(equity, periods_per_year)
    return float(cagr_val / abs(dd))


def win_rate(returns: np.ndarray) -> float:
    """Fraction of non-zero bars with a positive return (bar-level, not per trade)."""
    trades = returns[returns != 0]
    if len(trades) == 0:
        return 0.0
    return float(np.sum(trades > 0) / len(trades))


def profit_factor(returns: np.ndarray) -> float:
    """Sum of positive bar returns over the absolute sum of negative bar returns."""
    gains = np.sum(returns[returns > 0])
    losses = abs(np.sum(returns[returns < 0]))
    if losses == 0:
        return float("inf")
    return float(gains / losses)


def total_return(equity: np.ndarray) -> float:
    return float(equity[-1] / equity[0] - 1.0)


def cagr(equity: np.ndarray, periods_per_year: float = TRADING_DAYS) -> float:
    """Compound annual growth rate. An equity curve of n points spans n - 1 periods."""
    n_years = (len(equity) - 1) / periods_per_year
    if n_years <= 0:
        return 0.0
    growth = equity[-1] / equity[0]
    if growth <= 0:
        return -1.0
    return float(growth ** (1.0 / n_years) - 1.0)


def volatility(returns: np.ndarray, periods_per_year: float = TRADING_DAYS) -> float:
    return float(np.std(returns) * np.sqrt(periods_per_year))


def compute_all(returns: np.ndarray, equity: np.ndarray, num_trades: int,
                periods_per_year: float = TRADING_DAYS) -> dict:
    """All headline metrics. ``returns`` should be the per-bar net returns."""
    ppy = periods_per_year
    return {
        "sharpe": round(sharpe(returns, periods_per_year=ppy), 4),
        "sortino": round(sortino(returns, periods_per_year=ppy), 4),
        "max_drawdown": round(max_drawdown(equity), 4),
        "max_drawdown_duration": max_drawdown_duration(equity),
        "calmar": round(calmar(returns, equity, ppy), 4),
        "win_rate": round(win_rate(returns), 4),
        "profit_factor": round(profit_factor(returns), 4),
        "total_return": round(total_return(equity), 4),
        "cagr": round(cagr(equity, ppy), 4),
        "volatility": round(volatility(returns, ppy), 4),
        "num_trades": num_trades,
    }
