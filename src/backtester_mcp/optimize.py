"""Parameter optimization with Optuna + automatic PBO check."""

import numpy as np
import optuna
from backtester_mcp.engine import backtest
from backtester_mcp.metrics import TRADING_DAYS, sharpe
from backtester_mcp.robustness import pbo, deflated_sharpe_from_returns


# suppress optuna's verbose logging
optuna.logging.set_verbosity(optuna.logging.WARNING)


def optimize(
    strategy_fn,
    prices: np.ndarray,
    param_space: dict[str, tuple[int | float, int | float]],
    metric: str = "sharpe",
    n_trials: int = 100,
    check_pbo: bool = True,
    pbo_splits: int = 16,
    seed: int = 42,
    periods_per_year: float = TRADING_DAYS,
    backtest_kwargs: dict | None = None,
) -> dict:
    """Optimize strategy parameters via Bayesian search.

    strategy_fn: callable(prices, **params) -> signals array
    param_space: {"param_name": (low, high)} — int bounds use int sampling

    Besides the best parameters, reports the deflated Sharpe ratio of the
    best trial, deflated for all ``n_trials`` using the dispersion of the
    trials' Sharpe ratios, and (if ``check_pbo``) the CSCV PBO across trials.
    Optuna trials are correlated, so ``n_trials`` overstates the number of
    independent trials and the DSR errs on the conservative side. The PBO
    and DSR are computed on net-of-cost returns. ``backtest_kwargs``
    (execution, costs) are passed to every backtest.
    """
    bt_kw = {**(backtest_kwargs or {}), "periods_per_year": periods_per_year}
    # collect returns from each trial for PBO
    trial_returns = []
    trial_params = []

    def objective(trial):
        params = {}
        for name, (lo, hi) in param_space.items():
            if isinstance(lo, int) and isinstance(hi, int):
                params[name] = trial.suggest_int(name, lo, hi)
            else:
                params[name] = trial.suggest_float(name, float(lo), float(hi))

        signals = strategy_fn(prices, **params)
        result = backtest(prices, signals, **bt_kw)
        trial_returns.append(result.returns[1:].copy())
        trial_params.append(params)
        return result.metrics[metric]

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)

    best_idx = study.best_trial.number
    best_params = trial_params[best_idx]

    out = {
        "best_params": best_params,
        "best_metric": round(study.best_value, 4),
        "metric_name": metric,
        "n_trials": n_trials,
    }

    trial_sharpes = [sharpe(r, periods_per_year=periods_per_year) for r in trial_returns]
    dsr = deflated_sharpe_from_returns(
        trial_returns[best_idx], n_trials=len(trial_returns),
        trial_sharpes=trial_sharpes, periods_per_year=periods_per_year,
    )
    out["deflated_sharpe"] = dsr
    out["trial_params"] = trial_params
    out["trial_sharpes"] = [round(float(x), 4) for x in trial_sharpes]

    if check_pbo and len(trial_returns) >= 2:
        min_len = min(len(r) for r in trial_returns)
        effective_splits = min(pbo_splits, min_len // 2)
        if effective_splits < 2:
            out["pbo"] = None
            out["pbo_warning"] = "series too short for PBO analysis"
        else:
            matrix = np.column_stack([r[:min_len] for r in trial_returns])
            try:
                pbo_result = pbo(matrix, n_splits=effective_splits)
                out["pbo"] = pbo_result["pbo"]
                out["pbo_n_combinations"] = pbo_result["n_combinations"]
            except ValueError:
                out["pbo"] = None
                out["pbo_warning"] = "insufficient data for PBO"

    return out
