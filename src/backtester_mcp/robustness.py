"""Overfitting detection: PBO, bootstrap Sharpe CI, probabilistic and deflated Sharpe ratio."""

import itertools
import numpy as np
from backtester_mcp.metrics import sharpe, TRADING_DAYS

EULER_GAMMA = 0.5772156649015329


def pbo(returns_matrix: np.ndarray, n_splits: int = 16,
        max_combinations: int = 500, seed: int = 42) -> dict:
    """Probability of Backtest Overfitting via CSCV (Bailey, Borwein, Lopez de Prado & Zhu, 2017).

    returns_matrix: (n_periods, n_strategies) array of returns, one column per
    trial (strategy or parameter set). The rows are cut into ``n_splits``
    equal blocks (S must be even, so an odd value is rounded down); every
    choice of S/2 blocks is an in-sample set and its complement the
    out-of-sample set. For each split the in-sample Sharpe winner gets its
    out-of-sample relative rank w = rank / (N + 1) (rank 1 = worst) and logit
    lambda = ln(w / (1 - w)). PBO is the fraction of splits with lambda <= 0,
    i.e. where the in-sample winner is at or below the out-of-sample median.
    When there are more than ``max_combinations`` splits a seeded random
    subset is used.
    """
    returns_matrix = np.asarray(returns_matrix, dtype=np.float64)
    n_periods, n_strats = returns_matrix.shape
    if n_strats < 2:
        raise ValueError("need at least 2 strategies to compute PBO")

    n_splits = int(n_splits) - int(n_splits) % 2
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    block_size = n_periods // n_splits
    if block_size < 2:
        raise ValueError("not enough data for requested n_splits")

    blocks = [returns_matrix[i * block_size:(i + 1) * block_size]
              for i in range(n_splits)]

    half = n_splits // 2
    combos = list(itertools.combinations(range(n_splits), half))
    rng = np.random.default_rng(seed)
    if len(combos) > max_combinations:
        idx = rng.choice(len(combos), max_combinations, replace=False)
        combos = [combos[i] for i in idx]

    all_indices = set(range(n_splits))
    logits = []
    for is_indices in combos:
        oos_indices = sorted(all_indices - set(is_indices))
        is_returns = np.vstack([blocks[i] for i in is_indices])
        oos_returns = np.vstack([blocks[i] for i in oos_indices])

        is_sharpes = np.array([sharpe(is_returns[:, j]) for j in range(n_strats)])
        best_is = int(np.argmax(is_sharpes))

        oos_sharpes = np.array([sharpe(oos_returns[:, j]) for j in range(n_strats)])
        # ascending rank of the IS winner out of sample (1 = worst, N = best);
        # ties count against it, which keeps the estimate conservative
        rank = int(np.sum(oos_sharpes < oos_sharpes[best_is])) + 1
        w = rank / (n_strats + 1)
        logits.append(np.log(w / (1 - w)))

    logits = np.array(logits)
    pbo_score = float(np.mean(logits <= 0))
    return {
        "pbo": round(pbo_score, 4),
        "n_combinations": len(combos),
        "n_splits": n_splits,
        "logits": logits,
    }


def optimal_block_length(x: np.ndarray) -> float:
    """Expected block length for the stationary bootstrap (Politis & White 2004).

    Uses the Patton, Politis & White (2009) correction and follows the
    conventions of their reference code (the same estimator as
    ``arch.bootstrap.optimal_block_length``): autocorrelations are tested
    against 2 * sqrt(log10(n) / n), a flat-top lag window of width 2 * m is
    applied, and the result is capped at min(3 * sqrt(n), n / 3). Returns at
    least 1 (1 = no serial dependence detected, i.e. the i.i.d. bootstrap).
    """
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < 4:
        return 1.0
    eps = x - x.mean()
    b_max = np.ceil(min(3 * np.sqrt(n), n / 3))
    kn = max(5, int(np.log10(n)))
    m_max = int(np.ceil(np.sqrt(n))) + kn
    cv = 2 * np.sqrt(np.log10(n) / n)
    acv = np.zeros(m_max + 1)
    abs_acorr = np.zeros(m_max + 1)
    opt_m = None
    for i in range(min(m_max, n - 2) + 1):
        v1 = eps[i + 1:] @ eps[i + 1:]
        v2 = eps[:-(i + 1)] @ eps[:-(i + 1)]
        cross = eps[i:] @ eps[:n - i]
        acv[i] = cross / n
        abs_acorr[i] = abs(cross) / np.sqrt(v1 * v2) if v1 * v2 > 0 else 0.0
        if i >= kn and opt_m is None and np.all(abs_acorr[i - kn:i] < cv):
            opt_m = i - kn
    m = 2 * max(opt_m, 1) if opt_m is not None else m_max
    m = min(m, m_max)

    g = 0.0
    lr_acv = acv[0]
    for k in range(1, m + 1):
        lam = 1.0 if k / m <= 0.5 else 2 * (1 - k / m)
        g += 2 * lam * k * acv[k]
        lr_acv += 2 * lam * acv[k]
    if lr_acv <= 0:
        return 1.0
    b = (2 * g ** 2 / (2 * lr_acv ** 2)) ** (1 / 3) * n ** (1 / 3)
    return float(max(1.0, min(b, b_max)))


def _stationary_indices(rng, n: int, block: float) -> np.ndarray:
    """One stationary-bootstrap resample of positions 0..n-1 (Politis & Romano 1994).

    Blocks start at uniform random positions, have geometric lengths with mean
    ``block`` and wrap around the end of the sample.
    """
    new_block = rng.random(n) < 1.0 / block
    new_block[0] = True
    starts = rng.integers(0, n, n)[new_block]
    block_id = np.cumsum(new_block) - 1
    first_t = np.flatnonzero(new_block)
    offset = np.arange(n) - first_t[block_id]
    return (starts[block_id] + offset) % n


def bootstrap_sharpe(returns: np.ndarray, n_samples: int = 10_000,
                     ci: float = 0.95, seed: int = 42,
                     periods_per_year: float = TRADING_DAYS,
                     method: str = "stationary",
                     block_length: float | None = None) -> dict:
    """Percentile bootstrap confidence interval for the annualized Sharpe ratio.

    ``method="stationary"`` (default) resamples blocks of consecutive bars
    with geometric lengths (Politis & Romano 1994), preserving
    autocorrelation and volatility clustering that an i.i.d. resample
    destroys. The mean block length is ``block_length`` or, by default,
    :func:`optimal_block_length` of the squared demeaned returns or of the
    returns, whichever shows more dependence (the Sharpe ratio depends on
    both the mean and the variance). ``method="iid"`` resamples single bars,
    as v0.1.x did. Pass net-of-cost returns.
    """
    returns = np.asarray(returns, dtype=np.float64)
    n = len(returns)
    if n < 2:
        raise ValueError("need at least 2 returns for a bootstrap CI")
    if method not in ("stationary", "iid"):
        raise ValueError("method must be 'stationary' or 'iid'")
    rng = np.random.default_rng(seed)

    if method == "iid":
        block = 1.0
    elif block_length is not None:
        block = float(block_length)
        if block < 1:
            raise ValueError("block_length must be >= 1")
    else:
        demeaned = returns - returns.mean()
        block = max(optimal_block_length(returns),
                    optimal_block_length(demeaned ** 2))

    sharpes = np.empty(n_samples)
    for i in range(n_samples):
        if block <= 1.0:
            sample = returns[rng.integers(0, n, n)]
        else:
            sample = returns[_stationary_indices(rng, n, block)]
        sharpes[i] = sharpe(sample, periods_per_year=periods_per_year)

    alpha = (1 - ci) / 2
    lo = float(np.percentile(sharpes, alpha * 100))
    hi = float(np.percentile(sharpes, (1 - alpha) * 100))
    point = sharpe(returns, periods_per_year=periods_per_year)

    return {
        "sharpe": round(point, 4),
        "ci_lower": round(lo, 4),
        "ci_upper": round(hi, 4),
        "ci_includes_zero": lo <= 0 <= hi,
        "method": method,
        "block_length": round(block, 2),
        "distribution": sharpes,
    }


def expected_max_sharpe(n_trials: int) -> float:
    """E[max of n_trials i.i.d. standard normals], in units of the trial Sharpe std.

    The approximation (1 - g) * Z^-1(1 - 1/N) + g * Z^-1(1 - 1/(N e)) used by
    Bailey & Lopez de Prado (2014), with g the Euler-Mascheroni constant.
    Returns 0 for a single trial.
    """
    from scipy import stats

    if n_trials <= 1:
        return 0.0
    return float((1 - EULER_GAMMA) * stats.norm.ppf(1 - 1 / n_trials)
                 + EULER_GAMMA * stats.norm.ppf(1 - 1 / (n_trials * np.e)))


def probabilistic_sharpe(observed_sharpe: float, benchmark_sharpe: float,
                         n_returns: int, skew: float = 0.0,
                         kurtosis: float = 3.0) -> float:
    """Probabilistic Sharpe Ratio, Prob[true SR > benchmark] (Bailey & Lopez de Prado, 2012).

    Both Sharpe ratios are per bar (not annualized), ``n_returns`` is the
    number of bars T and ``kurtosis`` is the non-excess (Pearson) kurtosis
    (3 for a normal distribution). The standard error follows Mertens (2002):
    sqrt((1 - skew*SR + (kurtosis - 1)/4 * SR^2) / (T - 1)).
    """
    from scipy import stats

    if n_returns < 2:
        raise ValueError("need at least 2 returns")
    var = 1 - skew * observed_sharpe + (kurtosis - 1) / 4 * observed_sharpe ** 2
    # Pearson's inequality (kurtosis >= skew^2 + 1) keeps this positive for
    # real data; the floor only guards degenerate inputs
    var = max(var, 1e-12)
    z = (observed_sharpe - benchmark_sharpe) * np.sqrt(n_returns - 1) / np.sqrt(var)
    return float(stats.norm.cdf(z))


def deflated_sharpe(observed_sharpe: float, n_returns: int,
                    n_strategies: int, skew: float = 0.0,
                    kurtosis: float = 3.0,
                    sharpe_variance: float | None = None) -> dict:
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014).

    DSR = PSR(SR0), the probability that the true Sharpe exceeds the Sharpe
    you would expect from the best of ``n_strategies`` zero-skill trials:

        SR0 = sqrt(sharpe_variance) * E[max of n_strategies standard normals]

    Units matter. ``observed_sharpe`` must be the per-bar (non-annualized)
    Sharpe of the selected strategy and ``n_returns`` the number of bars; an
    annualized Sharpe here inflates the test statistic by sqrt(periods per
    year). ``skew`` and ``kurtosis`` (non-excess) are those of the selected
    strategy's returns. ``sharpe_variance`` is the variance of the per-bar
    Sharpe ratios across all trials; when it is unknown the null value
    1 / (n_returns - 1) (the sampling variance of a zero Sharpe) is used.
    ``n_strategies`` should be the number of *independent* trials; correlated
    trials overstate it, which makes the test conservative.

    With a single trial SR0 = 0 and DSR is the PSR against zero, a one-sided
    test of a positive Sharpe that allows for non-normal returns.

    Returns ``dsr`` (the probability, as defined in the paper),
    ``p_value`` = 1 - dsr, ``z_score`` and ``expected_max_sharpe`` (SR0, per bar).
    Before v0.1.1 ``dsr`` held the z-score.
    """
    from scipy import stats

    if n_returns < 2:
        raise ValueError("need at least 2 returns")
    n_strategies = max(int(n_strategies), 1)
    if sharpe_variance is None:
        sharpe_variance = 1.0 / (n_returns - 1)
    if sharpe_variance < 0:
        raise ValueError("sharpe_variance must be non-negative")

    sr0 = float(np.sqrt(sharpe_variance) * expected_max_sharpe(n_strategies))
    psr = probabilistic_sharpe(observed_sharpe, sr0, n_returns, skew, kurtosis)
    z = float(stats.norm.ppf(psr)) if 0 < psr < 1 else (
        float("inf") if psr >= 1 else float("-inf"))

    return {
        "dsr": round(psr, 4),
        "p_value": round(1 - psr, 4),
        "z_score": round(z, 4),
        "expected_max_sharpe": round(sr0, 6),
        "n_strategies": n_strategies,
    }


def deflated_sharpe_from_returns(returns: np.ndarray, n_trials: int = 1,
                                 trial_sharpes: np.ndarray | None = None,
                                 periods_per_year: float = TRADING_DAYS) -> dict:
    """Deflated Sharpe ratio computed directly from a net-of-cost return series.

    Derives the per-bar Sharpe, T, skewness and (non-excess) kurtosis from
    ``returns``. ``trial_sharpes`` are the *annualized* Sharpe ratios of every
    trial (the selected one included), in the same ``periods_per_year`` units;
    they set the across-trial variance and, if longer than ``n_trials``, the
    trial count. Output adds annualized views of the observed Sharpe and
    the expected-maximum benchmark.
    """
    from scipy import stats

    r = np.asarray(returns, dtype=np.float64)
    if len(r) < 2:
        raise ValueError("need at least 2 returns")
    sr = sharpe(r, periods_per_year=1)
    if np.std(r) == 0:
        skew, kurt = 0.0, 3.0
    else:
        skew = float(stats.skew(r))
        kurt = float(stats.kurtosis(r, fisher=False))

    variance = None
    if trial_sharpes is not None:
        ts = np.asarray(trial_sharpes, dtype=np.float64) / np.sqrt(periods_per_year)
        n_trials = max(int(n_trials), len(ts))
        if len(ts) >= 2:
            variance = float(np.var(ts, ddof=1))

    out = deflated_sharpe(sr, len(r), n_trials, skew=skew, kurtosis=kurt,
                          sharpe_variance=variance)
    ann = np.sqrt(periods_per_year)
    out.update({
        "sharpe_per_bar": round(sr, 6),
        "sharpe_annualized": round(sr * ann, 4),
        "expected_max_sharpe_annualized": round(out["expected_max_sharpe"] * ann, 4),
        "trial_sharpe_variance": round(
            variance if variance is not None else 1.0 / (len(r) - 1), 8),
        "trial_sharpe_variance_source": "trials" if variance is not None
        else "null_approximation",
        "n_returns": len(r),
        "skew": round(skew, 4),
        "kurtosis": round(kurt, 4),
    })
    return out


def pbo_from_trials(
    strategy_fn,
    prices: np.ndarray,
    trial_params: list[dict],
    selected: int | None = None,
    pbo_splits: int = 10,
    backtest_kwargs: dict | None = None,
) -> dict:
    """PBO and deflated Sharpe over the parameter sets you actually tried.

    This is the real CSCV PBO of a search (Bailey et al. 2017): every entry
    of ``trial_params`` is backtested with ``backtest_kwargs``, and the
    resulting net returns form the trials matrix. The deflated Sharpe of the
    selected trial (``selected``, default the best full-sample Sharpe) is
    corrected for ``len(trial_params)`` trials using the dispersion of
    their Sharpe ratios.
    """
    from backtester_mcp.engine import backtest

    if len(trial_params) < 2:
        raise ValueError("need at least 2 trial parameter sets")
    kw = dict(backtest_kwargs or {})
    ppy = kw.get("periods_per_year", TRADING_DAYS)
    prices = np.asarray(prices, dtype=np.float64)
    rets = []
    for params in trial_params:
        signals = strategy_fn(prices, **params)
        rets.append(backtest(prices, signals, **kw).returns[1:])
    trial_sharpes = np.array([sharpe(r, periods_per_year=ppy) for r in rets])
    if selected is None:
        selected = int(np.argmax(trial_sharpes))

    matrix = np.column_stack(rets)
    splits = min(pbo_splits, len(matrix) // 2)
    pbo_out = pbo(matrix, n_splits=splits)
    dsr = deflated_sharpe_from_returns(
        rets[selected], n_trials=len(trial_params),
        trial_sharpes=trial_sharpes, periods_per_year=ppy,
    )
    return {
        "pbo": pbo_out["pbo"],
        "n_combinations": pbo_out["n_combinations"],
        "n_splits": pbo_out["n_splits"],
        "n_trials": len(trial_params),
        "selected": selected,
        "selected_params": trial_params[selected],
        "trial_sharpes": [round(float(x), 4) for x in trial_sharpes],
        "deflated_sharpe": dsr,
    }


def perturbation_pbo(
    strategy_fn,
    prices: np.ndarray,
    params: dict,
    n_variants: int = 20,
    jitter: float = 0.2,
    pbo_splits: int = 10,
    seed: int = 42,
    fees: float = 0.001,
    slippage: float = 0.0005,
    backtest_kwargs: dict | None = None,
) -> dict:
    """CSCV PBO over randomly jittered variants of a single parameterization.

    A heuristic for parameter fragility, not the PBO of your actual research
    process: the variants are drawn around the chosen parameters rather than
    being the trials you really searched. Variants are backtested net of
    ``fees`` and ``slippage``. For the PBO of a real search, pass its
    returns matrix to :func:`pbo`, or use :func:`pbo_from_trials` with the
    parameter sets you tried (``optimize`` does this automatically).
    ``backtest_kwargs`` are passed to every backtest (execution, costs...).
    """
    from backtester_mcp.engine import backtest

    rng = np.random.default_rng(seed)
    prices = np.asarray(prices, dtype=np.float64)
    all_returns = []
    param_ranges = {k: [] for k in params}

    for _ in range(n_variants):
        variant = {}
        for k, v in params.items():
            scale = abs(v) * jitter if v != 0 else jitter
            perturbed = v + rng.uniform(-scale, scale)
            if isinstance(v, int):
                perturbed = max(1, round(perturbed))
            variant[k] = perturbed
            param_ranges[k].append(perturbed)

        signals = strategy_fn(prices, **variant)
        kw = {"fees": fees, "slippage": slippage, **(backtest_kwargs or {})}
        result = backtest(prices, signals, **kw)
        all_returns.append(result.returns[1:].copy())

    min_len = min(len(r) for r in all_returns)
    if min_len < pbo_splits * 2:
        return {"pbo": None, "warning": "series too short for PBO"}

    matrix = np.column_stack([r[:min_len] for r in all_returns])
    effective_splits = min(pbo_splits, min_len // 2)
    pbo_result = pbo(matrix, n_splits=effective_splits)

    ranges = {k: (round(min(v), 4), round(max(v), 4))
              for k, v in param_ranges.items()}
    return {
        "pbo": pbo_result["pbo"],
        "n_variants": n_variants,
        "n_combinations": pbo_result["n_combinations"],
        "n_splits": pbo_result["n_splits"],
        "param_ranges": ranges,
    }


def walk_forward(
    strategy_fn,
    prices: np.ndarray,
    param_space: dict[str, tuple[int | float, int | float]],
    n_windows: int = 5,
    train_pct: float = 0.7,
    metric: str = "sharpe",
    n_trials: int = 30,
    seed: int = 42,
    periods_per_year: float = TRADING_DAYS,
    backtest_kwargs: dict | None = None,
) -> dict:
    """Anchored (expanding-window) walk-forward optimization with an Optuna inner loop.

    The series is cut into ``n_windows + 1`` equal segments. Window k optimizes
    on every bar before segment k + 1 and is scored on segment k + 1 alone, so
    test bars are never seen by the optimizer. Signals for a test segment are
    generated from the full history up to its last bar and then sliced, so
    indicator warm-up does not eat into the test window; this assumes the
    strategy is causal (signal i uses prices up to i only).

    ``train_pct`` is unused and kept only for backward compatibility.
    ``backtest_kwargs`` (execution, costs, per-bar arrays such as
    ``open_prices``/``volume``, which are sliced to each window) are passed
    to every backtest.
    """
    from backtester_mcp.engine import slice_backtest_kwargs
    import optuna
    from backtester_mcp.engine import backtest

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    prices = np.asarray(prices, dtype=np.float64)
    n = len(prices)
    seg_size = n // (n_windows + 1)
    if seg_size < 10:
        raise ValueError("not enough data for requested n_windows")

    windows = []
    oos_returns = []
    for i in range(n_windows):
        train_end = (i + 1) * seg_size
        test_start = train_end
        test_end = min(test_start + seg_size, n)

        train_kw = slice_backtest_kwargs(backtest_kwargs, slice(0, train_end))
        test_kw = slice_backtest_kwargs(backtest_kwargs, slice(test_start, test_end))
        test_kw["periods_per_year"] = periods_per_year
        best_params = _wf_optimize(
            strategy_fn, prices[:train_end], param_space,
            metric, n_trials, seed + i, train_kw,
        )
        signals = np.asarray(strategy_fn(prices[:test_end], **best_params),
                             dtype=np.float64)[test_start:test_end]
        result = backtest(prices[test_start:test_end], signals, **test_kw)
        oos_returns.append(result.returns[1:])

        windows.append({
            "train_start": 0,
            "train_end": train_end,
            "test_start": test_start,
            "test_end": test_end,
            "best_params": best_params,
            "oos_metrics": result.metrics,
        })

    oos_sharpes = [w["oos_metrics"]["sharpe"] for w in windows]
    stability = sum(1 for s in oos_sharpes if s > 0) / len(oos_sharpes)
    agg_sharpe = float(np.mean(oos_sharpes))
    pooled = sharpe(np.concatenate(oos_returns), periods_per_year=periods_per_year)

    return {
        "windows": windows,
        "aggregate_oos_sharpe": round(agg_sharpe, 4),
        "pooled_oos_sharpe": round(pooled, 4),
        "stability_score": round(stability, 4),
    }


def _wf_optimize(strategy_fn, prices, param_space, metric, n_trials, seed,
                 backtest_kwargs=None):
    """Single-window Optuna optimization (internal helper)."""
    import optuna
    from backtester_mcp.engine import backtest

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        params = {}
        for name, (lo, hi) in param_space.items():
            if isinstance(lo, int) and isinstance(hi, int):
                params[name] = trial.suggest_int(name, lo, hi)
            else:
                params[name] = trial.suggest_float(name, float(lo), float(hi))
        signals = strategy_fn(prices, **params)
        result = backtest(prices, signals, **(backtest_kwargs or {}))
        return result.metrics[metric]

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)
    return study.best_params
