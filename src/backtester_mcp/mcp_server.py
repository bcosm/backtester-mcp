"""MCP server exposing backtesting tools to AI agents."""

import base64
import functools
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from backtester_mcp import __version__


def _strategy_from_code(code: str):
    """Compile strategy code string into a module with generate_signals."""
    import importlib.util
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False)
    tmp.write(code)
    tmp.close()
    try:
        spec = importlib.util.spec_from_file_location("strategy", tmp.name)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        os.unlink(tmp.name)


def _make_response(data: dict, warnings: list = None) -> str:
    out = dict(data)
    if warnings:
        out["warnings"] = warnings
    out["reproducibility"] = {"engine_version": __version__}
    return json.dumps(out, indent=2, default=str)


def _load_prices(data_path: str, periods_per_year: float | None):
    """Load a dataset and resolve the annualization factor for its bar frequency."""
    from backtester_mcp.data import load, to_arrays, infer_periods_per_year

    df = load(data_path)
    arrays = to_arrays(df)
    if "close" not in arrays:
        raise ValueError(f"no close/price column found in {data_path}")
    ppy = float(periods_per_year) if periods_per_year else infer_periods_per_year(df)
    return arrays, ppy


class TrialLog:
    """Strategy variants evaluated on each dataset during this server session.

    Every tool that backtests a variant records it here, so the deflated
    Sharpe can correct for the search the agent actually ran instead of
    relying on a self-reported trial count. A variant is identified by its
    code and parameters; re-running the same variant does not add a trial.
    The log lives in memory and is reset when the server restarts.
    """

    def __init__(self):
        self._log: dict[str, dict[str, float]] = {}

    @staticmethod
    def _dataset_key(data_path: str) -> str:
        p = Path(data_path)
        return str(p.resolve()) if p.exists() else data_path.strip()

    def record(self, data_path: str, code: str, params: dict | None,
               sharpe: float) -> None:
        import hashlib
        variant = hashlib.sha256(
            (code + json.dumps(params or {}, sort_keys=True, default=str)).encode()
        ).hexdigest()
        self._log.setdefault(self._dataset_key(data_path), {})[variant] = float(sharpe)

    def sharpes(self, data_path: str) -> list[float]:
        return list(self._log.get(self._dataset_key(data_path), {}).values())


def _resolve_trials(log: TrialLog, data_path: str, n_trials: int | None,
                    trial_sharpes: list | None, warnings: list):
    """Trial count and trial Sharpes for the deflated Sharpe ratio.

    Uses the larger of the reported ``n_trials`` and the variants this
    session has evaluated on the dataset. Trial Sharpes come from the caller
    if given, else from the session log once it holds two or more variants.
    """
    session = log.sharpes(data_path)
    reported = int(n_trials) if n_trials else 1
    n = max(reported, len(session), 1)
    if n_trials and reported < len(session):
        warnings.append(
            f"n_trials={reported} is below the {len(session)} variants evaluated on "
            f"this dataset in this session; using {len(session)}")
    source = "reported" if reported >= len(session) else "session"
    if trial_sharpes is None and len(session) >= 2:
        trial_sharpes = session
    return n, trial_sharpes, source


def _sharpe_validation(returns: np.ndarray, n_trials: int,
                       trial_sharpes: list | None, ppy: float):
    """Bootstrap CI and deflated Sharpe on the net-of-cost bar returns."""
    from backtester_mcp.robustness import bootstrap_sharpe, deflated_sharpe_from_returns

    bs = bootstrap_sharpe(returns, periods_per_year=ppy)
    dsr = deflated_sharpe_from_returns(
        returns, n_trials=n_trials, trial_sharpes=trial_sharpes,
        periods_per_year=ppy,
    )
    bs_out = {k: bs[k] for k in ("sharpe", "ci_lower", "ci_upper", "ci_includes_zero",
                                 "method", "block_length")}
    dsr_out = {
        "dsr": dsr["dsr"],
        "p_value": dsr["p_value"],
        "z_score": dsr["z_score"],
        "n_trials": dsr["n_strategies"],
        "expected_max_sharpe": dsr["expected_max_sharpe_annualized"],
        "trial_sharpe_variance_source": dsr["trial_sharpe_variance_source"],
        "skew": dsr["skew"],
        "kurtosis": dsr["kurtosis"],
        "n_returns": dsr["n_returns"],
    }
    return bs_out, dsr_out


def _create_server(name: str):
    """Instantiate the MCP server class for whichever mcp SDK major is installed.

    mcp 1.x ships ``mcp.server.fastmcp.FastMCP``; mcp 2.x renamed it to
    ``mcp.server.mcpserver.MCPServer``. The ``tool()`` decorator and
    ``run(transport=...)`` used here are the same in both.
    """
    try:
        import mcp  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "the MCP server needs the 'mcp' package: "
            "pip install 'backtester-mcp[mcp]'"
        ) from exc
    try:
        from mcp.server.fastmcp import FastMCP as server_cls
    except ImportError:
        try:
            from mcp.server.mcpserver import MCPServer as server_cls
        except ImportError as exc:
            from importlib.metadata import version
            raise ImportError(
                f"unsupported mcp version {version('mcp')}: expected "
                "mcp.server.fastmcp (mcp 1.x) or mcp.server.mcpserver (mcp 2.x)"
            ) from exc
    return server_cls(name)


def _tool_error_class():
    try:
        from mcp.server.fastmcp.exceptions import ToolError
    except ImportError:
        from mcp.server.mcpserver.exceptions import ToolError
    return ToolError


def _warm_up() -> None:
    """Load native extensions and JIT-compile the engine before serving.

    On Windows, loading a DLL (scipy's BLAS, pyarrow, numba's compiled code)
    while another thread is blocked reading the stdio pipe can deadlock, so a
    fresh server would hang on its first tool call. Doing all of that before
    the transport starts avoids it and makes the first call fast. Anything
    these imports print goes to stderr so it cannot corrupt the JSON-RPC
    stream on stdout.
    """
    import contextlib
    import io
    import sys

    with contextlib.redirect_stdout(sys.stderr):
        import duckdb
        import pandas as pd
        import scipy.linalg  # noqa: F401
        import scipy.stats  # noqa: F401
        import optuna  # noqa: F401

        from backtester_mcp import data, report, robustness, sensitivity, store  # noqa: F401
        from backtester_mcp.engine import backtest

        buf = io.BytesIO()
        pd.DataFrame({"close": [1.0, 2.0]}).to_parquet(buf)
        pd.read_parquet(io.BytesIO(buf.getvalue()))
        duckdb.connect(":memory:").close()
        backtest(np.array([100.0, 101.0, 99.0]), np.array([0.0, 1.0, -1.0]))


def run_server(transport: str = "stdio"):
    mcp = _create_server("backtester-mcp")
    _warm_up()
    ToolError = _tool_error_class()

    def tool(fn):
        """Register ``fn`` as a tool and report its failures as tool errors.

        Raising the SDK's ToolError gives the agent the exception text on both
        mcp 1.x and 2.x (2.x otherwise replaces unexpected exceptions with a
        generic message) and keeps the server alive.
        """
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except ToolError:
                raise
            except Exception as exc:
                raise ToolError(f"{type(exc).__name__}: {exc}") from exc
        return mcp.tool()(wrapper)

    trials = TrialLog()

    def _run(code: str, data_path: str, params: dict | None,
             periods_per_year: float | None, execution: str,
             borrow_rate: float, financing_rate: float, use_defaults: bool = True):
        """Load data, build the strategy and its backtest settings."""
        from backtester_mcp.engine import execution_kwargs

        arrays, ppy = _load_prices(data_path, periods_per_year)
        mod = _strategy_from_code(code)
        p = params or (getattr(mod, "DEFAULT_PARAMS", {}) if use_defaults else {})
        kw = execution_kwargs(arrays, execution, borrow_rate, financing_rate)
        kw["periods_per_year"] = ppy
        return arrays, ppy, mod, p, kw

    @tool
    def backtest_strategy(strategy_code: str, data_path: str,
                          params: dict = None,
                          fill_mode: str = "flat",
                          periods_per_year: float = None,
                          execution: str = "auto",
                          borrow_rate: float = 0.0,
                          financing_rate: float = 0.0) -> str:
        """Run a backtest and return metrics (all net of every cost).

        fill_mode: "flat" (10 bp fee + 5 bp slippage per side), "estimated"
                   (10 bp fee + half the spread estimated from the data +
                   square-root market impact if the data has volume),
                   "conservative" (double the estimated costs).
        execution: "auto" (next bar's open if the data has opens, else next
                   bar's close), "next_open", "next_close" or "close" (same
                   bar's close, optimistic).
        borrow_rate / financing_rate: annual rates charged on short notional
                   and on borrowed cash (leverage above 100%).
        periods_per_year: bars per year for annualization; inferred from the
                   data's timestamps when omitted (252 if there are none).
        """
        from backtester_mcp.engine import backtest
        from backtester_mcp.sensitivity import cost_scenarios

        arrays, ppy, mod, p, kw = _run(strategy_code, data_path, params,
                                       periods_per_year, execution, borrow_rate,
                                       financing_rate, use_defaults=False)
        prices = arrays["close"]
        signals = mod.generate_signals(prices, **p)

        warnings = []
        if fill_mode in ("estimated", "conservative"):
            scen, _ = cost_scenarios(prices, arrays.get("high"), arrays.get("low"),
                                     arrays.get("volume"), borrow_rate, financing_rate)
            costs = scen["base" if fill_mode == "estimated" else "conservative"]
            run_kw = {**kw, **costs}
        else:
            if fill_mode != "flat":
                warnings.append(f"unknown fill_mode '{fill_mode}', used 'flat'")
            run_kw = kw
        result = backtest(prices, signals, **run_kw)
        trials.record(data_path, strategy_code, p, result.metrics["sharpe"])

        return _make_response({"metrics": result.metrics,
                               "periods_per_year": ppy,
                               "execution": kw["execution"]}, warnings)

    def _validate(strategy_code, data_path, params, n_trials, trial_sharpes,
                  trial_params, periods_per_year, execution, borrow_rate,
                  financing_rate):
        """Shared core of validate_robustness and validate_strategy."""
        from backtester_mcp.engine import backtest
        from backtester_mcp.robustness import pbo_from_trials, perturbation_pbo

        arrays, ppy, mod, p, kw = _run(strategy_code, data_path, params,
                                       periods_per_year, execution, borrow_rate,
                                       financing_rate)
        prices = arrays["close"]
        signals = mod.generate_signals(prices, **p)
        result = backtest(prices, signals, **kw)
        trials.record(data_path, strategy_code, p, result.metrics["sharpe"])

        warnings = []
        pbo_out = None
        if trial_params:
            tp = [dict(t) for t in trial_params]
            if p not in tp:
                tp.append(dict(p))
            search = pbo_from_trials(mod.generate_signals, prices, tp,
                                     selected=tp.index(p), backtest_kwargs=kw)
            for t, sr in zip(tp, search["trial_sharpes"]):
                trials.record(data_path, strategy_code, t, sr)
            pbo_out = {"method": "cscv_over_trial_params", "pbo": search["pbo"],
                       "n_trials": search["n_trials"],
                       "n_combinations": search["n_combinations"]}
            if trial_sharpes is None:
                trial_sharpes = search["trial_sharpes"]
        elif p:
            ppbo = perturbation_pbo(mod.generate_signals, prices, p,
                                    backtest_kwargs=kw)
            pbo_out = {"method": "perturbation_heuristic", **ppbo}

        n, ts, source = _resolve_trials(trials, data_path, n_trials,
                                        trial_sharpes, warnings)
        if trial_params:
            n = max(n, len(trial_params))
        bs, dsr = _sharpe_validation(result.returns[1:], n, ts, ppy)
        dsr["n_trials_source"] = source
        return arrays, ppy, mod, p, kw, signals, result, bs, dsr, pbo_out, warnings

    @tool
    def validate_robustness(strategy_code: str, data_path: str,
                            params: dict = None, n_trials: int = None,
                            trial_sharpes: list[float] = None,
                            trial_params: list[dict] = None,
                            periods_per_year: float = None,
                            execution: str = "auto",
                            borrow_rate: float = 0.0,
                            financing_rate: float = 0.0) -> str:
        """Run block-bootstrap Sharpe CI + deflated Sharpe + PBO.

        All statistics use net-of-cost returns. The deflated Sharpe corrects
        for the larger of n_trials (variants you tried) and the variants this
        server session has already evaluated on this dataset. trial_params:
        the parameter sets you actually tried; when given, PBO is the real
        CSCV PBO over them and their Sharpe dispersion feeds the deflated
        Sharpe. Otherwise PBO is a perturbation heuristic around params.
        trial_sharpes: optional annualized Sharpe ratios of your trials.
        execution / borrow_rate / financing_rate / periods_per_year: as in
        backtest_strategy.
        """
        (_, ppy, _, _, kw, _, result, bs, dsr, pbo_out,
         warnings) = _validate(strategy_code, data_path, params, n_trials,
                               trial_sharpes, trial_params, periods_per_year,
                               execution, borrow_rate, financing_rate)
        out = {
            "bootstrap_sharpe": bs,
            "deflated_sharpe": dsr,
            "metrics": result.metrics,
            "periods_per_year": ppy,
            "execution": kw["execution"],
        }
        if pbo_out is not None:
            out["pbo"] = pbo_out
        return _make_response(out, warnings)

    @tool
    def validate_strategy(strategy_code: str, data_path: str,
                          params: dict = None,
                          param_space: dict = None,
                          n_trials: int = None,
                          trial_sharpes: list[float] = None,
                          trial_params: list[dict] = None,
                          periods_per_year: float = None,
                          execution: str = "auto",
                          borrow_rate: float = 0.0,
                          financing_rate: float = 0.0) -> str:
        """Full validation pipeline: backtest + robustness + PBO + scenarios.

        Returns verdict "pass" only if every check passes. All statistics use
        net-of-cost returns. Trial accounting, trial_params, execution and
        the cost arguments work as in validate_robustness.
        param_space ({"name": [low, high]}) adds walk-forward validation.
        """
        from backtester_mcp.sensitivity import run_execution_scenarios

        (arrays, ppy, mod, p, kw, signals, result, bs, dsr, pbo_out,
         warnings) = _validate(strategy_code, data_path, params, n_trials,
                               trial_sharpes, trial_params, periods_per_year,
                               execution, borrow_rate, financing_rate)
        prices = arrays["close"]
        scenarios = run_execution_scenarios(
            prices, signals, high=arrays.get("high"),
            low=arrays.get("low"), volume=arrays.get("volume"),
            periods_per_year=ppy, backtest_kwargs=kw,
        )

        reasons = []
        if bs["ci_includes_zero"]:
            reasons.append("bootstrap CI includes zero")
        if dsr["p_value"] > 0.05:
            reasons.append(f"DSR p-value={dsr['p_value']:.4f}")
        if scenarios["conservative"]["total_return"] < 0:
            reasons.append("conservative scenario negative return")
        if pbo_out and pbo_out.get("pbo") is not None and pbo_out["pbo"] > 0.5:
            reasons.append(f"PBO={pbo_out['pbo']:.2f}")

        wf_out = None
        if param_space:
            from backtester_mcp.robustness import walk_forward
            space = {k: tuple(v) for k, v in param_space.items()}
            wf_out = walk_forward(mod.generate_signals, prices, space,
                                  n_windows=3, n_trials=20,
                                  periods_per_year=ppy, backtest_kwargs=kw)
            if wf_out["stability_score"] < 0.5:
                reasons.append("walk-forward stability < 50%")

        verdict = "caution" if reasons else "pass"

        return _make_response({
            "verdict": verdict,
            "reasons": reasons,
            "metrics": result.metrics,
            "periods_per_year": ppy,
            "execution": kw["execution"],
            "bootstrap_sharpe": bs,
            "deflated_sharpe": dsr,
            "pbo": pbo_out,
            "walk_forward": wf_out,
            "scenarios": {k: v for k, v in scenarios.items()
                          if k != "fill_summary"},
            "cost_model": scenarios["fill_summary"],
        }, warnings)

    @tool
    def optimize_parameters(strategy_code: str, data_path: str,
                            param_space: dict, n_trials: int = 100,
                            periods_per_year: float = None,
                            execution: str = "auto",
                            borrow_rate: float = 0.0,
                            financing_rate: float = 0.0) -> str:
        """Optimize strategy parameters; return best params, PBO and deflated Sharpe.

        param_space: {"name": [low, high]} (int bounds sample integers).
        PBO is CSCV over all trials; the deflated Sharpe of the best trial is
        corrected for all of them. Every trial is added to this session's
        trial count for the dataset.
        """
        from backtester_mcp.optimize import optimize

        arrays, ppy, mod, _, kw = _run(strategy_code, data_path, None,
                                       periods_per_year, execution, borrow_rate,
                                       financing_rate, use_defaults=False)
        prices = arrays["close"]
        space = {k: tuple(v) for k, v in param_space.items()}
        bt_kw = {k: v for k, v in kw.items() if k != "periods_per_year"}
        result = optimize(mod.generate_signals, prices, space,
                          n_trials=n_trials, periods_per_year=ppy,
                          backtest_kwargs=bt_kw)
        for t, sr in zip(result["trial_params"], result["trial_sharpes"]):
            trials.record(data_path, strategy_code, t, sr)

        out = {k: v for k, v in result.items()
               if k not in ("logits", "trial_params", "trial_sharpes")}
        out["periods_per_year"] = ppy
        out["execution"] = kw["execution"]
        return _make_response(out)

    @tool
    def compare_strategies(strategies: list[dict],
                           execution: str = "auto") -> str:
        """Compare multiple strategies. Each dict: {code, data_path, params}.

        Every strategy compared counts as a trial on its dataset for later
        validate_* calls in this session.
        """
        from backtester_mcp.engine import backtest

        results = []
        for i, s in enumerate(strategies):
            arrays, ppy, mod, p, kw = _run(s["code"], s["data_path"], s.get("params"),
                                           s.get("periods_per_year"), execution,
                                           0.0, 0.0, use_defaults=False)
            prices = arrays["close"]
            signals = mod.generate_signals(prices, **p)
            r = backtest(prices, signals, **kw)
            trials.record(s["data_path"], s["code"], p, r.metrics["sharpe"])
            results.append({"strategy_index": i, "metrics": r.metrics})

        results.sort(key=lambda x: x["metrics"]["sharpe"], reverse=True)
        return _make_response({"strategies": results})

    @tool
    def register_dataset(file_path: str = None, name: str = None,
                         csv_text: str = None, base64_data: str = None) -> str:
        """Register a dataset from file path, inline CSV, or base64."""
        from backtester_mcp.data import load
        from backtester_mcp.store import register_dataset as _register

        if csv_text:
            tmp = tempfile.NamedTemporaryFile(
                mode="w", suffix=".csv", delete=False)
            tmp.write(csv_text)
            tmp.close()
            path = tmp.name
        elif base64_data:
            raw = base64.b64decode(base64_data)
            tmp = tempfile.NamedTemporaryFile(suffix=".parquet", delete=False)
            tmp.write(raw)
            tmp.close()
            path = tmp.name
        elif file_path:
            path = str(Path(file_path).resolve())
            if not Path(path).exists():
                return json.dumps({"error": f"file not found: {file_path}"})
        else:
            return json.dumps({"error": "provide file_path, csv_text, or base64_data"})

        df = load(path)
        date_range = None
        if hasattr(df.index, "min"):
            try:
                date_range = (str(df.index.min()), str(df.index.max()))
            except Exception:
                pass

        label = name or Path(path).stem
        dataset_id = _register(
            name=label, path=path, row_count=len(df),
            columns=list(df.columns), date_range=date_range,
        )
        return _make_response({
            "dataset_id": dataset_id,
            "name": label,
            "rows": len(df),
            "columns": list(df.columns),
        })

    @tool
    def profile_dataset(dataset_id: str) -> str:
        """Return detailed statistics for a registered dataset."""
        from backtester_mcp.store import profile_dataset as _profile
        return _make_response(_profile(dataset_id))

    @tool
    def save_run(strategy_name: str, metrics: dict,
                 strategy_code: str = "", params: dict = None,
                 dataset_id: str = "", validation: dict = None) -> str:
        """Persist backtest results and return run ID."""
        from backtester_mcp.store import save_run as _save
        run_id = _save(
            strategy_name=strategy_name,
            strategy_code=strategy_code,
            params=params,
            dataset_id=dataset_id,
            metrics=metrics,
            validation=validation,
        )
        return _make_response({"run_id": run_id})

    @tool
    def list_runs(dataset_id: str = None, strategy_name: str = None,
                  limit: int = 50) -> str:
        """List recent runs, filterable by dataset or strategy."""
        from backtester_mcp.store import list_runs as _list
        runs = _list(dataset_id=dataset_id, strategy_name=strategy_name,
                     limit=limit)
        return _make_response({"runs": runs})

    @tool
    def load_run(run_id: str) -> str:
        """Retrieve full results for a run ID."""
        from backtester_mcp.store import get_run
        run = get_run(run_id)
        if not run:
            return json.dumps({"error": f"run not found: {run_id}"})
        return _make_response(run)

    @tool
    def compare_runs(run_ids: list[str]) -> str:
        """Compare metrics across multiple run IDs."""
        from backtester_mcp.store import compare_runs as _compare
        runs = _compare(run_ids)
        return _make_response({"runs": runs})

    @tool
    def generate_report(run_id: str = None, metrics: dict = None,
                        equity_curve: list = None, returns: list = None,
                        output_path: str = "report.html") -> str:
        """Generate HTML report from run data or inline results."""
        from backtester_mcp.report import generate_report as _gen
        from backtester_mcp.report import save_report

        if run_id:
            from backtester_mcp.store import get_run
            run = get_run(run_id)
            if not run:
                return json.dumps({"error": f"run not found: {run_id}"})
            m = run["metrics"]
            # saved runs keep metrics only, so the report has no charts
            html = _gen(
                equity=np.array([]),
                returns=np.array([]),
                metrics=m,
                manifest=run.get("manifest"),
            )
        else:
            eq = np.array(equity_curve or [100000])
            ret = np.array(returns or [0.0])
            html = _gen(equity=eq, returns=ret, metrics=metrics or {})

        save_report(html, output_path)
        return _make_response({"report_path": output_path})

    @tool
    def strategy_template(strategy_type: str = "momentum") -> str:
        """Return a parameterized strategy code template."""
        templates = {
            "momentum": '''import numpy as np

DEFAULT_PARAMS = {"fast_period": 10, "slow_period": 50}

def generate_signals(prices, fast_period=10, slow_period=50):
    n = len(prices)
    signals = np.zeros(n)
    for i in range(slow_period, n):
        fast_ma = np.mean(prices[i - fast_period:i])
        slow_ma = np.mean(prices[i - slow_period:i])
        signals[i] = 1.0 if fast_ma > slow_ma else -1.0
    return signals
''',
            "mean_reversion": '''import numpy as np

DEFAULT_PARAMS = {"lookback": 20, "num_std": 2.0}

def generate_signals(prices, lookback=20, num_std=2.0):
    n = len(prices)
    signals = np.zeros(n)
    for i in range(lookback, n):
        window = prices[i - lookback:i]
        mean = np.mean(window)
        std = np.std(window)
        if prices[i] < mean - num_std * std:
            signals[i] = 1.0
        elif prices[i] > mean + num_std * std:
            signals[i] = -1.0
    return signals
''',
            "prediction_market": '''import numpy as np

DEFAULT_PARAMS = {"lookback": 30, "threshold": 0.05}

def generate_signals(prices, lookback=30, threshold=0.05):
    n = len(prices)
    signals = np.zeros(n)
    for i in range(lookback, n):
        fair = np.mean(prices[i - lookback:i])
        if prices[i] < fair - threshold:
            signals[i] = 1.0
        elif prices[i] > fair + threshold:
            signals[i] = -1.0
    return signals
''',
            "custom": '''import numpy as np

DEFAULT_PARAMS = {}

def generate_signals(prices, **params):
    """Custom strategy template. Replace this logic with your own."""
    n = len(prices)
    signals = np.zeros(n)
    # your signal logic here
    return signals
''',
        }
        code = templates.get(strategy_type, templates["custom"])
        return _make_response({"strategy_type": strategy_type, "code": code})

    mcp.run(transport=transport)
