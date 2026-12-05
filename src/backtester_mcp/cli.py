"""CLI entry point."""

import argparse
import importlib.util
import sys
import json
from pathlib import Path

import numpy as np

from backtester_mcp.data import load, to_arrays, infer_periods_per_year
from backtester_mcp.engine import backtest, execution_kwargs
from backtester_mcp.manifest import create_manifest, save_manifest


def _load_strategy(path: str):
    """Dynamically load a strategy module from a .py file."""
    spec = importlib.util.spec_from_file_location("strategy", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _parse_param_range(s: str) -> tuple[str, int | float, int | float]:
    """Parse 'name:low:high' into (name, low, high)."""
    parts = s.split(":")
    if len(parts) != 3:
        raise ValueError(f"param format must be name:low:high, got '{s}'")
    name = parts[0]
    lo, hi = parts[1], parts[2]
    if "." in lo or "." in hi:
        return name, float(lo), float(hi)
    return name, int(lo), int(hi)


def _parse_set_param(s: str) -> tuple[str, int | float | str]:
    """Parse 'key=value' into (key, typed_value)."""
    if "=" not in s:
        raise ValueError(f"--set format must be key=value, got '{s}'")
    key, val = s.split("=", 1)
    try:
        return key, int(val)
    except ValueError:
        pass
    try:
        return key, float(val)
    except ValueError:
        return key, val


def _print_metrics(metrics: dict):
    for k, v in metrics.items():
        if k == "max_drawdown":
            print(f"  {k:.<25} {v:.2%}")
        elif k in ("total_return", "cagr", "volatility", "win_rate"):
            print(f"  {k:.<25} {v:.2%}")
        elif k == "max_drawdown_duration":
            print(f"  {k:.<25} {v} bars")
        elif isinstance(v, float):
            print(f"  {k:.<25} {v:.4f}")
        else:
            print(f"  {k:.<25} {v}")


def _print_scenario_table(scenarios: dict):
    """Print a comparison table of execution scenario metrics."""
    keys = ["sharpe", "total_return", "max_drawdown", "cagr"]
    header = f"  {'metric':.<20} {'optimistic':>12} {'base':>12} {'conservative':>12}"
    print(header)
    print(f"  {'-'*56}")
    for k in keys:
        row = f"  {k:.<20}"
        for mode in ("optimistic", "base", "conservative"):
            v = scenarios[mode].get(k, 0)
            if k in ("total_return", "max_drawdown", "cagr"):
                row += f" {v:>11.2%}"
            else:
                row += f" {v:>11.4f}"
        print(row)


def _resolve_ppy(args, df) -> float:
    ppy = getattr(args, "periods_per_year", None)
    return float(ppy) if ppy else infer_periods_per_year(df)


def _wf_param_space(default_params: dict) -> dict:
    """Search range for walk-forward: half to double each default."""
    param_space = {}
    for k, v in default_params.items():
        if isinstance(v, bool):
            continue
        if isinstance(v, int):
            param_space[k] = (max(1, v // 2), v * 2)
        elif isinstance(v, float):
            param_space[k] = (v * 0.5, v * 2.0)
    return param_space


def cmd_backtest(args):
    df = load(args.data)
    arrays = to_arrays(df)
    prices = arrays.get("close")
    if prices is None:
        print("error: no close/price column found in data", file=sys.stderr)
        sys.exit(1)
    ppy = _resolve_ppy(args, df)

    mod = _load_strategy(args.strategy)
    params = dict(getattr(mod, "DEFAULT_PARAMS", {}))

    # apply --set overrides
    for s in (args.set or []):
        key, val = _parse_set_param(s)
        params[key] = val

    # apply --params-json overrides
    if args.params_json:
        params.update(json.loads(args.params_json))

    exec_kw = execution_kwargs(arrays, args.execution, args.borrow_rate,
                               args.financing_rate)
    kw = {**exec_kw, "periods_per_year": ppy}
    signals = mod.generate_signals(prices, **params)
    result = backtest(prices, signals, **kw)

    print(f"\n{'='*40}")
    print(f"  Strategy: {Path(args.strategy).stem}")
    print(f"  Data: {args.data} ({len(prices)} bars, {ppy:g} bars/year)")
    print(f"  Execution: {exec_kw['execution']}; metrics are net of all costs")
    print(f"{'='*40}")
    _print_metrics(result.metrics)

    if args.realistic_fills:
        from backtester_mcp.sensitivity import cost_scenarios
        scen, fm = cost_scenarios(prices, arrays.get("high"), arrays.get("low"),
                                  arrays.get("volume"), args.borrow_rate,
                                  args.financing_rate)
        print(f"\n  Fill model: {fm.method_used}")
        print(f"  Estimated spread: {fm.spread:.6f}")
        print(f"  Market impact coefficient: {scen['base'].get('impact_coef', 0):g}")
        fill_result = backtest(prices, signals, **{**kw, **scen["base"]})
        print(f"\n  With estimated fills:")
        _print_metrics(fill_result.metrics)

    if args.execution_scenarios:
        from backtester_mcp.sensitivity import run_execution_scenarios
        scenarios = run_execution_scenarios(
            prices, signals, high=arrays.get("high"),
            low=arrays.get("low"), volume=arrays.get("volume"),
            periods_per_year=ppy, backtest_kwargs=exec_kw,
        )
        print(f"\n  Execution Scenarios:")
        _print_scenario_table(scenarios)
        print(f"  Spread method: {scenarios['fill_summary']['method_used']}")

    robustness_out = {}
    if args.robustness:
        from backtester_mcp.robustness import (
            bootstrap_sharpe, deflated_sharpe_from_returns, pbo_from_trials,
            perturbation_pbo,
        )
        bs = bootstrap_sharpe(result.returns[1:], periods_per_year=ppy)
        robustness_out["bootstrap"] = bs
        print(f"\n  Bootstrap Sharpe 95% CI: [{bs['ci_lower']:.4f}, {bs['ci_upper']:.4f}]"
              f"  (stationary bootstrap, mean block {bs['block_length']:g} bars)")
        if bs["ci_includes_zero"]:
            print("  ** CI includes zero: edge may not be statistically significant")

        search = None
        n_trials, trial_sharpes = args.n_trials, None
        if args.trial_params:
            with open(args.trial_params) as f:
                tp = [dict(t) for t in json.load(f)]
            if params not in tp:
                tp.append(dict(params))
            search = pbo_from_trials(mod.generate_signals, prices, tp,
                                     selected=tp.index(params), backtest_kwargs=kw)
            n_trials = max(n_trials, search["n_trials"])
            trial_sharpes = search["trial_sharpes"]
        dsr = deflated_sharpe_from_returns(
            result.returns[1:], n_trials=n_trials, trial_sharpes=trial_sharpes,
            periods_per_year=ppy,
        )
        robustness_out["deflated_sharpe"] = dsr
        print(f"  Deflated Sharpe ({dsr['n_strategies']} trial(s)): "
              f"DSR={dsr['dsr']:.4f}  p-value={dsr['p_value']:.4f}  "
              f"benchmark Sharpe={dsr['expected_max_sharpe_annualized']:.4f}")
        if n_trials == 1:
            print("  (no multiple-testing correction: pass --n-trials N or "
                  "--trial-params FILE for the variants you tried)")

        if search is not None:
            robustness_out["pbo"] = {"method": "cscv_over_trial_params", **search}
            print(f"  PBO (CSCV over {search['n_trials']} trial parameter sets): "
                  f"{search['pbo']:.4f}")
            if search["pbo"] > 0.5:
                print("  ** High PBO: the selection process is likely overfit")
        elif params:
            ppbo = perturbation_pbo(mod.generate_signals, prices, params,
                                    backtest_kwargs=kw)
            robustness_out["pbo"] = {"method": "perturbation_heuristic", **ppbo}
            if ppbo.get("pbo") is not None:
                print(f"  PBO (param perturbation heuristic): {ppbo['pbo']:.4f}")
                if ppbo["pbo"] > 0.5:
                    print("  ** High PBO — parameterization may be overfit")
            elif "warning" in ppbo:
                print(f"  PBO: skipped ({ppbo['warning']})")

    if args.walk_forward:
        from backtester_mcp.robustness import walk_forward
        # need param_space for walk-forward — derive from DEFAULT_PARAMS
        default_params = getattr(mod, "DEFAULT_PARAMS", {})
        if default_params:
            wf = walk_forward(mod.generate_signals, prices,
                              _wf_param_space(default_params),
                              n_windows=3, n_trials=20, periods_per_year=ppy,
                              backtest_kwargs=exec_kw)
            robustness_out["walk_forward"] = wf
            print(f"\n  Walk-Forward ({len(wf['windows'])} windows):")
            print(f"  Mean OOS Sharpe: {wf['aggregate_oos_sharpe']:.4f}  "
                  f"Pooled OOS Sharpe: {wf['pooled_oos_sharpe']:.4f}")
            print(f"  Stability: {wf['stability_score']:.0%}")
            for i, w in enumerate(wf["windows"]):
                oos = w["oos_metrics"]
                print(f"    Window {i+1}: Sharpe={oos['sharpe']:.4f}  "
                      f"Return={oos['total_return']:.2%}")
        else:
            print("\n  Walk-forward: skipped (no DEFAULT_PARAMS to optimize)")

    # generate manifest
    date_range = None
    if hasattr(df.index, 'min'):
        try:
            date_range = (str(df.index.min().date()), str(df.index.max().date()))
        except Exception:
            pass

    manifest = create_manifest(
        strategy_name=Path(args.strategy).stem,
        params=params,
        data_path=args.data,
        data_rows=len(prices),
        date_range=date_range,
        metrics=result.metrics,
    )

    if args.manifest:
        save_manifest(manifest, args.manifest)
        print(f"\n  Manifest saved to {args.manifest}")

    if args.save_run:
        from backtester_mcp.store import save_run
        run_id = save_run(
            strategy_name=Path(args.strategy).stem,
            params=params,
            metrics=result.metrics,
            manifest=manifest,
        )
        print(f"\n  Run saved: {run_id}")

    args._ppy = ppy
    args._exec_kw = exec_kw
    args._robustness_out = robustness_out
    return result, manifest


def cmd_optimize(args):
    df = load(args.data)
    arrays = to_arrays(df)
    prices = arrays.get("close")
    if prices is None:
        print("error: no close/price column found", file=sys.stderr)
        sys.exit(1)

    ppy = _resolve_ppy(args, df)
    exec_kw = execution_kwargs(arrays, args.execution, args.borrow_rate,
                               args.financing_rate)
    mod = _load_strategy(args.strategy)
    param_space = {}
    for p in args.param:
        name, lo, hi = _parse_param_range(p)
        param_space[name] = (lo, hi)

    from backtester_mcp.optimize import optimize
    result = optimize(
        strategy_fn=mod.generate_signals,
        prices=prices,
        param_space=param_space,
        n_trials=args.trials,
        periods_per_year=ppy,
        backtest_kwargs=exec_kw,
    )

    print(f"\n  Best params: {result['best_params']}")
    print(f"  Best {result['metric_name']}: {result['best_metric']:.4f}")
    if "pbo" in result and result["pbo"] is not None:
        print(f"  PBO score: {result['pbo']:.4f}")
        if result["pbo"] > 0.5:
            print("  ** High PBO — optimized parameters likely overfit")
    dsr = result.get("deflated_sharpe")
    if dsr:
        print(f"  Deflated Sharpe of best trial ({dsr['n_strategies']} trials): "
              f"DSR={dsr['dsr']:.4f}  p-value={dsr['p_value']:.4f}")

    if args.save_run:
        from backtester_mcp.store import save_run
        run_id = save_run(
            strategy_name=Path(args.strategy).stem,
            params=result["best_params"],
            metrics={"best_" + result["metric_name"]: result["best_metric"]},
        )
        print(f"  Run saved: {run_id}")


def cmd_report(args):
    result, manifest = cmd_backtest(args)

    from backtester_mcp.report import generate_report, save_report

    ppy = args._ppy
    extra = args._robustness_out
    pbo_result = extra.get("pbo")
    scenarios = None

    if args.execution_scenarios:
        from backtester_mcp.sensitivity import run_execution_scenarios
        df = load(args.data)
        arrays = to_arrays(df)
        prices = arrays["close"]
        mod = _load_strategy(args.strategy)
        params = getattr(mod, "DEFAULT_PARAMS", {})
        signals = mod.generate_signals(prices, **params)
        scenarios = run_execution_scenarios(
            prices, signals, high=arrays.get("high"),
            low=arrays.get("low"), volume=arrays.get("volume"),
            periods_per_year=ppy, backtest_kwargs=args._exec_kw,
        )

    html = generate_report(
        equity=result.equity_curve,
        returns=result.returns[1:],
        metrics=result.metrics,
        manifest=manifest,
        pbo_result=pbo_result,
        bootstrap_result=extra.get("bootstrap"),
        walk_forward_result=extra.get("walk_forward"),
        scenarios=scenarios,
        periods_per_year=ppy,
        deflated_sharpe_result=extra.get("deflated_sharpe"),
    )

    out = args.output or "report.html"
    save_report(html, out)
    print(f"\n  Report saved to {out}")


def cmd_serve(args):
    from backtester_mcp.mcp_server import run_server
    run_server(transport=args.transport)


def cmd_list_runs(args):
    from backtester_mcp.store import list_runs
    runs = list_runs(limit=args.limit if hasattr(args, "limit") else 20)
    if not runs:
        print("  No saved runs.")
        return
    print(f"\n  {'ID':36}  {'Strategy':15}  {'Date':25}  {'Sharpe':>8}")
    print(f"  {'-'*86}")
    for r in runs:
        s = r["metrics"].get("sharpe", "—")
        sharpe_str = f"{s:.4f}" if isinstance(s, float) else str(s)
        print(f"  {r['id']:36}  {r['strategy_name']:15}  "
              f"{r['created_at'][:19]:25}  {sharpe_str:>8}")


def cmd_show_run(args):
    from backtester_mcp.store import get_run
    run = get_run(args.run_id)
    if not run:
        print(f"  Run not found: {args.run_id}", file=sys.stderr)
        sys.exit(1)
    print(json.dumps(run, indent=2, default=str))


def cmd_compare_runs(args):
    from backtester_mcp.store import compare_runs
    runs = compare_runs(args.run_ids)
    if not runs:
        print("  No matching runs.")
        return

    keys = ["sharpe", "total_return", "max_drawdown", "cagr"]
    header = f"  {'metric':.<20}"
    for r in runs:
        label = r["strategy_name"][:12]
        header += f" {label:>12}"
    print(header)
    print(f"  {'-' * (20 + 13 * len(runs))}")
    for k in keys:
        row = f"  {k:.<20}"
        for r in runs:
            v = r["metrics"].get(k, 0)
            if k in ("total_return", "max_drawdown", "cagr"):
                row += f" {v:>11.2%}"
            else:
                row += f" {v:>11.4f}"
        print(row)


def _add_stats_args(p):
    p.add_argument("--n-trials", type=int, default=1,
                   help="number of strategy variants tried; the deflated "
                        "Sharpe corrects for this many trials (default 1)")
    p.add_argument("--periods-per-year", type=float, default=None,
                   help="bars per year for annualization (default: inferred "
                        "from timestamps, else 252)")
    p.add_argument("--trial-params", default=None, metavar="FILE",
                   help="JSON list of the parameter sets you tried; enables "
                        "CSCV PBO over them and sets the DSR trial count")
    _add_execution_args(p)


def _add_execution_args(p):
    p.add_argument("--execution", default="auto",
                   choices=["auto", "next_open", "next_close", "close"],
                   help="when signals trade: auto = next bar's open if the data "
                        "has opens, else next bar's close (default); close = the "
                        "signal bar's own close (optimistic)")
    p.add_argument("--borrow-rate", type=float, default=0.0,
                   help="annual borrow fee on short notional (e.g. 0.01)")
    p.add_argument("--financing-rate", type=float, default=0.0,
                   help="annual rate on borrowed cash for >100%% long exposure")


def main():
    parser = argparse.ArgumentParser(
        prog="backtester-mcp",
        description="Local-first backtesting engine with overfitting detection",
    )
    sub = parser.add_subparsers(dest="command")

    # backtest
    bt = sub.add_parser("backtest", help="run a backtest")
    bt.add_argument("--strategy", "-s", required=True)
    bt.add_argument("--data", "-d", required=True)
    bt.add_argument("--robustness", action="store_true",
                     help="bootstrap Sharpe CI + DSR + PBO")
    bt.add_argument("--realistic-fills", action="store_true",
                     help="use estimated fills from data")
    bt.add_argument("--execution-scenarios", action="store_true",
                     help="run optimistic/base/conservative comparison")
    bt.add_argument("--walk-forward", action="store_true",
                     help="run walk-forward validation")
    bt.add_argument("--set", action="append",
                     help="override param: key=value (repeatable)")
    bt.add_argument("--params-json",
                     help="JSON blob of param overrides")
    bt.add_argument("--save-run", action="store_true",
                     help="persist results to local store")
    bt.add_argument("--manifest", "-m", help="save manifest to this path")
    _add_stats_args(bt)

    # optimize
    opt = sub.add_parser("optimize", help="optimize strategy parameters")
    opt.add_argument("--strategy", "-s", required=True)
    opt.add_argument("--data", "-d", required=True)
    opt.add_argument("--param", "-p", action="append", required=True,
                     help="param:low:high (e.g. fast_period:5:50)")
    opt.add_argument("--trials", "-n", type=int, default=100)
    opt.add_argument("--save-run", action="store_true")
    opt.add_argument("--periods-per-year", type=float, default=None,
                     help="bars per year for annualization (default: inferred "
                          "from timestamps, else 252)")
    _add_execution_args(opt)

    # report
    rpt = sub.add_parser("report", help="generate HTML report")
    rpt.add_argument("--strategy", "-s", required=True)
    rpt.add_argument("--data", "-d", required=True)
    rpt.add_argument("--robustness", action="store_true",
                      help="include robustness analysis in report")
    rpt.add_argument("--walk-forward", action="store_true",
                      help="include walk-forward results")
    rpt.add_argument("--execution-scenarios", action="store_true",
                      help="include execution scenarios")
    rpt.add_argument("--realistic-fills", action="store_true")
    rpt.add_argument("--output", "-o", default="report.html")
    rpt.add_argument("--manifest", "-m")
    rpt.add_argument("--set", action="append")
    rpt.add_argument("--params-json", default=None)
    rpt.add_argument("--save-run", action="store_true")
    _add_stats_args(rpt)

    # serve
    srv = sub.add_parser("serve", help="start MCP server")
    srv.add_argument("--transport", default="stdio", choices=["stdio"])

    # list-runs
    lr = sub.add_parser("list-runs", help="list saved runs")
    lr.add_argument("--limit", type=int, default=20)

    # show-run
    sr = sub.add_parser("show-run", help="show details of a saved run")
    sr.add_argument("run_id")

    # compare-runs
    cr = sub.add_parser("compare-runs", help="compare metrics across runs")
    cr.add_argument("run_ids", nargs="+")

    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        sys.exit(1)

    dispatch = {
        "backtest": cmd_backtest,
        "optimize": cmd_optimize,
        "report": cmd_report,
        "serve": cmd_serve,
        "list-runs": cmd_list_runs,
        "show-run": cmd_show_run,
        "compare-runs": cmd_compare_runs,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
