# Changelog

## 0.2.0 (2026-12-05)

Closes the limitations listed for 0.1.1. The CLI and MCP tools now default to
more realistic execution, so their numbers differ from 0.1.1; the library
function `backtest()` keeps its 0.1.1 defaults.

### Added

- **Execution timing.** `backtest(..., execution=)` accepts `"close"` (the default,
  as before), `"next_close"` or `"next_open"` (with `open_prices`). The CLI
  (`--execution`) and MCP tools (`execution`) default to `"auto"`: the next bar's
  open when the data has opens, otherwise the next bar's close.
- **Market impact.** Square-root impact `Y * sigma * sqrt(Q / V)` on each trade
  (`impact_coef`, `volume`), with a causal trailing 20-bar volatility and
  participation capped at 100%. The base and conservative scenarios, and the
  "estimated" and "conservative" fill modes, use Y = 1 and Y = 2 when the data has
  volume.
- **Borrow and financing.** Annual `borrow_rate` on short notional and
  `financing_rate` on borrowed cash, accrued per bar (CLI `--borrow-rate`,
  `--financing-rate`; MCP arguments of the same names).
- **Block bootstrap.** `bootstrap_sharpe` defaults to the stationary bootstrap
  (Politis & Romano 1994), with automatic block length (Politis & White 2004;
  Patton, Politis & White 2009) via the new `optimal_block_length`. The estimator
  matches `arch` to machine precision. Under AR(1) returns, 90% CI coverage was 86%
  against 63% for the i.i.d. bootstrap, which is still available as `method="iid"`.
- **PBO over the trials actually run.** `pbo_from_trials()`, CLI `--trial-params
  FILE` and MCP `trial_params` compute CSCV PBO, and a deflated Sharpe using the
  trials' Sharpe dispersion, over the parameter sets you tried. Perturbation PBO is
  only a fallback, and its output is labelled `perturbation_heuristic`.
- **Session trial accounting.** The MCP server records every strategy variant
  evaluated on each dataset (backtest, validate, optimize, compare). The deflated
  Sharpe uses the larger of the reported `n_trials` and that count, and warns when
  the reported value is lower. Once the session holds two or more variants, it also
  uses their recorded Sharpe ratios for the trial variance.
- `optimize()` returns `trial_params` and `trial_sharpes`. Execution and cost
  options pass through `optimize`, `walk_forward`, `perturbation_pbo`,
  `run_execution_scenarios` and `stress_test` via `backtest_kwargs`; per-bar arrays
  are sliced to each window.

### Changed

- Default CLI/MCP execution is next-bar. Use `--execution close` / `execution="close"`
  to reproduce 0.1.1 numbers.
- The bootstrap CI defaults to the stationary block bootstrap and reports `method`
  and `block_length`.

## 0.1.1 (2026-12-05)

A correctness release. v0.1.0's deflated Sharpe ratio was badly miscalibrated, and its
Sharpe-based statistics ignored transaction costs. **Results from v0.1.0's
`validate_strategy`, `validate_robustness` and `backtest --robustness` should be
recomputed.** Thanks to @tolza0 for the detailed report in
[#1](https://github.com/bcosm/backtester-mcp/issues/1).

### Fixed: statistics

- **Deflated Sharpe ratio units.** The tools passed the annualized Sharpe into a
  per-bar standard error, inflating the test statistic by about sqrt(252). About 44-49%
  of zero-edge strategies "passed" at the 5% level. The DSR is now computed from the
  per-bar Sharpe and passes about 5% of noise strategies, as it should.
- **Deflated Sharpe benchmark.** The expected maximum Sharpe of N trials was not
  multiplied by the standard deviation of the trial Sharpe ratios, as Bailey & López
  de Prado (2014) require. The benchmark now scales correctly, using the trials'
  dispersion when `trial_sharpes` is supplied and the null value 1/sqrt(T-1)
  otherwise. The implementation reproduces the paper's worked example (SR0 = 0.1132,
  DSR = 0.9004).
- **Non-normality adjustment.** Skewness and kurtosis were never passed, so the
  higher-moment correction never applied. They are now estimated from the strategy's
  returns.
- **Multiple testing.** The number of trials was hard-coded to 1. `validate_strategy`,
  `validate_robustness` (`n_trials`, `trial_sharpes`) and the CLI (`--n-trials`) now
  accept it. `optimize` reports the deflated Sharpe of its best trial, corrected for
  all trials.
- **Sortino ratio** used the semideviation over losing bars only. It now uses the
  target semideviation over all bars (Sortino & Price, 1994).
- **CAGR** counted points instead of periods (n instead of n - 1).
- **Annualization.** Everything was annualized with 252 periods per year, including
  the bundled hourly datasets (understating their Sharpe by about 5.9x). The CLI and
  MCP tools now infer bars per year from the timestamps, and the library functions
  take a `periods_per_year` argument (default 252).
- **PBO logits** now follow the paper's convention, λ = ln(ω/(1-ω)) with
  ω = rank/(N+1). The PBO values themselves are unchanged. An odd `n_splits` is
  rounded down to even, as CSCV requires.
- **Walk-forward** generated test-window signals from the test slice alone, so
  indicator warm-up left the start of every out-of-sample window flat. Signals now come
  from the full history up to the window's end. A pooled out-of-sample Sharpe is also
  reported.

### Fixed: engine

- **Returns are net of costs.** Bar returns were taken before the rebalance, so
  Sharpe, the bootstrap CI and the DSR ignored fees and slippage; only equity-based
  metrics saw them. Returns are now measured on post-trade equity.
- **Costs scale with traded notional.** Costs were proportional to signal² (a 0.5
  position paid half the fee, a 2x position double), and resizing a position paid a
  full round trip. Rebalances now pay `fees + slippage` on the notional actually
  traded.
- An account wiped out by leverage now stays flat instead of producing non-finite
  returns. NaN or non-positive prices, NaN signals and negative costs raise
  `ValueError`.

### Fixed: MCP server and packaging

- **mcp 2.x.** A fresh `pip install "backtester-mcp[mcp]"` resolved mcp 2.x, which
  removed `mcp.server.fastmcp`, so `serve` failed with a misleading ImportError. The
  server now supports both mcp 1.x (`FastMCP`) and 2.x (`MCPServer`); the dependency is
  `mcp>=1.2,<3`, and CI tests both majors.
- **First tool call hung on Windows.** Loading native extensions (scipy BLAS via
  numba) while the stdio reader thread was blocked deadlocked the server. The server
  now loads them before it starts serving. The test harness used to pre-warm the
  engine itself, which hid this; it now launches the real `serve` entry point.
- Tool errors return the exception message to the agent under both mcp majors (2.x
  otherwise replaces it with a generic message).
- The reported `engine_version` was hard-coded to 0.1.0; it now follows the package
  version.
- `synthetic_kalshi.parquet` held five contracts with overlapping timestamps, which
  `load()` interleaved into a single meaningless series. The contracts are now
  sequential and carry a `contract_id` column; prices are unchanged.

### Changed

- `deflated_sharpe()` returns `dsr` as the probability defined in the paper, plus
  `p_value = 1 - dsr` and `z_score`. **In v0.1.0, `dsr` held the z-score.** Its
  `observed_sharpe` argument must be the per-bar Sharpe; the new
  `deflated_sharpe_from_returns()` computes everything from a return series.
- New helpers: `probabilistic_sharpe()`, `expected_max_sharpe()` and
  `data.infer_periods_per_year()`.
- The run registry location can be set with `BACKTESTER_MCP_HOME`, and the test suite
  no longer writes to `~/.backtester-mcp`.
- The README documents the methodology, the execution assumptions and the known
  limitations. It also drops claims the code did not support: the engine has no
  market-impact model, and the citation for PBO is corrected.

## 0.1.0 (2026-04-12)

Initial release.
