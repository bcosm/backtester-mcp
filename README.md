# backtester-mcp

Local-first backtesting engine with built-in overfitting detection. Asset-class agnostic. MCP-native.

![License](https://img.shields.io/badge/license-Apache%202.0-blue)
![Python](https://img.shields.io/badge/python-3.10%2B-green)
![Tests](https://github.com/bcosm/backtester-mcp/actions/workflows/test.yml/badge.svg)

## Why this exists

I'm a current student and incoming quant trading intern, and throughout past projects I've kept running into the limits of existing backtesting systems. In particular, existing tools make it possible to run backtests, but difficult to tell whether the results are real or due to something like overfitting. 

As a human with intuition, I was usually able to work around this and verify the results myself, but the same isn't true for AI agents tasked with trading. So, I decided to build a tool that can be used by any agent to quickly and reliably validate strategies before switching to real money.

## The Problem

If you're a solo quant or an AI agent iterating on strategies, the existing tooling assumes you want a full platform. Installing the engines is a project in itself (Docker images, compiled runtimes, asset-model scaffolding), and the specific thing you most need while iterating, a fast answer to "is this strategy actually overfit or did I just get lucky," isn't something they ship out of the box.

backtester-mcp is the opposite trade-off: `pip install`, any numpy price array works, and the statistical robustness toolkit (PBO, deflated Sharpe, bootstrap CI, walk-forward) is the core feature, not an add-on. A native MCP server means AI agents can call the validation pipeline directly.

## Quick Start

```bash
pip install backtester-mcp            # library + CLI
pip install "backtester-mcp[mcp]"     # plus the MCP server (mcp 1.x or 2.x)
```

Runs on synthetic data out of the box, no datasets to download:

```python
import numpy as np
from backtester_mcp import backtest

# synthetic price series, reproducible
rng = np.random.default_rng(0)
prices = np.cumprod(1 + rng.normal(0, 0.01, 2000))

# moving average crossover signal
fast = np.convolve(prices, np.ones(10) / 10, mode="full")[:len(prices)]
slow = np.convolve(prices, np.ones(50) / 50, mode="full")[:len(prices)]
signals = np.where(fast > slow, 1.0, -1.0)
signals[:50] = 0

result = backtest(prices, signals)
print(result.metrics)
```

To run against a real dataset, clone the repo (`git clone https://github.com/bcosm/backtester-mcp`) and point `load()` at anything in `datasets/` or your own CSV/Parquet file.

## Key Features

| Feature | Full platforms (Zipline, Lean, etc.) | backtester-mcp |
|---|---|---|
| Setup | Often Docker, conda, or platform-specific install | `pip install` |
| Data model | Structured data bundles or asset-class specific | Any numpy price series |
| Overfitting detection | Walk-forward at most | PBO + Bootstrap Sharpe + DSR + Walk-Forward |
| Execution costs | Per-asset configuration | Spread estimated from the data, 3 cost scenarios |
| AI agent interface | REST API or none | Native MCP server (13 tools) |
| Run persistence | Platform-specific | Local DuckDB registry |

## Validation Pipeline

backtester-mcp runs a validation pipeline that tells you whether to trust a strategy. Every statistic is computed on returns net of fees and slippage.

1. **Backtest** with proportional fees and slippage
2. **Bootstrap Sharpe CI**: is the Sharpe distinguishable from zero?
3. **Deflated Sharpe**: does it survive non-normal returns and the number of strategies you tried?
4. **PBO (perturbation)**: do nearby parameters work as well, or did you get lucky?
5. **Walk-forward validation**: does the strategy hold up out of sample?
6. **Execution scenarios**: optimistic, base, and conservative cost assumptions

```bash
backtester-mcp backtest -s strategies/momentum.py -d datasets/spy_daily.parquet \
  --robustness --execution-scenarios --walk-forward --n-trials 20
```

`--n-trials` (MCP: `n_trials`) is the number of strategy variants you tried before this one. The deflated Sharpe can only correct for the trials it is told about. Leaving it at 1 means no multiple-testing correction at all.

The methods, their assumptions and their limits are described under [Statistical methodology](#statistical-methodology).

## CLI Usage

```bash
# Basic backtest
backtester-mcp backtest -s strategies/momentum.py -d datasets/spy_daily.parquet

# Full validation: robustness + execution scenarios
backtester-mcp backtest -s strategies/momentum.py -d datasets/spy_daily.parquet \
  --robustness --execution-scenarios

# Override strategy parameters
backtester-mcp backtest -s strategies/momentum.py -d datasets/spy_daily.parquet \
  --set fast_period=20 --set slow_period=100

# Estimated fills from market data
backtester-mcp backtest -s strategies/momentum.py -d datasets/spy_daily.parquet \
  --realistic-fills

# Optimize with Bayesian search; reports PBO and the deflated Sharpe of the best trial
backtester-mcp optimize -s strategies/momentum.py -d datasets/spy_daily.parquet \
  -p fast_period:5:50 -p slow_period:20:200

# Generate HTML validation report
backtester-mcp report -s strategies/momentum.py -d datasets/spy_daily.parquet \
  --robustness --execution-scenarios -o report.html

# Persist and compare runs
backtester-mcp backtest -s strategies/momentum.py -d datasets/spy_daily.parquet --save-run
backtester-mcp list-runs
backtester-mcp show-run <run-id>
backtester-mcp compare-runs <run-id-1> <run-id-2>
```

## MCP Server

backtester-mcp exposes 13 tools via the Model Context Protocol for AI agents. It runs on both the 1.x (`FastMCP`) and 2.x (`MCPServer`) releases of the `mcp` SDK; install it with `pip install "backtester-mcp[mcp]"`.

```json
{
  "mcpServers": {
    "backtester-mcp": {
      "command": "backtester-mcp",
      "args": ["serve", "--transport", "stdio"]
    }
  }
}
```

If your MCP client (e.g. Claude Desktop) can't find the `backtester-mcp` binary because the venv isn't on its PATH, use the Python-module form instead:

```json
{
  "mcpServers": {
    "backtester-mcp": {
      "command": "/absolute/path/to/.venv/bin/python",
      "args": ["-m", "backtester_mcp", "serve", "--transport", "stdio"]
    }
  }
}
```

**Available tools:**

| Tool | Purpose |
|---|---|
| `backtest_strategy` | Run a backtest (flat, estimated, or conservative fills) |
| `validate_strategy` | Full validation pipeline with pass/caution verdict (accepts `n_trials`, `trial_sharpes`) |
| `validate_robustness` | Bootstrap Sharpe CI + DSR + PBO (accepts `n_trials`, `trial_sharpes`) |
| `optimize_parameters` | Bayesian parameter search with PBO and deflated Sharpe of the best trial |
| `compare_strategies` | Compare multiple strategies side by side |
| `register_dataset` | Register data from file path, CSV, or base64 |
| `profile_dataset` | Detailed dataset statistics and quality check |
| `save_run` | Persist results to local DuckDB store |
| `list_runs` | List recent runs, filterable by dataset/strategy |
| `load_run` | Retrieve full results for a run |
| `compare_runs` | Compare metrics across saved runs |
| `generate_report` | Create HTML validation report |
| `strategy_template` | Get a parameterized strategy code template |

The `validate_strategy` tool runs the full pipeline in one call and returns a structured verdict. Actual output (abridged) for the `momentum` template on the bundled SPY data, after telling it 20 variants were tried:

```json
{
  "verdict": "caution",
  "reasons": ["bootstrap CI includes zero", "DSR p-value=0.9258",
              "conservative scenario negative return", "PBO=0.84"],
  "metrics": {"sharpe": 0.1376, "...": "..."},
  "periods_per_year": 252.0,
  "bootstrap_sharpe": {"sharpe": 0.1376, "ci_lower": -0.4543, "ci_upper": 0.7291,
                       "ci_includes_zero": true},
  "deflated_sharpe": {"dsr": 0.0742, "p_value": 0.9258, "z_score": -1.4455, "n_trials": 20,
                      "expected_max_sharpe": 0.574, "skew": 0.1128, "kurtosis": 10.5815,
                      "n_returns": 2764},
  "pbo": {"pbo": 0.8373, "...": "..."},
  "scenarios": {"optimistic": {}, "base": {}, "conservative": {}}
}
```

## Performance

Benchmarks on a 2024 thin-and-light laptop CPU (Intel Core Ultra 7 256V, Lunar Lake generation; performance is in the same ballpark as an Apple M3 MacBook Air or Ryzen 7 7840U for single-threaded NumPy/Numba workloads). Python 3.13, numba 0.65, min of 5 runs after JIT warmup:

| Bars | Time |
|---|---|
| 1,000 | ~0.1 ms |
| 10,000 | ~0.6 ms |
| 100,000 | ~8.5 ms |
| 500,000 | ~56 ms |

The first call in a process pays for numba JIT compilation (roughly 1 to 3 seconds depending on the function). Subsequent calls hit numba's on-disk cache and run at the numbers above.

## Statistical methodology

**Returns and costs.** `signals[i]` is a target exposure (1 = fully long, -1 = fully short, 0.5 = half long), held from the close of bar `i` to the close of bar `i + 1`. Orders fill at the close of the bar that produced the signal ("trade on close"). A signal built from `prices[: i + 1]` therefore has no look-ahead, but the fill is optimistic; lag your signals by a bar if that matters for your market. The position is rebalanced only when the signal changes. Each rebalance pays `fees + slippage` on the traded notional. Bar returns are measured on post-trade equity, so every statistic below is net of costs.

**Annualization.** Sharpe, Sortino, volatility and CAGR are annualized with `periods_per_year`. The CLI and MCP tools infer it from the data's timestamps (about 252 for US equity daily bars, 8760 for 24/7 hourly bars) and fall back to 252. Override it with `--periods-per-year` or `periods_per_year`. The Sharpe ratio uses the population standard deviation. Sortino uses the target semideviation over all bars (Sortino & Price, 1994).

**Deflated Sharpe ratio** (Bailey & López de Prado, 2014). The DSR is the probabilistic Sharpe ratio (Bailey & López de Prado, 2012) evaluated against SR₀ = σ̂(SR) · E[max of N standard normals]:

DSR = Φ( (SR̂ − SR₀) · √(T − 1) / √(1 − γ₃ SR̂ + (γ₄ − 1)/4 · SR̂²) )

Here SR̂ is the per-bar (not annualized) Sharpe, T the number of bars, and γ₃ and γ₄ the skewness and non-excess kurtosis of the strategy's returns (Mertens, 2002). N is the number of trials (`n_trials`). σ̂(SR) is the standard deviation of the per-bar Sharpe ratios across trials: it is estimated from `trial_sharpes` when you supply them (the optimizer does this automatically) and otherwise set to its null value 1/√(T − 1). With N = 1, SR₀ = 0 and the test is a one-sided test of a positive Sharpe. The tools report `dsr` (a probability), `p_value = 1 − dsr` and `z_score`. `validate_strategy` flags p > 0.05. The implementation reproduces the worked example in the paper (SR₀ = 0.1132, DSR = 0.9004). On zero-edge noise it passes about 5% of strategies at the 5% level, as it should (`tests/test_statistics.py`). N should count *independent* trials; correlated trials overstate N and make the test conservative.

**Bootstrap Sharpe CI.** A percentile bootstrap (10,000 resamples) of the annualized Sharpe. It resamples bars i.i.d., so it ignores autocorrelation and volatility clustering, and the interval is approximate for serially dependent returns.

**PBO** (Bailey, Borwein, López de Prado & Zhu, 2017). Combinatorially symmetric cross-validation: the return matrix of N trials is split into S blocks (S even), and every choice of S/2 blocks is used as in-sample with the rest out-of-sample. For each split the in-sample winner's out-of-sample relative rank ω = rank/(N + 1) gives a logit λ = ln(ω/(1 − ω)), and PBO is the fraction of splits with λ ≤ 0. Above 500 splits, a seeded random subset is used. `optimize` computes PBO over its actual trials. For a single parameterization, **perturbation PBO** runs CSCV over 20 variants jittered ±20% around the chosen parameters. That is a heuristic for parameter fragility, not the PBO of your real research process.

**Walk-forward.** Anchored (expanding-window) optimization: window k optimizes on all bars before test segment k and is scored on that segment alone. Test-segment signals are generated from the full history up to the segment's end and then sliced, so indicator warm-up does not eat into the test window. The output gives both the mean of per-window Sharpes and the Sharpe of the pooled out-of-sample returns.

**Known limitations.** Single-asset, close-to-close simulation; no intrabar fills, borrow costs, funding or financing. Costs are proportional; there is no market-impact model in the engine. The spread estimators are rough on daily data, and the Roll estimator returns 0 when serial covariance is positive (the scenarios then fall back to a 10 bp spread). Statistical tests are only as honest as the `n_trials` you report.

## Security

Strategies are ordinary Python: the CLI imports the strategy file, and the MCP tools execute the `strategy_code` they receive with the full privileges of the server process. Run the server only for agents and code you trust, locally or in a sandbox. Never expose it to untrusted clients.

## Architecture

```
Data (CSV/Parquet/DuckDB) -> Engine (NumPy + Numba) -> Metrics
                                                    -> Robustness (PBO, Bootstrap, DSR, Walk-Forward)
                                                    -> Sensitivity (Execution Scenarios, Stress Test)
                                                    -> Report (HTML)
                                                    -> Manifest (JSON audit trail)
                                                    -> Store (DuckDB persistence)
```

Strategies are plain functions: `f(prices, **params) -> signals`. No class hierarchies, no inheritance, no plugin system.

## Execution cost estimation

backtester-mcp estimates trading costs from the price data itself, so it needs no per-asset configuration:

- **Spread estimation**: Corwin & Schultz (2012) from high/low prices, Roll (1984) from closes
- **Three execution scenarios**: optimistic (no costs), base (10 bp fee + half the estimated spread per side), conservative (20 bp fee + the full estimated spread per side)

These are coarse, data-driven estimates for stress-testing cost sensitivity, not a fill simulator. `FillModel.fill_price` exposes an experimental square-root market-impact fill model, but the backtest engine does not use it.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Release notes are in [CHANGELOG.md](CHANGELOG.md).

## References

- Bailey, D. H. & López de Prado, M. (2012). The Sharpe Ratio Efficient Frontier. *Journal of Risk* 15(2).
- Bailey, D. H. & López de Prado, M. (2014). The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality. *Journal of Portfolio Management* 40(5).
- Bailey, D. H., Borwein, J., López de Prado, M. & Zhu, Q. J. (2017). The Probability of Backtest Overfitting. *Journal of Computational Finance* 20(4).
- Corwin, S. A. & Schultz, P. (2012). A Simple Way to Estimate Bid-Ask Spreads from Daily High and Low Prices. *Journal of Finance* 67(2).
- Lo, A. W. (2002). The Statistics of Sharpe Ratios. *Financial Analysts Journal* 58(4).
- Mertens, E. (2002). Comments on Variance of the IID Estimator in Lo (2002). Working paper, University of Basel.
- Roll, R. (1984). A Simple Implicit Measure of the Effective Bid-Ask Spread in an Efficient Market. *Journal of Finance* 39(4).
- Sortino, F. A. & Price, L. N. (1994). Performance Measurement in a Downside Risk Framework. *Journal of Investing* 3(3).

## License

Apache 2.0. See [LICENSE](LICENSE).
