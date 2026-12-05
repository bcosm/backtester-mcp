"""Agent workflow documentation: the full MCP validation loop.

This file documents how an AI agent uses backtester-mcp to validate
a trading strategy. Each step shows the MCP tool call and expected
response structure.

The outputs shown are abridged and illustrative; run the tools for real
values. Run this file to see the workflow printed:
    python examples/agent_workflow_demo.py
"""


def main():
    workflow = """
backtester-mcp Agent Workflow
=============================

An AI agent validates a trading strategy through these steps:

1. REGISTER DATASET
   Tool: register_dataset
   Input: {"file_path": "datasets/spy_daily.parquet", "name": "spy_daily"}
   Output: {"dataset_id": "abc-123", "name": "spy_daily",
            "rows": 2765, "columns": ["open","high","low","close","volume"]}

2. PROFILE DATASET
   Tool: profile_dataset
   Input: {"dataset_id": "abc-123"}
   Output: {"row_count": 2765, "frequency": "daily",
            "price_range": [102.5, 591.3], "price_type": "continuous",
            "ohlcv_available": {"open": true, "high": true, ...}}

3. GET STRATEGY TEMPLATE
   Tool: strategy_template
   Input: {"strategy_type": "momentum"}
   Output: {"code": "import numpy as np\\n..."}

4. BACKTEST
   Tool: backtest_strategy
   Input: {"strategy_code": "...", "data_path": "datasets/spy_daily.parquet",
           "fill_mode": "estimated"}
   Output: {"metrics": {"sharpe": 0.14, "total_return": 0.12, ...},
            "periods_per_year": 252.0}

5. VALIDATE (full pipeline)
   Tool: validate_strategy
   Input: {"strategy_code": "...", "data_path": "...",
           "params": {"fast_period": 10, "slow_period": 50},
           "n_trials": 20}      # how many variants the agent has tried so far
   Output: {"verdict": "caution",
            "reasons": ["bootstrap CI includes zero", "DSR p-value=0.9258", ...],
            "metrics": {...},
            "bootstrap_sharpe": {"sharpe": 0.14, "ci_lower": -0.45, ...},
            "deflated_sharpe": {"dsr": 0.07, "p_value": 0.93, "n_trials": 20, ...},
            "pbo": {"pbo": 0.84, ...},
            "scenarios": {"optimistic": {...}, "base": {...}, ...}}

6. OPTIMIZE
   Tool: optimize_parameters
   Input: {"strategy_code": "...", "data_path": "...",
           "param_space": {"fast_period": [5, 30], "slow_period": [20, 100]}}
   Output: {"best_params": {"fast_period": 5, "slow_period": 118},
            "best_metric": ..., "pbo": 0.27,
            "deflated_sharpe": {"p_value": 0.29, "n_strategies": 100, ...}}

7. SAVE RUN
   Tool: save_run
   Input: {"strategy_name": "momentum_v1", "metrics": {...}}
   Output: {"run_id": "def-456"}

8. COMPARE RUNS
   Tool: compare_runs
   Input: {"run_ids": ["def-456", "ghi-789"]}
   Output: {"runs": [{"strategy_name": "momentum_v1", "metrics": {...}},
                      {"strategy_name": "momentum_v2", "metrics": {...}}]}

9. GENERATE REPORT
   Tool: generate_report
   Input: {"run_id": "def-456", "output_path": "report.html"}
   Output: {"report_path": "report.html"}

The agent uses the verdict from step 5 to decide whether to trust
the strategy. The server counts every variant it backtests on a dataset in
the session, and the deflated Sharpe never uses fewer trials than that. Work
done outside the session should be reported with n_trials, or with
trial_params (the parameter sets tried), which also gives a real PBO. A "pass" verdict means all checks cleared. A "caution"
verdict lists specific reasons for concern.
"""
    print(workflow)


if __name__ == "__main__":
    main()
