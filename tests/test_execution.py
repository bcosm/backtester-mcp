"""Execution timing, market impact, borrow/financing, block bootstrap and trial PBO."""

import numpy as np
import pandas as pd
import pytest

from backtester_mcp.engine import backtest, execution_kwargs, trailing_volatility
from backtester_mcp.robustness import (
    bootstrap_sharpe,
    optimal_block_length,
    pbo_from_trials,
    walk_forward,
)
from backtester_mcp.sensitivity import run_execution_scenarios


def _walk(n=600, seed=0):
    rng = np.random.default_rng(seed)
    return 100 * np.cumprod(1 + rng.normal(0, 0.01, n))


# --- execution timing ---------------------------------------------------

def test_next_close_is_a_one_bar_delay():
    p = _walk()
    s = np.sign(np.sin(np.arange(len(p)) / 7.0))
    delayed = backtest(p, s, execution="next_close")
    manual = backtest(p, np.concatenate([[0.0], s[:-1]]))
    np.testing.assert_allclose(delayed.equity_curve, manual.equity_curve)


def test_next_open_fills_at_the_next_open():
    close = np.array([100.0, 100.0, 100.0])
    open_ = np.array([100.0, 110.0, 100.0])
    res = backtest(close, np.array([1.0, 0.0, 0.0]), fees=0.0, slippage=0.0,
                   execution="next_open", open_prices=open_)
    # buy at 110 on bar 1, marked at 100, sold at the bar-2 open of 100
    assert res.equity_curve[1] == pytest.approx(1e5 * 100 / 110)
    assert res.equity_curve[2] == pytest.approx(1e5 * 100 / 110)
    assert res.metrics["num_trades"] == 2


def test_delayed_execution_removes_same_bar_information():
    """A signal that peeks one bar ahead is a money machine when it trades on
    the bar it was computed on, and worthless once execution is delayed."""
    p = _walk(3000, seed=1)
    peek = np.sign(np.concatenate([np.diff(p), [0.0]]))  # knows p[i+1]
    same_bar = backtest(p, peek, fees=0.0, slippage=0.0, execution="close")
    delayed = backtest(p, peek, fees=0.0, slippage=0.0, execution="next_close")
    assert same_bar.metrics["sharpe"] > 10
    assert abs(delayed.metrics["sharpe"]) < 1.0


def test_execution_kwargs_auto():
    assert execution_kwargs({"close": 1, "open": np.ones(3)})["execution"] == "next_open"
    assert execution_kwargs({"close": 1})["execution"] == "next_close"
    with pytest.raises(ValueError):
        execution_kwargs({"close": 1}, "next_open")
    with pytest.raises(ValueError):
        backtest(np.ones(3), np.ones(3), execution="next_open")


# --- carry: borrow and financing -------------------------------------------

def test_borrow_fee_on_short_notional():
    n, b, ppy = 253, 0.10, 252
    p = np.full(n, 100.0)
    res = backtest(p, -np.ones(n), fees=0.0, slippage=0.0, borrow_rate=b,
                   periods_per_year=ppy)
    # constant price: short notional stays at E0, fee b/ppy * E0 per bar
    assert res.equity_curve[-1] == pytest.approx(1e5 * (1 - (n - 1) * b / ppy))


def test_financing_on_leverage_compounds():
    n, f, ppy = 253, 0.05, 252
    p = np.full(n, 100.0)
    res = backtest(p, np.full(n, 2.0), fees=0.0, slippage=0.0, financing_rate=f,
                   periods_per_year=ppy)
    # 2x long: borrowed cash E0 accrues at f/ppy per bar
    expected = 2e5 - 1e5 * (1 + f / ppy) ** (n - 1)
    assert res.equity_curve[-1] == pytest.approx(expected)


def test_no_carry_when_unlevered_long():
    p = np.full(50, 100.0)
    res = backtest(p, np.ones(50), fees=0.0, slippage=0.0, borrow_rate=0.5,
                   financing_rate=0.5)
    assert res.equity_curve[-1] == pytest.approx(1e5)


# --- market impact ------------------------------------------------------

def test_trailing_volatility_is_causal():
    p = _walk(200, seed=2)
    base = trailing_volatility(p)
    bumped = p.copy()
    bumped[150:] *= 1.5  # a shock at bar 150
    after = trailing_volatility(bumped)
    np.testing.assert_allclose(base[:151], after[:151])
    assert after[152] > base[152]


def test_impact_follows_square_root_law():
    """Quadrupling the traded notional doubles the impact cost per unit."""
    p = _walk(100, seed=3)
    vol = np.full(100, 1e4)
    s = np.zeros(100)
    s[60:] = 1.0  # one entry, after the volatility estimate is warm

    def impact_fraction(capital):
        r = backtest(p, s, fees=0.0, slippage=0.0, impact_coef=1.0, volume=vol,
                     initial_capital=capital)
        free = backtest(p, s, fees=0.0, slippage=0.0, initial_capital=capital)
        return 1 - r.equity_curve[-1] / free.equity_curve[-1]

    small, large = impact_fraction(1e4), impact_fraction(4e4)
    assert large / small == pytest.approx(2.0, rel=0.01)


def test_impact_participation_is_capped():
    p = _walk(100, seed=4)
    s = np.zeros(100)
    s[60:] = 1.0
    tiny_volume = backtest(p, s, fees=0.0, slippage=0.0, impact_coef=1.0,
                           volume=np.full(100, 1e-6))
    sigma = trailing_volatility(p)[60]
    free = backtest(p, s, fees=0.0, slippage=0.0)
    paid = 1 - tiny_volume.equity_curve[-1] / free.equity_curve[-1]
    assert paid == pytest.approx(sigma / (1 + sigma), rel=1e-6)


def test_scenarios_use_impact_when_volume_available():
    p = _walk(800, seed=5)
    s = np.sign(np.sin(np.arange(800) / 5.0))
    with_vol = run_execution_scenarios(p, s, volume=np.full(800, 50.0))
    without = run_execution_scenarios(p, s)
    assert with_vol["fill_summary"]["impact_model"] == "square_root"
    assert without["fill_summary"]["impact_model"].startswith("none")
    assert with_vol["base"]["sharpe"] < without["base"]["sharpe"]
    assert with_vol["conservative"]["sharpe"] < with_vol["base"]["sharpe"]


# --- block bootstrap ------------------------------------------------------

def _ar1(n, phi, seed, mu=0.0):
    rng = np.random.default_rng(seed)
    e = rng.normal(0, 0.01, n)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x + mu


def test_optimal_block_length_matches_arch_reference():
    """Reference values from arch 9.0.0 ``optimal_block_length`` (stationary)."""
    rng = np.random.default_rng(2024)
    n = 2000
    rng.normal(0, 0.01, n)  # keep the stream aligned with the reference script
    ar = np.zeros(n)
    e = rng.normal(0, 0.01, n)
    for t in range(1, n):
        ar[t] = 0.5 * ar[t - 1] + e[t]
    h = np.zeros(n)
    g = np.zeros(n)
    h[0] = 1e-4
    z = rng.normal(size=n)
    for t in range(1, n):
        h[t] = 1e-6 + 0.1 * g[t - 1] ** 2 + 0.88 * h[t - 1]
        g[t] = np.sqrt(h[t]) * z[t]
    assert optimal_block_length(ar) == pytest.approx(12.179843495516911, rel=1e-10)
    assert optimal_block_length((g - g.mean()) ** 2) == pytest.approx(
        78.18300565396288, rel=1e-10)


def test_optimal_block_length_is_one_for_white_noise():
    x = np.random.default_rng(0).normal(size=3000)
    assert optimal_block_length(x) == pytest.approx(1.0, abs=0.5)


def test_block_bootstrap_covers_better_under_autocorrelation():
    """With AR(1) returns the i.i.d. bootstrap CI is far too narrow; the
    stationary bootstrap restores most of the nominal coverage."""
    phi, mu, n = 0.5, 0.002, 500
    true_sr = mu / (0.01 / np.sqrt(1 - phi ** 2)) * np.sqrt(252)
    hits = {"iid": 0, "stationary": 0}
    reps = 120
    for rep in range(reps):
        x = _ar1(n, phi, seed=1000 + rep, mu=mu)
        for m in hits:
            b = bootstrap_sharpe(x, n_samples=400, ci=0.90, seed=rep, method=m)
            hits[m] += b["ci_lower"] <= true_sr <= b["ci_upper"]
    iid, sb = hits["iid"] / reps, hits["stationary"] / reps
    assert sb >= 0.78, sb
    assert sb - iid >= 0.10, (iid, sb)


def test_bootstrap_reports_method_and_block():
    x = _ar1(1000, 0.5, seed=7)
    out = bootstrap_sharpe(x, n_samples=200)
    assert out["method"] == "stationary" and out["block_length"] > 2
    assert bootstrap_sharpe(x, n_samples=200, method="iid")["block_length"] == 1.0
    fixed = bootstrap_sharpe(x, n_samples=200, block_length=10)
    assert fixed["block_length"] == 10.0


# --- PBO over the trials actually run --------------------------------------

def test_pbo_from_trials_on_noise_and_on_signal():
    rng = np.random.default_rng(8)
    noise_prices = 100 * np.cumprod(1 + rng.normal(0, 0.01, 1500))

    def random_strategy(prices, seed=0):
        return np.random.default_rng(seed).choice([-1.0, 1.0], size=len(prices))

    trials = [{"seed": i} for i in range(16)]
    out = pbo_from_trials(random_strategy, noise_prices, trials,
                          backtest_kwargs={"fees": 0.0, "slippage": 0.0})
    assert out["n_trials"] == 16
    assert out["deflated_sharpe"]["n_strategies"] == 16
    assert out["deflated_sharpe"]["trial_sharpe_variance_source"] == "trials"
    assert out["pbo"] > 0.3  # selection on noise does not persist out of sample

    trend = 100 * np.cumprod(1 + 0.002 + rng.normal(0, 0.005, 1500))

    def scaled_long(prices, w=1.0):
        return np.full(len(prices), w)

    good = pbo_from_trials(scaled_long, trend, [{"w": w} for w in (0.2, 0.5, 1.0)],
                           backtest_kwargs={"fees": 0.0, "slippage": 0.0})
    assert good["pbo"] < 0.5


def test_walk_forward_slices_per_bar_arrays():
    p = _walk(600, seed=9)
    open_ = p * 1.001

    def strat(prices, lookback=10):
        out = np.zeros(len(prices))
        out[lookback:] = 1.0
        return out

    wf = walk_forward(strat, p, {"lookback": (5, 20)}, n_windows=3, n_trials=3,
                      backtest_kwargs={"execution": "next_open", "open_prices": open_,
                                       "volume": np.full(600, 1e6),
                                       "impact_coef": 1.0})
    assert len(wf["windows"]) == 3


def test_infer_and_backtest_on_bundled_ohlcv():
    df = pd.read_parquet("datasets/spy_daily.parquet")
    arrays = {c: df[c].to_numpy(float) for c in df.columns}
    kw = execution_kwargs(arrays)
    s = np.ones(len(df))
    res = backtest(arrays["close"], s, impact_coef=1.0, volume=arrays["volume"], **kw)
    assert np.isfinite(res.metrics["sharpe"])
