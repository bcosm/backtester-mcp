"""Regression tests for the statistical methodology.

Reference values come from the published papers or from independent
computations (closed forms, Monte Carlo) written out in the tests. Several
of these tests fail on v0.1.0; the comment on each says how.
"""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from backtester_mcp.data import infer_periods_per_year
from backtester_mcp.engine import backtest
from backtester_mcp.metrics import cagr, sharpe, sortino
from backtester_mcp.robustness import (
    deflated_sharpe,
    deflated_sharpe_from_returns,
    expected_max_sharpe,
    pbo,
    probabilistic_sharpe,
    walk_forward,
)


# --- Deflated / probabilistic Sharpe ratio --------------------------------

def test_dsr_matches_bailey_lopez_de_prado_2014_numerical_example():
    """Worked example in Bailey & Lopez de Prado (2014), JPM 40(5).

    Annualized SR 2.5 from T = 1250 daily bars (250 per year), N = 100 trials
    with annualized Sharpe variance 1/2, skew -3, kurtosis 10. The paper
    reports SR0 ~= 0.1132 (per day) and DSR ~= 0.9004.
    """
    ppy = 250
    res = deflated_sharpe(
        observed_sharpe=2.5 / np.sqrt(ppy),
        n_returns=1250,
        n_strategies=100,
        skew=-3.0,
        kurtosis=10.0,
        sharpe_variance=0.5 / ppy,
    )
    assert res["expected_max_sharpe"] == pytest.approx(0.1132, abs=5e-5)
    assert res["dsr"] == pytest.approx(0.9004, abs=5e-4)
    assert res["p_value"] == pytest.approx(1 - res["dsr"], abs=1e-4)


def test_psr_closed_form():
    """PSR = Phi((SR - SR*) sqrt(T-1) / sqrt(1 - g3 SR + (g4-1)/4 SR^2))."""
    sr, sr_star, t, g3, g4 = 0.08, 0.02, 500, -0.7, 6.0
    expected = stats.norm.cdf(
        (sr - sr_star) * np.sqrt(t - 1) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr**2)
    )
    assert probabilistic_sharpe(sr, sr_star, t, g3, g4) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("n_trials", [10, 100, 1000])
def test_expected_max_sharpe_matches_monte_carlo(n_trials):
    """The closed-form approximation tracks E[max of N standard normals]."""
    rng = np.random.default_rng(7)
    sims = rng.standard_normal((20_000 if n_trials < 1000 else 4_000, n_trials))
    mc = sims.max(axis=1).mean()
    assert expected_max_sharpe(n_trials) == pytest.approx(mc, rel=0.03)
    assert expected_max_sharpe(1) == 0.0


def test_dsr_false_positive_rate_on_noise_is_nominal():
    """Zero-mean noise must pass a 5% one-sided test about 5% of the time.

    v0.1.0 fed the annualized Sharpe into the per-bar standard error and
    passed ~44% of pure-noise series.
    """
    rng = np.random.default_rng(20260924)
    trials, t = 2000, 500
    passed = 0
    for _ in range(trials):
        r = rng.normal(0.0, 0.01, t)
        passed += deflated_sharpe_from_returns(r)["p_value"] <= 0.05
    rate = passed / trials
    assert 0.03 <= rate <= 0.07, rate


def test_dsr_false_positive_rate_through_backtest_engine():
    """Price-independent random strategies, zero costs: about 5% pass.

    v0.1.0 passed roughly half of them through validate_strategy / --robustness.
    """
    rng = np.random.default_rng(1)
    trials, t = 400, 1000
    passed = 0
    for _ in range(trials):
        prices = 100 * np.cumprod(1 + rng.normal(0, 0.01, t))
        signals = rng.choice([-1.0, 0.0, 1.0], size=t)
        res = backtest(prices, signals, fees=0.0, slippage=0.0)
        passed += deflated_sharpe_from_returns(res.returns[1:])["p_value"] <= 0.05
    assert passed / trials < 0.10


def test_dsr_deflates_best_of_many_trials():
    """Selecting the best of 50 noise strategies: n_trials must matter."""
    rng = np.random.default_rng(3)
    reps, n, t = 200, 50, 500
    naive = deflated = 0
    for _ in range(reps):
        r = rng.normal(0.0, 0.01, (t, n))
        best = r[:, np.argmax(r.mean(0) / r.std(0))]
        trial_sharpes = r.mean(0) / r.std(0) * np.sqrt(252)
        naive += deflated_sharpe_from_returns(best)["p_value"] <= 0.05
        deflated += deflated_sharpe_from_returns(
            best, n_trials=n, trial_sharpes=trial_sharpes)["p_value"] <= 0.05
    assert naive / reps > 0.5
    assert deflated / reps < 0.10


def test_dsr_benchmark_scales_with_sample_length():
    """SR0 = sigma(SR) * E[max]; with the null variance sigma(SR) ~ 1/sqrt(T).

    v0.1.0 did not scale E[max], so the annualized pass bar sat near 2.8-3.3
    whatever the sample length.
    """
    def min_passing_sharpe(t):
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            if deflated_sharpe(mid, t, 200)["p_value"] <= 0.05:
                hi = mid
            else:
                lo = mid
        return hi

    ratio = min_passing_sharpe(252) / min_passing_sharpe(2520)
    assert ratio == pytest.approx(np.sqrt(2519 / 251), rel=0.05)


def test_dsr_uses_trial_sharpe_dispersion():
    trial_sharpes = np.array([0.2, 0.5, 1.1, -0.3, 0.8])  # annualized
    r = np.random.default_rng(0).normal(0.0005, 0.01, 1000)
    out = deflated_sharpe_from_returns(r, trial_sharpes=trial_sharpes)
    per_bar = trial_sharpes / np.sqrt(252)
    expected_sr0 = np.std(per_bar, ddof=1) * expected_max_sharpe(5)
    assert out["n_strategies"] == 5
    assert out["expected_max_sharpe"] == pytest.approx(expected_sr0, abs=1e-6)
    assert out["trial_sharpe_variance_source"] == "trials"


def test_dsr_penalizes_negative_skew_and_fat_tails():
    base = deflated_sharpe(0.1, 500, 1)["dsr"]
    nonnormal = deflated_sharpe(0.1, 500, 1, skew=-2.0, kurtosis=12.0)["dsr"]
    assert nonnormal < base


def test_dsr_from_returns_uses_sample_moments():
    rng = np.random.default_rng(11)
    r = rng.standard_t(4, 2000) * 0.01 + 0.0004
    out = deflated_sharpe_from_returns(r)
    assert out["skew"] == pytest.approx(stats.skew(r), abs=1e-4)
    assert out["kurtosis"] == pytest.approx(stats.kurtosis(r, fisher=False), abs=1e-4)
    assert out["sharpe_per_bar"] == pytest.approx(r.mean() / r.std(), abs=1e-6)
    assert out["n_returns"] == 2000


# --- Transaction costs --------------------------------------------------

def test_sharpe_is_net_of_costs():
    """Sharpe must fall with costs and match the post-cost equity curve.

    v0.1.0 computed returns from pre-trade equity, so Sharpe ignored costs.
    """
    rng = np.random.default_rng(20260924)
    prices = 100 * np.cumprod(1 + rng.normal(0, 0.01, 2000))
    signals = np.tile([1.0] * 5 + [-1.0] * 5, 200)
    sharpes = []
    for fees, slip in [(0.0, 0.0), (0.001, 0.0005), (0.01, 0.01)]:
        res = backtest(prices, signals, fees=fees, slippage=slip)
        eq = res.equity_curve
        assert res.metrics["sharpe"] == pytest.approx(
            sharpe(np.diff(eq) / eq[:-1]), abs=1e-3)
        assert np.prod(1 + res.returns) == pytest.approx(eq[-1] / eq[0], rel=1e-9)
        sharpes.append(res.metrics["sharpe"])
    assert sharpes[0] > sharpes[1] > sharpes[2]


@pytest.mark.parametrize("signal", [0.5, 1.0, 2.0, -0.5, -1.0])
def test_entry_cost_is_proportional_to_traded_notional(signal):
    """v0.1.0 charged cost proportional to signal^2 (half for 0.5, double for 2)."""
    c = 0.01
    res = backtest(np.full(3, 100.0), np.full(3, signal), fees=c, slippage=0.0)
    paid = 1 - res.equity_curve[-1] / res.equity_curve[0]
    # traded notional |s| * E_post with E_post = E / (1 + |s| c)
    assert paid == pytest.approx(abs(signal) * c / (1 + abs(signal) * c), rel=1e-9)


def test_resizing_trades_only_the_difference():
    """0 -> 0.5 -> 1.0 should trade 1.0x notional in total, not 2.0x."""
    c = 0.01
    res = backtest(np.full(3, 100.0), np.array([0.5, 1.0, 1.0]), fees=c, slippage=0.0)
    paid = 1 - res.equity_curve[-1] / res.equity_curve[0]
    assert paid == pytest.approx(c, rel=0.02)
    assert res.metrics["num_trades"] == 2


def test_reversal_counts_two_orders():
    prices = np.linspace(100, 110, 10)
    res = backtest(prices, np.array([1, 1, -1, -1, 1, 1, 0, 0, 0, 0.0]))
    # open, close+open, close+open, close
    assert res.metrics["num_trades"] == 6


def test_leveraged_wipeout_stays_at_zero_floor():
    prices = np.array([100.0, 100.0, 60.0, 40.0, 50.0])
    res = backtest(prices, np.full(5, 3.0), fees=0.0, slippage=0.0)
    assert np.all(np.isfinite(res.returns))
    assert res.equity_curve[-1] == res.equity_curve[2]  # flat after the wipeout


def test_engine_rejects_bad_inputs():
    with pytest.raises(ValueError):
        backtest(np.array([100.0, np.nan]), np.array([1.0, 1.0]))
    with pytest.raises(ValueError):
        backtest(np.array([100.0, 101.0]), np.array([1.0, np.nan]))
    with pytest.raises(ValueError):
        backtest(np.array([100.0]), np.array([1.0]))


# --- Metrics and annualization ------------------------------------------

def test_sortino_uses_target_semideviation_over_all_bars():
    """Sortino & Price (1994): sqrt(mean(min(r, 0)^2)) over every bar.

    v0.1.0 averaged over losing bars only, understating Sortino.
    """
    r = np.array([0.02, -0.01, 0.03, -0.02, 0.01])
    dd = np.sqrt((0.01**2 + 0.02**2) / 5)
    assert sortino(r) == pytest.approx(r.mean() / dd * np.sqrt(252), rel=1e-12)


def test_annualization_factor():
    r = np.random.default_rng(5).normal(0.001, 0.01, 1000)
    assert sharpe(r, periods_per_year=8760) == pytest.approx(
        sharpe(r, periods_per_year=1) * np.sqrt(8760))
    assert sharpe(r) == pytest.approx(sharpe(r, periods_per_year=252))


def test_cagr_counts_periods_not_points():
    # 253 points = 252 daily periods = exactly one year
    equity = np.linspace(100, 110, 253)
    assert cagr(equity) == pytest.approx(0.10, abs=1e-12)


@pytest.mark.parametrize("index,expected", [
    (pd.bdate_range("2020-01-01", periods=1500), 252),
    (pd.date_range("2020-01-01", periods=1500, freq="D"), 365),
    (pd.date_range("2024-01-01", periods=5000, freq="h", tz="UTC"), 8760),
    (pd.RangeIndex(500), 252),
])
def test_infer_periods_per_year(index, expected):
    df = pd.DataFrame({"close": np.ones(len(index))}, index=index)
    assert infer_periods_per_year(df) == expected


# --- PBO and walk-forward ----------------------------------------------

def test_pbo_hand_computed_case():
    """Two blocks, three strategies whose ranking reverses out of sample.

    Each in-sample winner is the out-of-sample loser: rank 1 of 3,
    w = 1/4, logit = ln(1/3) < 0, so PBO = 1.
    """
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.001, (200, 3))
    first = np.array([0.003, 0.001, -0.001])
    second = first[::-1]
    m = np.vstack([noise[:100] + first, noise[100:] + second])
    out = pbo(m, n_splits=2)
    assert out["pbo"] == 1.0
    assert np.allclose(out["logits"], np.log(1 / 3))

    # consistent ranking out of sample: winner stays on top, logit ln(3)
    m2 = np.vstack([noise[:100] + first, noise[100:] + first])
    out2 = pbo(m2, n_splits=2)
    assert out2["pbo"] == 0.0
    assert np.allclose(out2["logits"], np.log(3))


def test_pbo_rounds_odd_splits_down_to_even():
    m = np.random.default_rng(1).normal(0, 0.01, (300, 4))
    assert pbo(m, n_splits=7)["n_splits"] == 6


def test_walk_forward_keeps_indicator_warmup_out_of_test_window():
    """v0.1.0 regenerated signals from the test slice alone, so a strategy
    with a 50-bar warm-up sat flat for the first 50 bars of every window."""
    def warmup_strategy(prices, lookback=50):
        s = np.ones(len(prices))
        s[:lookback] = 0.0
        return s

    prices = 100 * np.cumprod(1 + np.full(600, 0.001))
    out = walk_forward(warmup_strategy, prices, {"lookback": (50, 51)},
                       n_windows=3, n_trials=2)
    for w in out["windows"]:
        n = w["test_end"] - w["test_start"]
        held = prices[w["test_end"] - 1] / prices[w["test_start"]] - 1
        assert w["oos_metrics"]["num_trades"] == 1
        assert w["oos_metrics"]["total_return"] == pytest.approx(held, abs=0.003), n
    assert "pooled_oos_sharpe" in out
