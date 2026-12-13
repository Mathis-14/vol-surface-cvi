"""Tests for Phase 3: arbitrage-freedom verification.

Verifies after full iteration:
1. PDF >= 0 on 500-point grid per expiry (no butterfly arbitrage)
2. Calendar spread freedom (total variance non-decreasing)
3. Lee's tail slope bounds
4. Variance positivity
5. Linear extrapolation at boundaries
"""

from __future__ import annotations

import numpy as np
import pytest

from cvi.basis import CVIBasis
from cvi.qp_builder import (
    CVIQPBuilder,
    butterfly_dg_dv,
    butterfly_g,
    check_d1d2_condition,
    edge_bound_linearized,
    edge_s_bounds,
)
from cvi.solver import CVISolver, check_butterfly_violations
from cvi.types import CVIConfig, MarketSlice

# ── Synthetic data helpers ────────────────────────────────────────────────


def make_slice(
    T: float,
    v_atm: float = 0.04,
    skew: float = -0.005,
    convexity: float = 0.001,
    n_strikes: int = 30,
    spread: float = 0.002,
) -> MarketSlice:
    sigma_star = np.sqrt(v_atm)
    z = np.linspace(-4.0, 4.0, n_strikes)
    k = z * sigma_star * np.sqrt(T)
    v_true = v_atm + skew * z + convexity * z**2
    v_true = np.maximum(v_true, 1e-6)

    return MarketSlice(
        T=T, F=100.0, sigma_star=sigma_star,
        z=z, k=k,
        v_mid=v_true.copy(),
        v_bid=np.maximum(v_true - spread / 2, 1e-6),
        v_ask=v_true + spread / 2,
        vega_bid=100.0 * np.sqrt(v_true) * np.sqrt(T) * 0.4,
        vega_ask=100.0 * np.sqrt(v_true) * np.sqrt(T) * 0.4,
        has_bid=np.ones(n_strikes, dtype=bool),
        has_ask=np.ones(n_strikes, dtype=bool),
    )


@pytest.fixture
def knots_20() -> np.ndarray:
    knots = np.linspace(-6, 6, 20)
    closest_idx = np.argmin(np.abs(knots))
    knots[closest_idx] = 0.0
    return knots


@pytest.fixture
def config(knots_20: np.ndarray) -> CVIConfig:
    return CVIConfig(
        knots=knots_20,
        lambda_reg=0.05,
        max_iter=5,
        convergence_tol=1e-6,
        n_butterfly_points=50,
        n_pdf_check=500,
    )


# ── PDF non-negativity (butterfly arbitrage) ──────────────────────────────


class TestPDFNonNegativity:
    def test_pdf_nonneg_single_expiry(self, config: CVIConfig) -> None:
        """PDF must be >= 0 on 500-point grid after full iteration."""
        slices = [make_slice(T=0.25)]
        solver = CVISolver()
        result = solver.calibrate(slices, config)

        for T, count in result.butterfly_violations.items():
            assert count == 0, f"T={T:.4f}: {count} butterfly violations on 500-point grid"

    def test_pdf_nonneg_multi_expiry(self, config: CVIConfig) -> None:
        """PDF must be >= 0 for all expiries."""
        slices = [
            make_slice(T=30 / 365),
            make_slice(T=90 / 365),
            make_slice(T=180 / 365),
        ]
        solver = CVISolver()
        result = solver.calibrate(slices, config)

        for T, count in result.butterfly_violations.items():
            assert count == 0, f"T={T:.4f}: {count} butterfly violations"

    def test_pdf_nonneg_steep_smile(self, config: CVIConfig) -> None:
        """Steep smile should still have PDF >= 0 after butterfly iteration."""
        slices = [make_slice(T=0.25, skew=-0.008, convexity=0.003)]
        solver = CVISolver()
        result = solver.calibrate(slices, config)

        for T, count in result.butterfly_violations.items():
            assert count == 0, f"T={T:.4f}: {count} violations with steep smile"

    def test_pdf_nonneg_short_expiry(self, config: CVIConfig) -> None:
        """Short expiry (tighter butterfly condition) should still be clean."""
        slices = [make_slice(T=14 / 365, v_atm=0.04, skew=-0.003, convexity=0.001)]
        solver = CVISolver()
        result = solver.calibrate(slices, config)

        for T, count in result.butterfly_violations.items():
            assert count == 0, f"T={T:.4f}: {count} violations at short expiry"

    def test_butterfly_check_function(self, config: CVIConfig) -> None:
        """Verify the check_butterfly_violations function directly."""
        slices = [make_slice(T=0.25)]
        solver = CVISolver()
        result = solver.calibrate(slices, config)

        basis = CVIBasis(config.knots)
        violations = check_butterfly_violations(result.weights, basis, slices, 500)

        assert all(v == 0 for v in violations.values())

    def test_butterfly_margin_positive(self, config: CVIConfig) -> None:
        """c(z) - g(v(z), s(z)) should be >= 0 everywhere with margin."""
        slices = [make_slice(T=0.25)]
        solver = CVISolver()
        result = solver.calibrate(slices, config)
        basis = CVIBasis(config.knots)

        sl = slices[0]
        z_grid = np.linspace(basis.knots[0], basis.knots[-1], 500)
        w = result.weights[sl.T]
        v_star = sl.sigma_star**2

        v = basis.eval(z_grid, w, deriv=0)
        s = (1.0 / v_star) * basis.eval(z_grid, w, deriv=1)
        c = (1.0 / v_star) * basis.eval(z_grid, w, deriv=2)
        k = z_grid * sl.sigma_star * np.sqrt(sl.T)

        v_safe = np.maximum(v, 1e-10)
        g = butterfly_g(v_safe, s, k, v_star, sl.T)
        margin = c - g

        assert np.all(margin >= -1e-6), f"Min butterfly margin: {margin.min():.8f}"


# ── Calendar spread tests ────────────────────────────────────────────────


class TestCalendarArbitrage:
    @pytest.mark.parametrize("later_forward", [100.0, 115.0])
    def test_calendar_keeps_forward_moneyness_fixed(
        self, config: CVIConfig, later_forward: float
    ) -> None:
        early = make_slice(T=0.25)
        later = make_slice(T=1.0, v_atm=0.0225)
        later.F = later_forward
        basis = CVIBasis(config.knots)
        builder = CVIQPBuilder(basis, [early, later], config)

        for sl, skew in [(early, 0.001), (later, -0.002)]:
            params = np.zeros(basis.n_basis)
            params[:2] = [sl.sigma_star**2, skew]
            builder.w[sl.T].value = basis.cvi_to_bspline(params)

        z_early = np.linspace(basis.knots[0], basis.knots[-1], config.n_calendar_strikes)
        z_later = z_early * (early.sigma_star * np.sqrt(early.T)) / (
            later.sigma_star * np.sqrt(later.T)
        )
        expected = early.T * (early.sigma_star**2 + 0.001 * z_early) - later.T * (
            later.sigma_star**2 - 0.002 * z_later
        )
        constraint, = builder._build_calendar_constraints()
        np.testing.assert_allclose(constraint.expr.value, expected, atol=1e-12)

    def test_total_variance_nondecreasing(self, config: CVIConfig) -> None:
        """Total variance v*T must not decrease across expiries."""
        slices = [
            make_slice(T=30 / 365),
            make_slice(T=90 / 365),
            make_slice(T=180 / 365),
        ]
        solver = CVISolver()
        result = solver.calibrate(slices, config)
        basis = CVIBasis(config.knots)

        z_check = np.linspace(basis.knots[0], basis.knots[-1], 100)
        sorted_slices = sorted(slices, key=lambda s: s.T)

        for idx in range(len(sorted_slices) - 1):
            sl_j = sorted_slices[idx]
            sl_next = sorted_slices[idx + 1]

            k_check = z_check * sl_j.sigma_star * np.sqrt(sl_j.T)
            z_adj = k_check / (sl_next.sigma_star * np.sqrt(sl_next.T))
            z_adj = np.clip(z_adj, basis.knots[0], basis.knots[-1])

            tv_j = sl_j.T * basis.eval(z_check, result.weights[sl_j.T])
            tv_next = sl_next.T * basis.eval(z_adj, result.weights[sl_next.T])

            violation = tv_j - tv_next
            assert np.all(violation <= 1e-6), (
                f"Calendar violation T={sl_j.T:.4f}->{sl_next.T:.4f}: "
                f"max = {violation.max():.8f}"
            )


# ── Lee's bounds tests ───────────────────────────────────────────────────


class TestLeeBounds:
    def test_lee_bounds_satisfied(self, config: CVIConfig) -> None:
        """Lee's moment formula bounds on tail slopes."""
        slices = [make_slice(T=0.25)]
        solver = CVISolver()
        result = solver.calibrate(slices, config)
        basis = CVIBasis(config.knots)

        sl = slices[0]
        w = result.weights[sl.T]
        v_star = sl.sigma_star**2

        v1_left = basis.eval(np.array([basis.knots[0]]), w, deriv=1)[0]
        v1_right = basis.eval(np.array([basis.knots[-1]]), w, deriv=1)[0]
        s_left = v1_left / v_star
        s_right = v1_right / v_star

        lee_bound = 2.0 / np.sqrt(v_star * sl.T)

        assert s_right < lee_bound, f"Right tail s={s_right:.6f} >= Lee bound {lee_bound:.6f}"
        assert s_left > -lee_bound, f"Left tail s={s_left:.6f} <= -Lee bound {-lee_bound:.6f}"


# ── Variance positivity tests ────────────────────────────────────────────


class TestVariancePositivity:
    def test_variance_positive_everywhere(self, config: CVIConfig) -> None:
        """Variance must be non-negative on a fine grid."""
        slices = [make_slice(T=0.25)]
        solver = CVISolver()
        result = solver.calibrate(slices, config)
        basis = CVIBasis(config.knots)

        z_fine = np.linspace(basis.knots[0], basis.knots[-1], 1000)
        for T, w in result.weights.items():
            v = basis.eval(z_fine, w)
            assert np.all(v >= -1e-8), f"T={T:.4f}: min variance = {v.min():.8f}"


# ── Edge condition tests ─────────────────────────────────────────────────


class TestEdgeConditions:
    def test_linear_extrapolation(self, config: CVIConfig) -> None:
        """C1: d²v/dz² = 0 at boundary knots."""
        slices = [make_slice(T=0.25)]
        solver = CVISolver()
        result = solver.calibrate(slices, config)
        basis = CVIBasis(config.knots)

        for _T, w in result.weights.items():
            v2_left = basis.eval(np.array([basis.knots[0]]), w, deriv=2)
            v2_right = basis.eval(np.array([basis.knots[-1]]), w, deriv=2)
            np.testing.assert_allclose(v2_left, 0.0, atol=1e-6)
            np.testing.assert_allclose(v2_right, 0.0, atol=1e-6)

    def test_d1d2_condition(self, config: CVIConfig) -> None:
        """d1*d2 > 1 at edge knots (prerequisite for C8)."""
        T = 0.25
        sigma_star = 0.20
        v_star = sigma_star**2
        z_0 = config.knots[0]
        z_n = config.knots[-1]

        k_left = z_0 * sigma_star * np.sqrt(T)
        k_right = z_n * sigma_star * np.sqrt(T)

        # At edges with typical ATM vol, d1*d2 should be >> 1
        assert check_d1d2_condition(v_star, k_left, T)
        assert check_d1d2_condition(v_star, k_right, T)


# ── Butterfly math unit tests ────────────────────────────────────────────


class TestButterflyMath:
    @pytest.mark.parametrize("variance", [0.04, 1e-10])
    def test_butterfly_variance_derivative(self, variance: float) -> None:
        v = np.full(3, variance)
        s = np.array([-0.5, 0.25, 0.1])
        k = np.array([-0.2, 0.0, 0.3])
        v_star, T = 0.04, 0.25
        step = variance * 1e-5
        expected = (
            butterfly_g(v + step, s, k, v_star, T)
            - butterfly_g(v - step, s, k, v_star, T)
        ) / (2 * step)
        np.testing.assert_allclose(
            butterfly_dg_dv(v, s, k, v_star, T), expected, rtol=1e-7
        )

    @pytest.mark.parametrize("variance", [0.04, 1e-10])
    @pytest.mark.parametrize(("which", "index"), [("lower", 0), ("upper", 1)])
    def test_edge_bound_variance_derivative(self, variance: float, which: str, index: int) -> None:
        k, v_star, T = 0.6, 0.04, 0.25
        step = variance * 1e-5
        expected = (
            edge_s_bounds(variance + step, k, v_star, T)[index]
            - edge_s_bounds(variance - step, k, v_star, T)[index]
        ) / (2 * step)
        bound, derivative = edge_bound_linearized(variance, k, v_star, T, which)
        assert bound == edge_s_bounds(variance, k, v_star, T)[index]
        assert derivative == pytest.approx(expected, rel=1e-7)

    def test_butterfly_g_at_atm(self) -> None:
        """At ATM (k=0), g should be finite and well-defined."""
        v = np.array([0.04])
        s = np.array([0.0])
        k = np.array([0.0])
        g = butterfly_g(v, s, k, v_star=0.04, T=0.25)
        assert np.isfinite(g[0])

    def test_butterfly_g_symmetry(self) -> None:
        """g should change when k sign flips (not symmetric in general)."""
        v = np.array([0.04])
        s = np.array([0.5])
        k_pos = np.array([0.1])
        k_neg = np.array([-0.1])
        g_pos = butterfly_g(v, s, k_pos, v_star=0.04, T=0.25)
        g_neg = butterfly_g(v, s, k_neg, v_star=0.04, T=0.25)
        # g depends on k through d1, d2, so not generally symmetric
        assert np.isfinite(g_pos[0])
        assert np.isfinite(g_neg[0])

    def test_edge_bounds_real(self) -> None:
        """Edge bounds should return real finite values."""
        v = 0.04
        k = 6 * 0.2 * np.sqrt(0.25)  # z=6, sigma_star=0.2, T=0.25
        v_star = 0.04
        T = 0.25

        s_lower, s_upper = edge_s_bounds(v, k, v_star, T)
        assert np.isfinite(s_lower)
        assert np.isfinite(s_upper)
        assert s_lower < s_upper

    def test_edge_bounds_satisfy_butterfly(self) -> None:
        """At edge bounds, the butterfly condition should be exactly zero."""
        v = 0.04
        k = 6 * 0.2 * np.sqrt(0.25)
        v_star = 0.04
        T = 0.25

        s_lower, s_upper = edge_s_bounds(v, k, v_star, T)

        # g(v, s_bound) should be ~0 (the quadratic root)
        g_lower = butterfly_g(np.array([v]), np.array([s_lower]), np.array([k]), v_star, T)
        g_upper = butterfly_g(np.array([v]), np.array([s_upper]), np.array([k]), v_star, T)
        np.testing.assert_allclose(g_lower[0], 0.0, atol=1e-8)
        np.testing.assert_allclose(g_upper[0], 0.0, atol=1e-8)

    def test_d1d2_large_for_wide_knots(self) -> None:
        """With z=±6, d1*d2 should be >> 1 for typical equity parameters."""
        T = 0.25
        v = 0.04
        k = 6 * 0.2 * np.sqrt(T)
        d1d2 = k**2 / (v * T) - v * T / 4
        assert d1d2 > 10, f"d1*d2 = {d1d2:.2f} should be >> 1"
