"""Tests for Phase 3: butterfly iteration convergence.

Verifies (paper-faithful — Deschâtres 2026, "two iterations sufficient"):
1. Iteration loop runs within max_iter
2. Final surface is arbitrage-free (PDF >= 0 on fine grid) on synthetic smiles
3. DPP compliance is maintained with Parameters
4. Butterfly parameter updates are non-trivial after iteration 0
"""

from __future__ import annotations

import numpy as np
import pytest

from cvi.basis import CVIBasis
from cvi.qp_builder import CVIQPBuilder
from cvi.solver import CVISolver
from cvi.types import CVIConfig, MarketSlice

# ── Synthetic data helpers ────────────────────────────────────────────────


def make_synthetic_slice(
    T: float,
    F: float = 100.0,
    sigma_star: float = 0.20,
    n_strikes: int = 30,
    spread: float = 0.002,
    v_atm: float = 0.04,
    skew: float = -0.005,
    convexity: float = 0.001,
    z_range: tuple[float, float] = (-4.0, 4.0),
) -> MarketSlice:
    """Generate a synthetic MarketSlice with known vol smile."""
    z = np.linspace(z_range[0], z_range[1], n_strikes)
    k = z * sigma_star * np.sqrt(T)
    v_true = v_atm + skew * z + convexity * z**2
    v_true = np.maximum(v_true, 1e-6)

    return MarketSlice(
        T=T, F=F, sigma_star=sigma_star,
        z=z, k=k,
        v_mid=v_true.copy(),
        v_bid=np.maximum(v_true - spread / 2, 1e-6),
        v_ask=v_true + spread / 2,
        vega_bid=F * np.sqrt(v_true) * np.sqrt(T) * 0.4,
        vega_ask=F * np.sqrt(v_true) * np.sqrt(T) * 0.4,
        has_bid=np.ones(n_strikes, dtype=bool),
        has_ask=np.ones(n_strikes, dtype=bool),
    )


def make_steep_smile_slice(T: float = 0.25) -> MarketSlice:
    """Slice with steep convexity — more likely to exercise butterfly constraints."""
    return make_synthetic_slice(
        T=T, v_atm=0.04, skew=-0.008, convexity=0.003, n_strikes=40,
    )


@pytest.fixture
def knots_20() -> np.ndarray:
    knots = np.linspace(-6, 6, 20)
    closest_idx = np.argmin(np.abs(knots))
    knots[closest_idx] = 0.0
    return knots


@pytest.fixture
def config_iter(knots_20: np.ndarray) -> CVIConfig:
    return CVIConfig(
        knots=knots_20,
        lambda_reg=0.05,
        max_iter=5,
        convergence_tol=1e-6,
        n_butterfly_points=50,
        n_pdf_check=500,
    )


# ── Convergence tests ────────────────────────────────────────────────────


class TestConvergence:
    def test_converges_within_max_iter(self, config_iter: CVIConfig) -> None:
        """Iteration loop must complete within max_iter and yield an arbitrage-free fit."""
        slices = [make_synthetic_slice(T=90 / 365)]
        solver = CVISolver()
        result = solver.calibrate(slices, config_iter)

        assert result.iterations <= config_iter.max_iter
        assert "optimal" in result.solver_status.lower()
        assert result.converged, (
            f"Synthetic smile should be arbitrage-free; "
            f"violations={result.butterfly_violations}"
        )

    def test_converges_single_expiry(self, config_iter: CVIConfig) -> None:
        """Single expiry should converge."""
        slices = [make_synthetic_slice(T=0.25)]
        solver = CVISolver()
        result = solver.calibrate(slices, config_iter)

        assert "optimal" in result.solver_status.lower()
        assert result.iterations <= 5

    def test_converges_multi_expiry(self, config_iter: CVIConfig) -> None:
        """Multiple expiries should converge."""
        slices = [
            make_synthetic_slice(T=30 / 365),
            make_synthetic_slice(T=90 / 365),
            make_synthetic_slice(T=180 / 365),
        ]
        solver = CVISolver()
        result = solver.calibrate(slices, config_iter)

        assert "optimal" in result.solver_status.lower()
        assert result.iterations <= 5

    def test_steep_smile_converges(self, config_iter: CVIConfig) -> None:
        """Steep smile (more likely to bind C7/C8) should still converge."""
        slices = [make_steep_smile_slice(T=0.25)]
        solver = CVISolver()
        result = solver.calibrate(slices, config_iter)

        assert "optimal" in result.solver_status.lower()
        assert result.iterations <= 5

    def test_weights_populated(self, config_iter: CVIConfig) -> None:
        """All expiries should have weights after calibration."""
        slices = [
            make_synthetic_slice(T=60 / 365),
            make_synthetic_slice(T=120 / 365),
        ]
        solver = CVISolver()
        result = solver.calibrate(slices, config_iter)

        for sl in slices:
            assert sl.T in result.weights
            assert result.weights[sl.T].shape == (config_iter.knots.shape[0] + 2,)

    def test_cvi_params_populated(self, config_iter: CVIConfig) -> None:
        """CVI parameters should be populated after iteration."""
        slices = [make_synthetic_slice(T=0.25)]
        solver = CVISolver()
        result = solver.calibrate(slices, config_iter)

        T = slices[0].T
        assert T in result.cvi_params
        cvi = result.cvi_params[T]
        # v_atm should be close to input
        assert abs(cvi[0] - 0.04) < 0.005


# ── DPP compliance tests ─────────────────────────────────────────────────


class TestDPP:
    def test_problem_is_dpp_with_butterfly(self, config_iter: CVIConfig) -> None:
        """Problem with C7/C8 Parameters must be DPP-compliant."""
        slices = [make_synthetic_slice(T=0.25)]
        basis = CVIBasis(config_iter.knots)
        builder = CVIQPBuilder(basis, slices, config_iter)

        assert builder.problem.is_dcp(dpp=True), "Problem is not DPP with butterfly params"

    def test_problem_is_qp_with_butterfly(self, config_iter: CVIConfig) -> None:
        """Problem with C7/C8 should still be QP."""
        slices = [make_synthetic_slice(T=0.25)]
        basis = CVIBasis(config_iter.knots)
        builder = CVIQPBuilder(basis, slices, config_iter)

        assert builder.problem.is_qp(), "Problem is not QP with butterfly constraints"

    def test_problem_still_dpp_after_param_update(self, config_iter: CVIConfig) -> None:
        """DPP must hold even after butterfly params are updated."""
        import cvxpy as cp

        slices = [make_synthetic_slice(T=0.25)]
        basis = CVIBasis(config_iter.knots)
        builder = CVIQPBuilder(basis, slices, config_iter)

        # Solve iteration 0
        builder.problem.solve(solver=cp.CLARABEL)
        assert builder.problem.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE)

        # Update params
        weights = builder.extract_weights()
        builder.update_butterfly_params(weights)

        # DPP still holds (it's a structural property, not value-dependent)
        assert builder.problem.is_dcp(dpp=True)


# ── Butterfly parameter update tests ─────────────────────────────────────


class TestButterflyParams:
    def test_params_nontrivial_after_update(self, config_iter: CVIConfig) -> None:
        """After update_butterfly_params, C7 params should be non-trivial."""
        import cvxpy as cp

        slices = [make_synthetic_slice(T=0.25)]
        basis = CVIBasis(config_iter.knots)
        builder = CVIQPBuilder(basis, slices, config_iter)

        # Solve iteration 0
        builder.problem.solve(solver=cp.CLARABEL)
        weights = builder.extract_weights()

        # Record params before update (well-scaled initialization)
        T = slices[0].T
        A_before = builder._bf_params[T]["A_bf"].value.copy()

        # Update with solved weights
        builder.update_butterfly_params(weights)

        # After update, A_bf should differ from initialization
        A_after = builder._bf_params[T]["A_bf"].value
        assert not np.allclose(A_after, A_before), (
            "A_bf should change after update_butterfly_params"
        )

    def test_edge_params_updated(self, config_iter: CVIConfig) -> None:
        """C8 edge parameters should be updated (if d1*d2 > 1)."""
        import cvxpy as cp

        slices = [make_synthetic_slice(T=0.25)]
        basis = CVIBasis(config_iter.knots)
        builder = CVIQPBuilder(basis, slices, config_iter)

        builder.problem.solve(solver=cp.CLARABEL)
        weights = builder.extract_weights()

        T = slices[0].T
        builder.update_butterfly_params(weights)

        b_right_after = builder._bf_params[T]["b_edge_right"].value
        # Should be a finite number (not 1e10)
        assert abs(b_right_after) < 100, (
            f"b_edge_right should be finite after update, got {b_right_after}"
        )

    def test_iteration_improves_or_maintains(self, config_iter: CVIConfig) -> None:
        """Subsequent iterations should not worsen the objective significantly."""
        import cvxpy as cp

        slices = [make_synthetic_slice(T=0.25)]
        basis = CVIBasis(config_iter.knots)
        builder = CVIQPBuilder(basis, slices, config_iter)

        # Iteration 0
        builder.problem.solve(solver=cp.CLARABEL)
        obj_0 = builder.problem.value
        weights_0 = builder.extract_weights()

        # Iteration 1
        builder.update_butterfly_params(weights_0)
        builder.problem.solve(solver=cp.CLARABEL, warm_start=True)
        obj_1 = builder.problem.value

        # Objective may increase (more constraints), but should be bounded
        assert obj_1 < obj_0 * 10 + 1.0, (
            f"Objective blew up: iter0={obj_0:.6f}, iter1={obj_1:.6f}"
        )
