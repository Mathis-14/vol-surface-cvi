"""Tests for Phase 2: QP construction and single-iteration solve.

Uses synthetic Black-Scholes data with known volatility surface to verify:
1. CVXPY problem is a QP (prob.is_qp() == True)
2. Solver status is OPTIMAL
3. Fitted surface matches the known input
4. Constraints C1-C6 are satisfied
"""

from __future__ import annotations

import numpy as np
import pytest

from cvi.basis import CVIBasis
from cvi.qp_builder import CVIQPBuilder
from cvi.solver import CVISolver
from cvi.types import CVIConfig, MarketSlice

# ── Synthetic data generation ─────────────────────────────────────────────


def make_synthetic_smile(
    z: np.ndarray,
    v_atm: float = 0.04,
    skew: float = -0.005,
    convexity: float = 0.001,
) -> np.ndarray:
    """Simple quadratic smile in variance: v(z) = v_atm + skew*z + convexity*z^2."""
    return v_atm + skew * z + convexity * z**2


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
    v_true = make_synthetic_smile(z, v_atm=v_atm, skew=skew, convexity=convexity)
    v_true = np.maximum(v_true, 1e-6)

    v_mid = v_true.copy()
    v_bid = v_true - spread / 2
    v_ask = v_true + spread / 2
    v_bid = np.maximum(v_bid, 1e-6)

    # All options have both bid and ask
    has_bid = np.ones(n_strikes, dtype=bool)
    has_ask = np.ones(n_strikes, dtype=bool)

    # Simple vega approximation (not critical for synthetic test)
    iv = np.sqrt(v_true)
    vega = F * iv * np.sqrt(T) * 0.4  # rough BS vega

    return MarketSlice(
        T=T,
        F=F,
        sigma_star=sigma_star,
        z=z,
        k=k,
        v_mid=v_mid,
        v_bid=v_bid,
        v_ask=v_ask,
        vega_bid=vega,
        vega_ask=vega,
        has_bid=has_bid,
        has_ask=has_ask,
    )


def make_multi_expiry_data(
    n_expiries: int = 3,
) -> list[MarketSlice]:
    """Generate synthetic data for multiple expiries.

    Calendar-arbitrage-free by construction: same smile shape,
    total variance v*T grows with T.
    """
    Ts = [30 / 365, 90 / 365, 180 / 365][:n_expiries]
    slices = []
    for T in Ts:
        sl = make_synthetic_slice(
            T=T,
            F=100.0,
            sigma_star=0.20,
            n_strikes=30,
            spread=0.002,
            v_atm=0.04,
            skew=-0.005,
            convexity=0.001,
        )
        slices.append(sl)
    return slices


@pytest.fixture
def knots_20() -> np.ndarray:
    knots = np.linspace(-6, 6, 20)
    closest_idx = np.argmin(np.abs(knots))
    knots[closest_idx] = 0.0
    return knots


@pytest.fixture
def config_20(knots_20: np.ndarray) -> CVIConfig:
    return CVIConfig(knots=knots_20, lambda_reg=0.05)


@pytest.fixture
def single_slice() -> list[MarketSlice]:
    return [make_synthetic_slice(T=90 / 365)]


@pytest.fixture
def multi_slices() -> list[MarketSlice]:
    return make_multi_expiry_data(n_expiries=3)


# ── QP structure tests ───────────────────────────────────────────────────


class TestQPStructure:
    def test_problem_is_qp(
        self, single_slice: list[MarketSlice], config_20: CVIConfig
    ) -> None:
        """The CVXPY problem must be a QP (quadratic objective + linear constraints)."""
        basis = CVIBasis(config_20.knots)
        builder = CVIQPBuilder(basis, single_slice, config_20)
        assert builder.problem.is_qp(), "Problem is not QP — check for SOCP/SDP atoms"

    def test_problem_is_dcp(
        self, single_slice: list[MarketSlice], config_20: CVIConfig
    ) -> None:
        """The problem should be DCP-compliant."""
        basis = CVIBasis(config_20.knots)
        builder = CVIQPBuilder(basis, single_slice, config_20)
        assert builder.problem.is_dcp(), "Problem is not DCP"

    def test_problem_is_dpp(
        self, single_slice: list[MarketSlice], config_20: CVIConfig
    ) -> None:
        """The problem should be DPP-compliant (for Phase 3 iteration)."""
        basis = CVIBasis(config_20.knots)
        builder = CVIQPBuilder(basis, single_slice, config_20)
        assert builder.problem.is_dcp(dpp=True), "Problem is not DPP-compliant"

    def test_multi_expiry_is_qp(
        self, multi_slices: list[MarketSlice], config_20: CVIConfig
    ) -> None:
        """Multi-expiry problem should still be QP."""
        basis = CVIBasis(config_20.knots)
        builder = CVIQPBuilder(basis, multi_slices, config_20)
        assert builder.problem.is_qp()

    def test_variable_count_single(
        self, single_slice: list[MarketSlice], config_20: CVIConfig
    ) -> None:
        """Single expiry: n_basis weights + n-1 TV auxiliaries."""
        basis = CVIBasis(config_20.knots)
        builder = CVIQPBuilder(basis, single_slice, config_20)
        # With all options having both bid and ask, no s_above/s_below
        assert len(builder.w) == 1
        assert len(builder.s_above) == 0
        assert len(builder.s_below) == 0
        assert len(builder.u_tv) == 1


# ── Solver tests ─────────────────────────────────────────────────────────


class TestSolverSingleExpiry:
    def test_solver_optimal(
        self, single_slice: list[MarketSlice], config_20: CVIConfig
    ) -> None:
        """Solver must return OPTIMAL status."""
        solver = CVISolver()
        result = solver.calibrate(single_slice, config_20)
        assert "optimal" in result.solver_status.lower(), (
            f"Solver status: {result.solver_status}"
        )

    def test_fit_quality(
        self, single_slice: list[MarketSlice], config_20: CVIConfig
    ) -> None:
        """Fitted variance should closely match the synthetic mid values."""
        solver = CVISolver()
        result = solver.calibrate(single_slice, config_20)

        sl = single_slice[0]
        basis = CVIBasis(config_20.knots)
        v_fitted = basis.eval(sl.z, result.weights[sl.T])

        # With clean synthetic data, fit should be very tight
        # Allow some slack due to regularization and constraints
        max_err = np.max(np.abs(v_fitted - sl.v_mid))
        assert max_err < 0.005, f"Max variance error: {max_err:.6f}"

    def test_iv_fit_quality(
        self, single_slice: list[MarketSlice], config_20: CVIConfig
    ) -> None:
        """Fitted IV should be close to input IV."""
        solver = CVISolver()
        result = solver.calibrate(single_slice, config_20)

        sl = single_slice[0]
        basis = CVIBasis(config_20.knots)
        v_fitted = basis.eval(sl.z, result.weights[sl.T])
        iv_fitted = np.sqrt(np.maximum(v_fitted, 0))
        iv_input = np.sqrt(sl.v_mid)

        max_iv_err = np.max(np.abs(iv_fitted - iv_input))
        assert max_iv_err < 0.02, f"Max IV error: {max_iv_err:.6f}"

    def test_cvi_params_populated(
        self, single_slice: list[MarketSlice], config_20: CVIConfig
    ) -> None:
        """CVI parameters should be populated after solve."""
        solver = CVISolver()
        result = solver.calibrate(single_slice, config_20)

        sl = single_slice[0]
        assert sl.T in result.cvi_params
        cvi = result.cvi_params[sl.T]
        assert len(cvi) == config_20.knots.shape[0] + 2

        # v_atm should be close to input
        assert abs(cvi[0] - 0.04) < 0.005, f"v_atm = {cvi[0]:.6f}"


class TestSolverMultiExpiry:
    def test_solver_optimal(
        self, multi_slices: list[MarketSlice], config_20: CVIConfig
    ) -> None:
        """Multi-expiry solver must return OPTIMAL."""
        solver = CVISolver()
        result = solver.calibrate(multi_slices, config_20)
        assert "optimal" in result.solver_status.lower(), (
            f"Solver status: {result.solver_status}"
        )

    def test_all_expiries_fitted(
        self, multi_slices: list[MarketSlice], config_20: CVIConfig
    ) -> None:
        """All expiries should have weights in the result."""
        solver = CVISolver()
        result = solver.calibrate(multi_slices, config_20)
        for sl in multi_slices:
            assert sl.T in result.weights

    def test_fit_quality_all_expiries(
        self, multi_slices: list[MarketSlice], config_20: CVIConfig
    ) -> None:
        """Fit quality should be good for all expiries."""
        solver = CVISolver()
        result = solver.calibrate(multi_slices, config_20)
        basis = CVIBasis(config_20.knots)

        for sl in multi_slices:
            v_fitted = basis.eval(sl.z, result.weights[sl.T])
            max_err = np.max(np.abs(v_fitted - sl.v_mid))
            assert max_err < 0.005, f"T={sl.T:.4f}: max var error = {max_err:.6f}"


# ── Constraint verification ──────────────────────────────────────────────


class TestConstraints:
    def test_c1_linear_extrapolation(
        self, single_slice: list[MarketSlice], config_20: CVIConfig
    ) -> None:
        """C1: Second derivative must be zero at boundary knots."""
        solver = CVISolver()
        result = solver.calibrate(single_slice, config_20)
        basis = CVIBasis(config_20.knots)

        sl = single_slice[0]
        w = result.weights[sl.T]
        v2_left = basis.eval(np.array([basis.knots[0]]), w, deriv=2)
        v2_right = basis.eval(np.array([basis.knots[-1]]), w, deriv=2)

        np.testing.assert_allclose(v2_left, 0.0, atol=1e-6)
        np.testing.assert_allclose(v2_right, 0.0, atol=1e-6)

    def test_c2_variance_positive(
        self, single_slice: list[MarketSlice], config_20: CVIConfig
    ) -> None:
        """C2: Variance must be non-negative on the grid."""
        solver = CVISolver()
        result = solver.calibrate(single_slice, config_20)
        basis = CVIBasis(config_20.knots)

        sl = single_slice[0]
        z_fine = np.linspace(basis.knots[0], basis.knots[-1], 500)
        v = basis.eval(z_fine, result.weights[sl.T])
        assert np.all(v >= -1e-8), f"Min variance: {v.min():.8f}"

    def test_c3_tail_monotonicity(
        self, single_slice: list[MarketSlice], config_20: CVIConfig
    ) -> None:
        """C3: Left tail slopes down, right tail slopes up."""
        solver = CVISolver()
        result = solver.calibrate(single_slice, config_20)
        basis = CVIBasis(config_20.knots)

        sl = single_slice[0]
        w = result.weights[sl.T]
        v1_left = basis.eval(np.array([basis.knots[0]]), w, deriv=1)
        v1_right = basis.eval(np.array([basis.knots[-1]]), w, deriv=1)

        assert v1_left[0] <= 1e-8, f"dv/dz(z_0) = {v1_left[0]:.8f} (should be <= 0)"
        assert v1_right[0] >= -1e-8, f"dv/dz(z_n) = {v1_right[0]:.8f} (should be >= 0)"

    def test_c4_no_calendar_spread(
        self, multi_slices: list[MarketSlice], config_20: CVIConfig
    ) -> None:
        """C4: Total variance must be non-decreasing across expiries."""
        solver = CVISolver()
        result = solver.calibrate(multi_slices, config_20)
        basis = CVIBasis(config_20.knots)

        z_check = np.linspace(basis.knots[0], basis.knots[-1], 50)
        sorted_slices = sorted(multi_slices, key=lambda s: s.T)

        for idx in range(len(sorted_slices) - 1):
            sl_j = sorted_slices[idx]
            sl_next = sorted_slices[idx + 1]

            # Compute z_adj for the same strikes
            k_check = z_check * sl_j.sigma_star * np.sqrt(sl_j.T)
            log_F_ratio = np.log(sl_j.F / sl_next.F)
            k_adj = k_check + log_F_ratio
            z_adj = k_adj / (sl_next.sigma_star * np.sqrt(sl_next.T))
            z_adj = np.clip(z_adj, basis.knots[0], basis.knots[-1])

            total_var_j = sl_j.T * basis.eval(z_check, result.weights[sl_j.T])
            total_var_next = sl_next.T * basis.eval(z_adj, result.weights[sl_next.T])

            violations = total_var_j - total_var_next
            assert np.all(violations <= 1e-6), (
                f"Calendar spread violation T={sl_j.T:.4f}->{sl_next.T:.4f}: "
                f"max = {violations.max():.8f}"
            )

    def test_c6_lee_bounds(
        self, single_slice: list[MarketSlice], config_20: CVIConfig
    ) -> None:
        """C6: Lee's tail slope bounds."""
        solver = CVISolver()
        result = solver.calibrate(single_slice, config_20)
        basis = CVIBasis(config_20.knots)

        sl = single_slice[0]
        w = result.weights[sl.T]
        v_star = sl.sigma_star**2

        # Normalized skew at boundaries
        v1_left = basis.eval(np.array([basis.knots[0]]), w, deriv=1)[0]
        v1_right = basis.eval(np.array([basis.knots[-1]]), w, deriv=1)[0]
        s_left = v1_left / v_star
        s_right = v1_right / v_star

        lee_bound = 2.0 / np.sqrt(v_star * sl.T)

        assert s_right < lee_bound, f"s_right = {s_right:.6f} >= {lee_bound:.6f}"
        assert s_left > -lee_bound, f"s_left = {s_left:.6f} <= {-lee_bound:.6f}"


# ── Ask-only / bid-only slack tests ──────────────────────────────────────


class TestSlackVariables:
    def test_ask_only_options(self, config_20: CVIConfig) -> None:
        """Term 2: ask-only options should create s_above slack variables."""
        z = np.linspace(-4, 4, 30)
        has_bid = np.ones(30, dtype=bool)
        has_ask = np.ones(30, dtype=bool)
        # Make last 5 options ask-only
        has_bid[-5:] = False

        sl = MarketSlice(
            T=0.25, F=100.0, sigma_star=0.20,
            z=z, k=z * 0.20 * np.sqrt(0.25),
            v_mid=np.where(has_bid & has_ask, 0.04 * np.ones(30), np.nan),
            v_bid=np.where(has_bid, 0.039 * np.ones(30), np.nan),
            v_ask=0.041 * np.ones(30),
            vega_bid=np.where(has_bid, 5.0 * np.ones(30), 0.0),
            vega_ask=5.0 * np.ones(30),
            has_bid=has_bid,
            has_ask=has_ask,
        )

        basis = CVIBasis(config_20.knots)
        builder = CVIQPBuilder(basis, [sl], config_20)

        assert sl.T in builder.s_above
        assert builder.s_above[sl.T].shape == (5,)
        assert builder.problem.is_qp()

    def test_bid_only_options(self, config_20: CVIConfig) -> None:
        """Term 3: bid-only options should create s_below slack variables."""
        z = np.linspace(-4, 4, 30)
        has_bid = np.ones(30, dtype=bool)
        has_ask = np.ones(30, dtype=bool)
        # Make first 3 options bid-only
        has_ask[:3] = False

        sl = MarketSlice(
            T=0.25, F=100.0, sigma_star=0.20,
            z=z, k=z * 0.20 * np.sqrt(0.25),
            v_mid=np.where(has_bid & has_ask, 0.04 * np.ones(30), np.nan),
            v_bid=0.039 * np.ones(30),
            v_ask=np.where(has_ask, 0.041 * np.ones(30), np.nan),
            vega_bid=5.0 * np.ones(30),
            vega_ask=np.where(has_ask, 5.0 * np.ones(30), 0.0),
            has_bid=has_bid,
            has_ask=has_ask,
        )

        basis = CVIBasis(config_20.knots)
        builder = CVIQPBuilder(basis, [sl], config_20)

        assert sl.T in builder.s_below
        assert builder.s_below[sl.T].shape == (3,)
        assert builder.problem.is_qp()


# ── Regularization tests ─────────────────────────────────────────────────


class TestRegularization:
    def test_higher_lambda_smoother(self, config_20: CVIConfig) -> None:
        """Higher lambda should produce smoother convexity profile."""
        slices = [make_synthetic_slice(T=90 / 365)]
        solver = CVISolver()

        # Low regularization
        config_low = CVIConfig(knots=config_20.knots, lambda_reg=0.001)
        result_low = solver.calibrate(slices, config_low)

        # High regularization
        config_high = CVIConfig(knots=config_20.knots, lambda_reg=1.0)
        result_high = solver.calibrate(slices, config_high)

        # Measure convexity variation (TV)
        for result, label in [(result_low, "low"), (result_high, "high")]:
            T = slices[0].T
            cvi = result.cvi_params[T]
            convexities = cvi[2:]  # c_0, ..., c_{n-1}
            tv = np.sum(np.abs(np.diff(convexities)))
            if label == "low":
                tv_low = tv
            else:
                tv_high = tv

        assert tv_high <= tv_low + 1e-8, (
            f"Higher lambda should reduce TV: low={tv_low:.6f}, high={tv_high:.6f}"
        )
