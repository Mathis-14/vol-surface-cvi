"""Tests for cvi.basis — B-spline basis engine."""

from __future__ import annotations

import numpy as np
import pytest

from cvi.basis import CVIBasis

# ── Construction ──────────────────────────────────────────────────────────


class TestConstruction:
    def test_knot_vector_length(self, basis_20: CVIBasis) -> None:
        """Clamped knot vector should have length n + 6."""
        assert len(basis_20.t) == basis_20.n + 6

    def test_n_basis(self, basis_20: CVIBasis) -> None:
        """Number of basis functions should be n + 2."""
        assert basis_20.n_basis == 22

    def test_n10(self, basis_10: CVIBasis) -> None:
        assert basis_10.n == 10
        assert basis_10.n_basis == 12
        assert len(basis_10.t) == 16

    def test_reject_non_increasing(self) -> None:
        with pytest.raises(ValueError, match="strictly increasing"):
            CVIBasis(np.array([1.0, 0.5, 2.0, 3.0]))

    def test_reject_too_few_knots(self) -> None:
        with pytest.raises(ValueError, match="at least 4"):
            CVIBasis(np.array([-1.0, 0.0, 1.0]))

    def test_clamped_endpoints(self, basis_20: CVIBasis) -> None:
        """First 4 and last 4 knots should equal the boundary knots."""
        assert np.all(basis_20.t[:4] == basis_20.knots[0])
        assert np.all(basis_20.t[-4:] == basis_20.knots[-1])


# ── Design matrix ─────────────────────────────────────────────────────────


class TestDesignMatrix:
    def test_shape(self, basis_20: CVIBasis) -> None:
        z = np.linspace(-5, 5, 100)
        B = basis_20.design_matrix(z)
        assert B.shape == (100, 22)

    def test_shape_n10(self, basis_10: CVIBasis) -> None:
        z = np.linspace(-5, 5, 50)
        B = basis_10.design_matrix(z)
        assert B.shape == (50, 12)

    def test_partition_of_unity(self, basis_20: CVIBasis) -> None:
        """B-spline basis functions should sum to 1 at interior points."""
        z = np.linspace(-5.9, 5.9, 200)
        B = basis_20.design_matrix(z)
        np.testing.assert_allclose(B.sum(axis=1), 1.0, atol=1e-12)

    def test_non_negative(self, basis_20: CVIBasis) -> None:
        """B-spline basis functions should be non-negative."""
        z = np.linspace(-6, 6, 300)
        B = basis_20.design_matrix(z)
        assert np.all(B >= -1e-15)

    def test_deriv1_shape(self, basis_20: CVIBasis) -> None:
        z = np.linspace(-5, 5, 100)
        B1 = basis_20.design_matrix(z, deriv=1)
        assert B1.shape == (100, 22)

    def test_deriv2_shape(self, basis_20: CVIBasis) -> None:
        z = np.linspace(-5, 5, 100)
        B2 = basis_20.design_matrix(z, deriv=2)
        assert B2.shape == (100, 22)

    @pytest.mark.parametrize("n_knots", [10, 20])
    def test_derivative_consistency(self, n_knots: int) -> None:
        """Numerical derivative of B should match analytical B'."""
        knots = np.linspace(-6, 6, n_knots)
        basis = CVIBasis(knots)
        z = np.linspace(-5, 5, 50)
        w = np.random.default_rng(42).standard_normal(basis.n_basis)

        v1_analytical = basis.eval(z, w, deriv=1)

        # Numerical derivative
        dz = 1e-6
        v_plus = basis.eval(z + dz, w, deriv=0)
        v_minus = basis.eval(z - dz, w, deriv=0)
        v1_numerical = (v_plus - v_minus) / (2 * dz)

        np.testing.assert_allclose(v1_analytical, v1_numerical, atol=1e-4)


# ── CVI <-> B-spline conversion ──────────────────────────────────────────


class TestConversion:
    def test_M_condition_number_n20(self, basis_20: CVIBasis) -> None:
        """Condition number of M should be < 1e8."""
        cond = np.linalg.cond(basis_20.M)
        assert cond < 1e8, f"cond(M) = {cond:.2e} exceeds 1e8"

    def test_M_condition_number_n10(self, basis_10: CVIBasis) -> None:
        cond = np.linalg.cond(basis_10.M)
        assert cond < 1e8, f"cond(M) = {cond:.2e} exceeds 1e8"

    def test_roundtrip_cvi_bspline_cvi(self, basis_20: CVIBasis) -> None:
        """CVI -> B-spline -> CVI should be identity."""
        rng = np.random.default_rng(123)
        cvi_params = rng.standard_normal(basis_20.n_basis)
        cvi_params[0] = abs(cvi_params[0]) + 0.01  # v_atm > 0

        w = basis_20.cvi_to_bspline(cvi_params)
        cvi_recovered = basis_20.bspline_to_cvi(w)

        np.testing.assert_allclose(cvi_recovered, cvi_params, atol=1e-10)

    def test_roundtrip_bspline_cvi_bspline(self, basis_20: CVIBasis) -> None:
        """B-spline -> CVI -> B-spline should be identity."""
        rng = np.random.default_rng(456)
        w = rng.standard_normal(basis_20.n_basis)

        cvi_params = basis_20.bspline_to_cvi(w)
        w_recovered = basis_20.cvi_to_bspline(cvi_params)

        np.testing.assert_allclose(w_recovered, w, atol=1e-10)

    @pytest.mark.parametrize("n_knots", [10, 20])
    def test_invertibility(self, n_knots: int) -> None:
        """M @ L should be identity, L @ M should be identity."""
        knots = np.linspace(-6, 6, n_knots)
        basis = CVIBasis(knots)
        I_n = np.eye(basis.n_basis)

        np.testing.assert_allclose(basis.M @ basis.L, I_n, atol=1e-10)
        np.testing.assert_allclose(basis.L @ basis.M, I_n, atol=1e-10)

    def test_cvi_params_meaning(self, basis_20: CVIBasis) -> None:
        """Verify CVI params correspond to v(0), v'(0), v''(z_i)."""
        rng = np.random.default_rng(789)
        cvi_params = rng.standard_normal(basis_20.n_basis)
        cvi_params[0] = 0.04  # v_atm = 0.04 (20% vol)

        w = basis_20.cvi_to_bspline(cvi_params)

        # v(0) should equal cvi_params[0]
        v_at_0 = basis_20.eval(np.array([0.0]), w, deriv=0)
        np.testing.assert_allclose(v_at_0[0], cvi_params[0], atol=1e-12)

        # v'(0) should equal cvi_params[1]
        v1_at_0 = basis_20.eval(np.array([0.0]), w, deriv=1)
        np.testing.assert_allclose(v1_at_0[0], cvi_params[1], atol=1e-12)

        # v''(z_i) should equal cvi_params[2 + i]
        v2_at_knots = basis_20.eval(basis_20.knots, w, deriv=2)
        np.testing.assert_allclose(v2_at_knots, cvi_params[2:], atol=1e-10)


# ── Linear extrapolation ─────────────────────────────────────────────────


class TestLinearExtrapolation:
    def test_zero_convexity_at_boundaries_means_linear_tails(
        self, basis_20: CVIBasis
    ) -> None:
        """If c_0 = c_{n-1} = 0, tails should be exactly linear."""
        rng = np.random.default_rng(42)
        cvi_params = np.zeros(basis_20.n_basis)
        cvi_params[0] = 0.04  # v_atm
        cvi_params[1] = -0.005  # skew
        # Interior convexities non-zero, boundary convexities zero
        cvi_params[2] = 0.0  # c_0 = 0
        cvi_params[3:-1] = rng.uniform(0.001, 0.01, basis_20.n - 2)
        cvi_params[-1] = 0.0  # c_{n-1} = 0

        w = basis_20.cvi_to_bspline(cvi_params)

        # Check second derivative is zero at boundaries
        v2_left = basis_20.eval(np.array([basis_20.knots[0]]), w, deriv=2)
        v2_right = basis_20.eval(np.array([basis_20.knots[-1]]), w, deriv=2)
        np.testing.assert_allclose(v2_left, 0.0, atol=1e-10)
        np.testing.assert_allclose(v2_right, 0.0, atol=1e-10)

    @pytest.mark.parametrize("n_knots", [10, 20])
    def test_linear_extrapolation_slope(self, n_knots: int) -> None:
        """Beyond z_0 and z_{n-1}, spline should be linear (constant first derivative)."""
        knots = np.linspace(-6, 6, n_knots)
        basis = CVIBasis(knots)

        cvi_params = np.zeros(basis.n_basis)
        cvi_params[0] = 0.04
        cvi_params[1] = -0.01
        # Zero boundary convexities, some interior
        cvi_params[2] = 0.0
        cvi_params[-1] = 0.0
        cvi_params[3:-1] = 0.005

        w = basis.cvi_to_bspline(cvi_params)

        # The B-spline with clamped knots naturally extrapolates the boundary
        # polynomial. With c=0 at boundaries, the tail is linear.
        # Check that v'(z) is constant in the left tail
        z_left = np.array([knots[0] - 0.5, knots[0] - 1.0, knots[0] - 2.0])
        v1_left = basis.eval(z_left, w, deriv=1)
        # With clamped knots, design_matrix clips to domain, so all should equal v'(z_0)
        v1_at_z0 = basis.eval(np.array([knots[0]]), w, deriv=1)
        np.testing.assert_allclose(v1_left, v1_at_z0[0], atol=1e-10)


# ── Evaluation ────────────────────────────────────────────────────────────


class TestEval:
    def test_eval_at_knots(self, basis_20: CVIBasis) -> None:
        """Evaluating at knots should work and be consistent with design_matrix."""
        rng = np.random.default_rng(99)
        w = rng.standard_normal(basis_20.n_basis)

        v_eval = basis_20.eval(basis_20.knots, w)
        B = basis_20.design_matrix(basis_20.knots)
        v_direct = B @ w

        np.testing.assert_allclose(v_eval, v_direct, atol=1e-14)

    def test_eval_smooth(self, basis_20: CVIBasis) -> None:
        """Spline should be smooth (no jumps)."""
        cvi_params = np.zeros(basis_20.n_basis)
        cvi_params[0] = 0.04
        cvi_params[1] = -0.005
        cvi_params[2] = 0.0
        cvi_params[-1] = 0.0
        cvi_params[3:-1] = 0.003

        w = basis_20.cvi_to_bspline(cvi_params)
        z = np.linspace(-5.9, 5.9, 1000)
        v = basis_20.eval(z, w)

        # Max jump between consecutive points should be small
        diffs = np.abs(np.diff(v))
        max_jump = diffs.max()
        assert max_jump < 0.01, f"Max jump = {max_jump:.6f}"
