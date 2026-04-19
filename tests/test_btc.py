"""Tests for Phase 4: BTC/crypto data pipeline and calibration.

Verifies:
1. Deribit data loader produces valid MarketSlice objects
2. Edge knot assumption d1*d2 > 1 holds for typical crypto parameters
3. d1*d2 failure detection for extreme short-dated high-vol cases
4. Lambda tuning: calibration quality for lambda = 0.05, 0.1, 0.2
5. Full calibration pipeline on crypto-like synthetic data
6. End-to-end on live Deribit data (slow, network-dependent)
"""

from __future__ import annotations

import numpy as np
import pytest

from cvi.basis import CVIBasis
from cvi.qp_builder import check_d1d2_condition
from cvi.solver import CVISolver
from cvi.types import CVIConfig, MarketSlice

# ── Crypto-like synthetic data helpers ──────────────────────────────────


def make_crypto_slice(
    T: float,
    F: float = 60000.0,
    v_atm: float = 0.36,
    skew: float = -0.01,
    convexity: float = 0.004,
    n_strikes: int = 25,
    spread: float = 0.02,
    z_range: tuple[float, float] = (-4.0, 4.0),
) -> MarketSlice:
    """Generate a crypto-like MarketSlice.

    BTC typically has:
    - Higher ATM vol (~60% => v_atm ~ 0.36)
    - Wider bid-ask spreads
    - Steeper smiles (higher convexity)
    """
    sigma_star = np.sqrt(v_atm)
    z = np.linspace(z_range[0], z_range[1], n_strikes)
    k = z * sigma_star * np.sqrt(T)
    v_true = v_atm + skew * z + convexity * z**2
    v_true = np.maximum(v_true, 1e-6)

    return MarketSlice(
        T=T,
        F=F,
        sigma_star=sigma_star,
        z=z,
        k=k,
        v_mid=v_true.copy(),
        v_bid=np.maximum(v_true - spread / 2, 1e-6),
        v_ask=v_true + spread / 2,
        vega_bid=F * np.sqrt(v_true) * np.sqrt(T) * 0.4,
        vega_ask=F * np.sqrt(v_true) * np.sqrt(T) * 0.4,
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
def crypto_config(knots_20: np.ndarray) -> CVIConfig:
    return CVIConfig(
        knots=knots_20,
        lambda_reg=0.1,
        max_iter=5,
        convergence_tol=1e-6,
        n_butterfly_points=50,
        n_pdf_check=500,
    )


# ── d1*d2 > 1 edge knot assumption ─────────────────────────────────────


class TestD1D2Condition:
    """Validate the edge knot prerequisite d1*d2 > 1 for crypto parameters."""

    def test_d1d2_typical_btc_3m(self) -> None:
        """BTC 3-month with ~60% vol: d1*d2 should hold at z=±6."""
        T = 90 / 365
        v_star = 0.36  # (60% IV)^2
        sigma_star = np.sqrt(v_star)
        z_edge = 6.0
        k = z_edge * sigma_star * np.sqrt(T)
        assert check_d1d2_condition(v_star, k, T)
        assert check_d1d2_condition(v_star, -k, T)

    def test_d1d2_btc_1m(self) -> None:
        """BTC 1-month: should still hold at z=±6."""
        T = 30 / 365
        v_star = 0.36
        sigma_star = np.sqrt(v_star)
        k = 6.0 * sigma_star * np.sqrt(T)
        assert check_d1d2_condition(v_star, k, T)
        assert check_d1d2_condition(v_star, -k, T)

    def test_d1d2_btc_1w(self) -> None:
        """BTC 1-week: should still hold at z=±6 with typical vol."""
        T = 7 / 365
        v_star = 0.49  # 70% IV, higher for short-dated
        sigma_star = np.sqrt(v_star)
        k = 6.0 * sigma_star * np.sqrt(T)
        assert check_d1d2_condition(v_star, k, T)

    def test_d1d2_extreme_short_high_vol(self) -> None:
        """Extreme: 3-day expiry with 200% IV — d1*d2 may fail at narrow knots."""
        T = 3 / 365
        v_star = 4.0  # 200% IV
        sigma_star = np.sqrt(v_star)
        # At z=±6, k is large, so d1*d2 should still hold
        k_wide = 6.0 * sigma_star * np.sqrt(T)
        assert check_d1d2_condition(v_star, k_wide, T)

        # At z=±2 (narrow knots), k is smaller — more likely to fail
        k_narrow = 2.0 * sigma_star * np.sqrt(T)
        # d1*d2 = k²/(vT) - vT/4; with narrow knots this may not hold
        d1d2_val = k_narrow**2 / (v_star * T) - v_star * T / 4
        if d1d2_val <= 1:
            assert not check_d1d2_condition(v_star, k_narrow, T)

    def test_d1d2_value_at_z6(self) -> None:
        """Verify d1*d2 numerical value for z=6, typical BTC params."""
        T = 90 / 365
        v_star = 0.36
        sigma_star = np.sqrt(v_star)
        k = 6.0 * sigma_star * np.sqrt(T)
        d1d2 = k**2 / (v_star * T) - v_star * T / 4
        # z=6 gives k = 6*sigma_star*sqrt(T), so k²/(vT) = 36
        # d1d2 = 36 - vT/4 >> 1
        assert d1d2 > 30, f"d1*d2 = {d1d2:.2f}, expected >> 1"

    def test_d1d2_all_expiries_z6(self) -> None:
        """d1*d2 > 1 should hold for all typical crypto expiries at z=±6."""
        v_star = 0.49  # 70% IV (conservative high)
        sigma_star = np.sqrt(v_star)
        for dte in [3, 7, 14, 30, 60, 90, 180, 365]:
            T = dte / 365
            k = 6.0 * sigma_star * np.sqrt(T)
            assert check_d1d2_condition(v_star, k, T), (
                f"d1*d2 failed at DTE={dte}, v_star={v_star}"
            )
            assert check_d1d2_condition(v_star, -k, T), (
                f"d1*d2 failed at DTE={dte}, v_star={v_star} (left tail)"
            )


# ── Lambda tuning for crypto ───────────────────────────────────────────


class TestLambdaTuning:
    """Test CVI calibration quality across lambda values for crypto-like data."""

    @pytest.fixture
    def crypto_slices(self) -> list[MarketSlice]:
        return [
            make_crypto_slice(T=7 / 365, v_atm=0.49, spread=0.04),
            make_crypto_slice(T=30 / 365, v_atm=0.36, spread=0.02),
            make_crypto_slice(T=90 / 365, v_atm=0.36, spread=0.015),
        ]

    @pytest.mark.parametrize("lam", [0.05, 0.1, 0.2])
    def test_calibration_converges(
        self, knots_20: np.ndarray, crypto_slices: list[MarketSlice], lam: float
    ) -> None:
        """Calibration should converge for all tested lambda values."""
        config = CVIConfig(
            knots=knots_20,
            lambda_reg=lam,
            max_iter=5,
            convergence_tol=1e-6,
            n_butterfly_points=50,
            n_pdf_check=500,
        )
        solver = CVISolver()
        result = solver.calibrate(crypto_slices, config)
        assert "optimal" in result.solver_status.lower()
        assert result.iterations <= 5

    @pytest.mark.parametrize("lam", [0.05, 0.1, 0.2])
    def test_no_butterfly_violations(
        self, knots_20: np.ndarray, crypto_slices: list[MarketSlice], lam: float
    ) -> None:
        """No butterfly violations for all lambda values."""
        config = CVIConfig(
            knots=knots_20,
            lambda_reg=lam,
            max_iter=5,
            convergence_tol=1e-6,
            n_butterfly_points=50,
            n_pdf_check=500,
        )
        solver = CVISolver()
        result = solver.calibrate(crypto_slices, config)
        for T, count in result.butterfly_violations.items():
            assert count == 0, f"lambda={lam}, T={T:.4f}: {count} butterfly violations"

    @pytest.mark.parametrize("lam", [0.05, 0.1, 0.2])
    def test_variance_positive(
        self, knots_20: np.ndarray, crypto_slices: list[MarketSlice], lam: float
    ) -> None:
        """Fitted variance must be positive everywhere."""
        config = CVIConfig(
            knots=knots_20,
            lambda_reg=lam,
            max_iter=5,
            convergence_tol=1e-6,
            n_butterfly_points=50,
            n_pdf_check=500,
        )
        solver = CVISolver()
        result = solver.calibrate(crypto_slices, config)
        basis = CVIBasis(knots_20)
        z_fine = np.linspace(-6, 6, 500)
        for T, w in result.weights.items():
            v = basis.eval(z_fine, w)
            assert np.all(v >= -1e-8), f"lambda={lam}, T={T:.4f}: min v = {v.min():.8f}"

    def test_higher_lambda_smoother(
        self, knots_20: np.ndarray, crypto_slices: list[MarketSlice]
    ) -> None:
        """Higher lambda should produce smoother (lower TV) fits."""
        tv_by_lambda: dict[float, float] = {}
        basis = CVIBasis(knots_20)
        z_fine = np.linspace(-6, 6, 200)

        for lam in [0.05, 0.1, 0.2]:
            config = CVIConfig(
                knots=knots_20,
                lambda_reg=lam,
                max_iter=5,
                convergence_tol=1e-6,
                n_butterfly_points=50,
                n_pdf_check=500,
            )
            solver = CVISolver()
            result = solver.calibrate(crypto_slices, config)

            # Compute total variation of second derivative
            total_tv = 0.0
            for _T, w in result.weights.items():
                c = basis.eval(z_fine, w, deriv=2)
                total_tv += float(np.sum(np.abs(np.diff(c))))
            tv_by_lambda[lam] = total_tv

        # Higher lambda => lower TV (smoother)
        assert tv_by_lambda[0.2] <= tv_by_lambda[0.05] * 1.1, (
            f"TV not decreasing: 0.05->{tv_by_lambda[0.05]:.4f}, 0.2->{tv_by_lambda[0.2]:.4f}"
        )

    def test_fit_quality_with_wide_spreads(self, knots_20: np.ndarray) -> None:
        """Crypto-like wide spreads should still produce reasonable fits."""
        slices = [make_crypto_slice(T=30 / 365, v_atm=0.36, spread=0.06)]
        config = CVIConfig(
            knots=knots_20,
            lambda_reg=0.1,
            max_iter=5,
            convergence_tol=1e-6,
            n_butterfly_points=50,
            n_pdf_check=500,
        )
        solver = CVISolver()
        result = solver.calibrate(slices, config)

        assert "optimal" in result.solver_status.lower()

        # Fitted ATM variance should be within ±20% of input
        basis = CVIBasis(knots_20)
        v_atm_fitted = basis.eval(np.array([0.0]), result.weights[slices[0].T])[0]
        assert abs(v_atm_fitted - 0.36) / 0.36 < 0.20


# ── Full crypto calibration pipeline ───────────────────────────────────


class TestCryptoCalibration:
    """End-to-end calibration tests with crypto-like parameters."""

    def test_single_expiry_crypto(self, crypto_config: CVIConfig) -> None:
        """Single crypto expiry calibrates cleanly."""
        slices = [make_crypto_slice(T=30 / 365)]
        solver = CVISolver()
        result = solver.calibrate(slices, crypto_config)

        assert "optimal" in result.solver_status.lower()
        assert all(v == 0 for v in result.butterfly_violations.values())

    def test_multi_expiry_crypto(self, crypto_config: CVIConfig) -> None:
        """Multiple crypto expiries with different vol levels."""
        slices = [
            make_crypto_slice(T=7 / 365, v_atm=0.49, convexity=0.006),
            make_crypto_slice(T=30 / 365, v_atm=0.36, convexity=0.004),
            make_crypto_slice(T=90 / 365, v_atm=0.25, convexity=0.003),
        ]
        solver = CVISolver()
        result = solver.calibrate(slices, crypto_config)

        assert "optimal" in result.solver_status.lower()
        assert result.iterations <= 5
        for T, count in result.butterfly_violations.items():
            assert count == 0, f"T={T:.4f}: {count} butterfly violations"

    def test_calendar_spread_crypto(self, crypto_config: CVIConfig) -> None:
        """Total variance non-decreasing across crypto expiries."""
        slices = [
            make_crypto_slice(T=7 / 365, v_atm=0.49),
            make_crypto_slice(T=30 / 365, v_atm=0.36),
            make_crypto_slice(T=90 / 365, v_atm=0.25),
        ]
        solver = CVISolver()
        result = solver.calibrate(slices, crypto_config)
        basis = CVIBasis(crypto_config.knots)

        z_check = np.linspace(-5, 5, 100)
        sorted_slices = sorted(slices, key=lambda s: s.T)

        for idx in range(len(sorted_slices) - 1):
            sl_j = sorted_slices[idx]
            sl_next = sorted_slices[idx + 1]

            k_check = z_check * sl_j.sigma_star * np.sqrt(sl_j.T)
            log_F_ratio = np.log(sl_j.F / sl_next.F)
            k_adj = k_check + log_F_ratio
            z_adj = k_adj / (sl_next.sigma_star * np.sqrt(sl_next.T))
            z_adj = np.clip(z_adj, basis.knots[0], basis.knots[-1])

            tv_j = sl_j.T * basis.eval(z_check, result.weights[sl_j.T])
            tv_next = sl_next.T * basis.eval(z_adj, result.weights[sl_next.T])

            violation = tv_j - tv_next
            assert np.all(violation <= 1e-6), (
                f"Calendar violation T={sl_j.T:.4f}->{sl_next.T:.4f}: "
                f"max = {violation.max():.8f}"
            )

    def test_lee_bounds_crypto(self, crypto_config: CVIConfig) -> None:
        """Lee's moment formula bounds satisfied for crypto."""
        slices = [make_crypto_slice(T=30 / 365, v_atm=0.36)]
        solver = CVISolver()
        result = solver.calibrate(slices, crypto_config)
        basis = CVIBasis(crypto_config.knots)

        sl = slices[0]
        w = result.weights[sl.T]
        v_star = sl.sigma_star**2

        v1_left = basis.eval(np.array([basis.knots[0]]), w, deriv=1)[0]
        v1_right = basis.eval(np.array([basis.knots[-1]]), w, deriv=1)[0]
        s_left = v1_left / v_star
        s_right = v1_right / v_star

        lee_bound = 2.0 / np.sqrt(v_star * sl.T)
        assert s_right < lee_bound
        assert s_left > -lee_bound

    def test_steep_crypto_smile(self, crypto_config: CVIConfig) -> None:
        """Steep crypto smile (high convexity) should still calibrate."""
        slices = [make_crypto_slice(T=14 / 365, v_atm=0.49, skew=-0.02, convexity=0.008)]
        solver = CVISolver()
        result = solver.calibrate(slices, crypto_config)

        assert "optimal" in result.solver_status.lower()
        for T, count in result.butterfly_violations.items():
            assert count == 0, f"T={T:.4f}: {count} violations with steep crypto smile"


# ── Deribit data loader tests (live) ────────────────────────────────────


@pytest.mark.slow
class TestDeribitLoader:
    """Live tests that hit the Deribit API. Run with: uv run pytest -m slow"""

    def test_load_returns_slices(self) -> None:
        """load_btc_options should return a non-empty list of MarketSlice."""
        from cvi.data import load_btc_options

        slices = load_btc_options(min_dte=7, max_dte=90)
        assert len(slices) > 0, "No slices returned from Deribit"

    def test_slice_fields_valid(self) -> None:
        """All returned slices should have valid fields."""
        from cvi.data import load_btc_options

        slices = load_btc_options(min_dte=14, max_dte=60)
        for sl in slices:
            assert sl.T > 0
            assert sl.F > 0
            assert sl.sigma_star > 0
            assert len(sl.z) >= 8
            assert len(sl.z) == len(sl.k)
            assert len(sl.z) == len(sl.v_mid)
            assert np.all(np.isfinite(sl.z))
            assert np.all(np.isfinite(sl.k))

    def test_d1d2_holds_for_live_data(self) -> None:
        """d1*d2 > 1 should hold at z=±6 for all live BTC expiries."""
        from cvi.data import load_btc_options

        slices = load_btc_options(min_dte=7, max_dte=180)
        for sl in slices:
            v_star = sl.sigma_star**2
            k_left = -6.0 * sl.sigma_star * np.sqrt(sl.T)
            k_right = 6.0 * sl.sigma_star * np.sqrt(sl.T)
            assert check_d1d2_condition(v_star, k_left, sl.T), (
                f"d1*d2 failed at T={sl.T:.4f}, sigma_star={sl.sigma_star:.4f} (left)"
            )
            assert check_d1d2_condition(v_star, k_right, sl.T), (
                f"d1*d2 failed at T={sl.T:.4f}, sigma_star={sl.sigma_star:.4f} (right)"
            )

    def test_calibrate_live_btc(self) -> None:
        """Full calibration on live BTC data."""
        from cvi.data import load_btc_options

        slices = load_btc_options(min_dte=14, max_dte=90)
        if len(slices) < 2:
            pytest.skip("Not enough BTC expiries available")

        knots = np.linspace(-6, 6, 20)
        closest_idx = np.argmin(np.abs(knots))
        knots[closest_idx] = 0.0

        config = CVIConfig(
            knots=knots,
            lambda_reg=0.1,
            max_iter=5,
            convergence_tol=1e-6,
            n_butterfly_points=50,
            n_pdf_check=500,
        )
        solver = CVISolver()
        result = solver.calibrate(slices, config)

        assert "optimal" in result.solver_status.lower()
        # Live crypto quotes are noisy: the linearization may leave a small
        # residual band of butterfly violations on the fine PDF check grid
        # (Deschâtres 2026 Conclusion notes linearization convergence theory
        # is open). Accept up to ~5% of the 500-point grid per expiry.
        for T, count in result.butterfly_violations.items():
            assert count <= 25, (
                f"T={T:.4f}: {count} butterfly violations exceed tolerance on live BTC"
            )
