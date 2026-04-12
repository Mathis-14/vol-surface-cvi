"""Tests for Phase 5: visualization and calibration reporting.

Verifies:
1. Chi-squared computation correctness
2. CalibrationReport fields populated
3. Arbitrage checks (calendar, variance positivity)
4. All plot functions return Figure objects without errors
5. print_report produces non-empty output
"""

from __future__ import annotations

import numpy as np
import pytest
from matplotlib.figure import Figure

from cvi.basis import CVIBasis
from cvi.solver import CVISolver
from cvi.types import CVIConfig, CVIResult, MarketSlice
from cvi.viz import (
    build_report,
    calibrate_and_report,
    check_calendar_violations,
    check_variance_positivity,
    compute_chi_squared,
    plot_all,
    plot_pdf,
    plot_shape_function,
    plot_spline_shape,
    plot_surface_3d,
    plot_total_variance,
    plot_vol_fit,
    print_report,
)

# ── Fixtures ────────────────────────────────────────────────────────────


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


@pytest.fixture
def multi_slices() -> list[MarketSlice]:
    return [
        make_slice(T=30 / 365),
        make_slice(T=90 / 365),
        make_slice(T=180 / 365),
    ]


@pytest.fixture
def calibrated(
    multi_slices: list[MarketSlice], config: CVIConfig
) -> tuple[CVIResult, list[MarketSlice]]:
    solver = CVISolver()
    result = solver.calibrate(multi_slices, config)
    return result, multi_slices


# ── Chi-squared tests ──────────────────────────────────────────────────


class TestChiSquared:
    def test_chi_squared_per_expiry(
        self, calibrated: tuple[CVIResult, list[MarketSlice]], config: CVIConfig
    ) -> None:
        """Chi-squared should be computed for each expiry."""
        result, slices = calibrated
        basis = CVIBasis(config.knots)
        chi2 = compute_chi_squared(result, basis, slices)

        assert len(chi2) == len(slices)
        for T, val in chi2.items():
            assert val >= 0, f"T={T}: negative chi-squared"
            assert np.isfinite(val)

    def test_chi_squared_small_for_good_fit(
        self, calibrated: tuple[CVIResult, list[MarketSlice]], config: CVIConfig
    ) -> None:
        """Synthetic data with small spread should give small chi-squared."""
        result, slices = calibrated
        basis = CVIBasis(config.knots)
        chi2 = compute_chi_squared(result, basis, slices)

        # Per-expiry chi2 / N_quotes should be reasonable
        for sl in slices:
            n = int(np.sum(sl.has_bid & sl.has_ask))
            if n > 0 and sl.T in chi2:
                chi2_per_quote = chi2[sl.T] / n
                assert chi2_per_quote < 10.0, (
                    f"T={sl.T:.4f}: chi2/N = {chi2_per_quote:.4f}, too high"
                )

    def test_chi_squared_zero_for_perfect_data(self, config: CVIConfig) -> None:
        """If fit perfectly matches mid, chi-squared should be near zero."""
        # Single flat smile: v = const everywhere
        sl = make_slice(T=0.25, v_atm=0.04, skew=0.0, convexity=0.0, spread=0.002)
        solver = CVISolver()
        result = solver.calibrate([sl], config)
        basis = CVIBasis(config.knots)
        chi2 = compute_chi_squared(result, basis, [sl])
        assert chi2[sl.T] < 1.0, f"Chi-squared too high for flat smile: {chi2[sl.T]:.4f}"


# ── Calibration report tests ──────────────────────────────────────────


class TestReport:
    def test_report_fields_populated(
        self, calibrated: tuple[CVIResult, list[MarketSlice]], config: CVIConfig
    ) -> None:
        """Report should have all fields populated."""
        result, slices = calibrated
        report = build_report(result, config, slices, calibration_time=0.123)

        assert report.solver_status != ""
        assert report.n_expiries == 3
        assert report.n_total_quotes > 0
        assert report.n_knots == 20
        assert report.lambda_reg == 0.05
        assert len(report.chi_squared) == 3
        assert report.chi_squared_total > 0
        assert report.calibration_time_s == pytest.approx(0.123)

    def test_report_arbitrage_clean(
        self, calibrated: tuple[CVIResult, list[MarketSlice]], config: CVIConfig
    ) -> None:
        """Synthetic data should produce clean arbitrage report."""
        result, slices = calibrated
        report = build_report(result, config, slices)

        assert sum(report.butterfly_violations.values()) == 0
        assert report.calendar_violations == 0
        assert report.variance_positive is True

    def test_calibrate_and_report_convenience(
        self, multi_slices: list[MarketSlice], config: CVIConfig
    ) -> None:
        """calibrate_and_report should return result + report with timing."""
        result, report = calibrate_and_report(multi_slices, config)

        assert "optimal" in result.solver_status.lower()
        assert report.calibration_time_s > 0
        assert report.n_expiries == 3

    def test_print_report_output(
        self, calibrated: tuple[CVIResult, list[MarketSlice]], config: CVIConfig
    ) -> None:
        """print_report should produce non-empty output."""
        result, slices = calibrated
        report = build_report(result, config, slices)
        text = print_report(report)

        assert len(text) > 100
        assert "Chi-squared" in text
        assert "Butterfly" in text or "butterfly" in text


# ── Arbitrage helper tests ─────────────────────────────────────────────


class TestArbitrageHelpers:
    def test_calendar_violations_clean(
        self, calibrated: tuple[CVIResult, list[MarketSlice]], config: CVIConfig
    ) -> None:
        result, slices = calibrated
        basis = CVIBasis(config.knots)
        assert check_calendar_violations(result, basis, slices) == 0

    def test_variance_positivity_clean(
        self, calibrated: tuple[CVIResult, list[MarketSlice]], config: CVIConfig
    ) -> None:
        result, _slices = calibrated
        basis = CVIBasis(config.knots)
        assert check_variance_positivity(result, basis) is True


# ── Plot tests (no visual assertion, just check they run) ──────────────


class TestPlots:
    @pytest.fixture(autouse=True)
    def _close_figs(self) -> None:  # type: ignore[return]
        """Close all figures after each test to avoid memory leaks."""
        import matplotlib.pyplot as _plt
        yield
        _plt.close("all")

    def test_plot_vol_fit(
        self, calibrated: tuple[CVIResult, list[MarketSlice]], config: CVIConfig
    ) -> None:
        result, slices = calibrated
        fig = plot_vol_fit(result, config, slices)
        assert isinstance(fig, Figure)

    def test_plot_spline_shape(
        self, calibrated: tuple[CVIResult, list[MarketSlice]], config: CVIConfig
    ) -> None:
        result, slices = calibrated
        fig = plot_spline_shape(result, config, slices)
        assert isinstance(fig, Figure)

    def test_plot_pdf(
        self, calibrated: tuple[CVIResult, list[MarketSlice]], config: CVIConfig
    ) -> None:
        result, slices = calibrated
        fig = plot_pdf(result, config, slices)
        assert isinstance(fig, Figure)

    def test_plot_total_variance(
        self, calibrated: tuple[CVIResult, list[MarketSlice]], config: CVIConfig
    ) -> None:
        result, slices = calibrated
        fig = plot_total_variance(result, config, slices)
        assert isinstance(fig, Figure)

    def test_plot_shape_function(
        self, calibrated: tuple[CVIResult, list[MarketSlice]], config: CVIConfig
    ) -> None:
        result, slices = calibrated
        fig = plot_shape_function(result, config, slices)
        assert isinstance(fig, Figure)

    def test_plot_surface_3d(
        self, calibrated: tuple[CVIResult, list[MarketSlice]], config: CVIConfig
    ) -> None:
        result, slices = calibrated
        fig = plot_surface_3d(result, config, slices)
        assert isinstance(fig, Figure)

    def test_plot_all(
        self, calibrated: tuple[CVIResult, list[MarketSlice]], config: CVIConfig
    ) -> None:
        result, slices = calibrated
        figs = plot_all(result, config, slices, show=False)
        assert len(figs) == 6
        assert all(isinstance(f, Figure) for f in figs.values())

    def test_plot_surface_3d_single_expiry(self, config: CVIConfig) -> None:
        """3-D plot with < 2 expiries should still return a Figure."""
        sl = make_slice(T=0.25)
        solver = CVISolver()
        result = solver.calibrate([sl], config)
        fig = plot_surface_3d(result, config, [sl])
        assert isinstance(fig, Figure)
