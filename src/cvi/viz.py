"""Module 4: Visualization and calibration reporting for CVI.

Provides plotting functions inspired by Deschâtres (2026) figures:
  - Volatility fit vs market quotes
  - CVI spline shape: v(z), v'(z), v''(z)
  - Probability density function (butterfly margin)
  - Shape function v(z)/v_star across expiries
  - Total variance curves T*v(z)
  - 3-D implied volatility surface
  - Chi-squared report per expiry

And a calibration report summarizing fit quality, arbitrage violations, and timing.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from cvi.basis import CVIBasis
from cvi.qp_builder import butterfly_g
from cvi.solver import CVISolver
from cvi.types import CVIConfig, CVIResult, MarketSlice

# ══════════════════════════════════════════════════════════════════════════
# Calibration report
# ══════════════════════════════════════════════════════════════════════════


@dataclass
class CalibrationReport:
    """Summary statistics from a CVI calibration run."""

    solver_status: str = ""
    iterations: int = 0
    converged: bool = False
    objective_value: float = 0.0
    calibration_time_s: float = 0.0
    n_expiries: int = 0
    n_total_quotes: int = 0
    n_knots: int = 0
    lambda_reg: float = 0.0
    chi_squared: dict[float, float] = field(default_factory=dict)
    chi_squared_total: float = 0.0
    butterfly_violations: dict[float, int] = field(default_factory=dict)
    calendar_violations: int = 0
    variance_positive: bool = True
    final_weight_change: float = 0.0  # informational: relative weight drift at last iter


def compute_chi_squared(
    result: CVIResult,
    basis: CVIBasis,
    slices: list[MarketSlice],
) -> dict[float, float]:
    r"""Chi-squared per expiry: sum_i ((v_fit - v_mid) / (v_ask - v_bid))^2.

    Only computed for options with both bid and ask (has_bid & has_ask).
    This is the natural goodness-of-fit measure for the LS objective.
    """
    chi2: dict[float, float] = {}
    for sl in slices:
        T = sl.T
        if T not in result.weights:
            continue
        w = result.weights[T]
        both = sl.has_bid & sl.has_ask
        if not np.any(both):
            chi2[T] = 0.0
            continue

        v_fit = basis.eval(sl.z[both], w)
        v_mid = sl.v_mid[both]
        spread = sl.v_ask[both] - sl.v_bid[both]
        spread = np.maximum(spread, 1e-12)

        residuals = (v_fit - v_mid) / spread
        chi2[T] = float(np.sum(residuals**2))

    return chi2


def check_calendar_violations(
    result: CVIResult,
    basis: CVIBasis,
    slices: list[MarketSlice],
    n_grid: int = 200,
) -> int:
    """Count total calendar spread violation points across consecutive expiries."""
    sorted_slices = sorted(slices, key=lambda s: s.T)
    z_check = np.linspace(basis.knots[0], basis.knots[-1], n_grid)
    total = 0

    for idx in range(len(sorted_slices) - 1):
        sl_j = sorted_slices[idx]
        sl_next = sorted_slices[idx + 1]
        if sl_j.T not in result.weights or sl_next.T not in result.weights:
            continue

        k_check = z_check * sl_j.sigma_star * np.sqrt(sl_j.T)
        log_F_ratio = np.log(sl_j.F / sl_next.F)
        k_adj = k_check + log_F_ratio
        z_adj = k_adj / (sl_next.sigma_star * np.sqrt(sl_next.T))
        z_adj = np.clip(z_adj, basis.knots[0], basis.knots[-1])

        tv_j = sl_j.T * basis.eval(z_check, result.weights[sl_j.T])
        tv_next = sl_next.T * basis.eval(z_adj, result.weights[sl_next.T])
        total += int(np.sum(tv_j - tv_next > 1e-6))

    return total


def check_variance_positivity(
    result: CVIResult,
    basis: CVIBasis,
    n_grid: int = 500,
) -> bool:
    """Check that variance is non-negative everywhere."""
    z_fine = np.linspace(basis.knots[0], basis.knots[-1], n_grid)
    for w in result.weights.values():
        v = basis.eval(z_fine, w)
        if np.any(v < -1e-8):
            return False
    return True


def build_report(
    result: CVIResult,
    config: CVIConfig,
    slices: list[MarketSlice],
    calibration_time: float = 0.0,
) -> CalibrationReport:
    """Build a full calibration report from a CVIResult."""
    basis = CVIBasis(config.knots)
    report = CalibrationReport()

    report.solver_status = result.solver_status
    report.iterations = result.iterations
    report.converged = result.converged
    report.objective_value = result.objective_value
    report.calibration_time_s = calibration_time
    report.n_expiries = len(slices)
    report.n_total_quotes = sum(len(sl.z) for sl in slices)
    report.n_knots = len(config.knots)
    report.lambda_reg = config.lambda_reg

    report.chi_squared = compute_chi_squared(result, basis, slices)
    report.chi_squared_total = sum(report.chi_squared.values())

    report.butterfly_violations = result.butterfly_violations
    report.calendar_violations = check_calendar_violations(result, basis, slices)
    report.variance_positive = check_variance_positivity(result, basis)
    report.final_weight_change = result.final_weight_change

    return report


def print_report(report: CalibrationReport) -> str:
    """Format the calibration report as a human-readable string."""
    lines = [
        "=" * 65,
        "  CVI Calibration Report",
        "=" * 65,
        f"  Solver status      : {report.solver_status}",
        f"  Arbitrage-free     : {'YES' if report.converged else 'NO'} "
        f"(paper-faithful: PDF>=0 on fine grid)",
        f"  Iterations         : {report.iterations}",
        f"  Weight drift (info): {report.final_weight_change:.2e}",
        f"  Objective value    : {report.objective_value:.6f}",
        f"  Calibration time   : {report.calibration_time_s:.3f} s",
        "-" * 65,
        f"  Expiries           : {report.n_expiries}",
        f"  Total quotes       : {report.n_total_quotes}",
        f"  Knots              : {report.n_knots}",
        f"  Lambda             : {report.lambda_reg}",
        "-" * 65,
        "  Chi-squared per expiry:",
    ]
    for T in sorted(report.chi_squared):
        dte = T * 365
        lines.append(f"    T={T:.4f} ({dte:5.0f}d)  :  {report.chi_squared[T]:.4f}")
    lines.append(f"    TOTAL              :  {report.chi_squared_total:.4f}")
    lines.append("-" * 65)
    lines.append("  Arbitrage checks:")

    bf_total = sum(report.butterfly_violations.values())
    lines.append(f"    Butterfly violations (PDF<0) : {bf_total}")
    for T in sorted(report.butterfly_violations):
        v = report.butterfly_violations[T]
        if v > 0:
            lines.append(f"      T={T:.4f}: {v} points")

    lines.append(f"    Calendar spread violations   : {report.calendar_violations}")
    lines.append(f"    Variance positivity           : {'OK' if report.variance_positive else 'FAIL'}")
    lines.append("=" * 65)

    text = "\n".join(lines)
    print(text)
    return text


# ══════════════════════════════════════════════════════════════════════════
# Plotting functions
# ══════════════════════════════════════════════════════════════════════════


def plot_vol_fit(
    result: CVIResult,
    config: CVIConfig,
    slices: list[MarketSlice],
    n_curve: int = 200,
) -> Figure:
    """Plot fitted IV curves vs market bid/mid/ask per expiry.

    Inspired by paper Figure 2 (top panel).
    """
    basis = CVIBasis(config.knots)
    z_curve = np.linspace(config.knots[0], config.knots[-1], n_curve)
    n_exp = len(slices)
    fig, axes = plt.subplots(1, n_exp, figsize=(5 * n_exp, 4), squeeze=False)

    for i, sl in enumerate(sorted(slices, key=lambda s: s.T)):
        ax = axes[0, i]
        T = sl.T
        if T not in result.weights:
            continue
        w = result.weights[T]

        # Fitted IV curve
        v_fit = basis.eval(z_curve, w)
        iv_fit = np.sqrt(np.maximum(v_fit, 0.0))
        ax.plot(z_curve, iv_fit * 100, "b-", linewidth=1.5, label="CVI fit")

        # Market quotes
        both = sl.has_bid & sl.has_ask
        if np.any(both):
            iv_mid = np.sqrt(np.maximum(sl.v_mid[both], 0.0))
            ax.plot(sl.z[both], iv_mid * 100, "ko", markersize=3, label="mid")

            iv_bid = np.sqrt(np.maximum(sl.v_bid[both], 0.0))
            iv_ask = np.sqrt(np.maximum(sl.v_ask[both], 0.0))
            ax.fill_between(
                sl.z[both], iv_bid * 100, iv_ask * 100,
                alpha=0.15, color="gray", label="bid-ask"
            )

        dte = T * 365
        ax.set_title(f"T = {T:.4f} ({dte:.0f}d)")
        ax.set_xlabel("z (normalized moneyness)")
        ax.set_ylabel("IV (%)")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    fig.suptitle("CVI Implied Volatility Fit", fontsize=13)
    fig.tight_layout()
    return fig


def plot_spline_shape(
    result: CVIResult,
    config: CVIConfig,
    slices: list[MarketSlice],
    n_curve: int = 300,
) -> Figure:
    """Plot v(z), v'(z), v''(z) for each expiry.

    Inspired by paper Figure 1.
    """
    basis = CVIBasis(config.knots)
    z_curve = np.linspace(config.knots[0], config.knots[-1], n_curve)

    sorted_slices = sorted(slices, key=lambda s: s.T)
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

    for sl in sorted_slices:
        T = sl.T
        if T not in result.weights:
            continue
        w = result.weights[T]
        dte = T * 365
        label = f"{dte:.0f}d"

        v = basis.eval(z_curve, w, deriv=0)
        v1 = basis.eval(z_curve, w, deriv=1)
        v2 = basis.eval(z_curve, w, deriv=2)

        axes[0].plot(z_curve, v, label=label)
        axes[1].plot(z_curve, v1, label=label)
        axes[2].plot(z_curve, v2, label=label)

    axes[0].set_ylabel("v(z) = $\\sigma^2$")
    axes[0].set_title("Variance")
    axes[1].set_ylabel("v'(z)")
    axes[1].set_title("First derivative (skew)")
    axes[2].set_ylabel("v''(z)")
    axes[2].set_title("Second derivative (convexity)")
    axes[2].set_xlabel("z")

    for ax in axes:
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
        ax.axhline(0, color="k", linewidth=0.5, alpha=0.5)

    fig.suptitle("CVI Cubic Spline Shape", fontsize=13)
    fig.tight_layout()
    return fig


def plot_pdf(
    result: CVIResult,
    config: CVIConfig,
    slices: list[MarketSlice],
    n_curve: int = 500,
) -> Figure:
    """Plot the butterfly margin c(z) - g(v,s) per expiry.

    PDF is non-negative iff this margin is >= 0 everywhere.
    Inspired by paper Figure 2 (bottom panel).
    """
    basis = CVIBasis(config.knots)
    z_curve = np.linspace(config.knots[0], config.knots[-1], n_curve)

    sorted_slices = sorted(slices, key=lambda s: s.T)
    fig, ax = plt.subplots(figsize=(10, 4))

    for sl in sorted_slices:
        T = sl.T
        if T not in result.weights:
            continue
        w = result.weights[T]
        v_star = sl.sigma_star**2
        dte = T * 365

        v = basis.eval(z_curve, w, deriv=0)
        s = (1.0 / v_star) * basis.eval(z_curve, w, deriv=1)
        c = (1.0 / v_star) * basis.eval(z_curve, w, deriv=2)
        k = z_curve * sl.sigma_star * np.sqrt(T)

        v_safe = np.maximum(v, 1e-10)
        g = butterfly_g(v_safe, s, k, v_star, T)
        margin = c - g

        ax.plot(z_curve, margin, label=f"{dte:.0f}d")

    ax.axhline(0, color="r", linewidth=1, linestyle="--", alpha=0.7)
    ax.set_xlabel("z")
    ax.set_ylabel("c(z) - g(v, s)")
    ax.set_title("Butterfly Margin (PDF non-negativity check)")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_total_variance(
    result: CVIResult,
    config: CVIConfig,
    slices: list[MarketSlice],
    n_curve: int = 200,
) -> Figure:
    """Plot total variance T*v(z) across expiries.

    Curves must not cross (no calendar spread arbitrage).
    Inspired by paper Figure 4.
    """
    basis = CVIBasis(config.knots)
    z_curve = np.linspace(config.knots[0], config.knots[-1], n_curve)

    sorted_slices = sorted(slices, key=lambda s: s.T)
    fig, ax = plt.subplots(figsize=(10, 5))

    for sl in sorted_slices:
        T = sl.T
        if T not in result.weights:
            continue
        w = result.weights[T]
        dte = T * 365
        tv = T * basis.eval(z_curve, w)
        ax.plot(z_curve, tv, label=f"{dte:.0f}d")

    ax.set_xlabel("z")
    ax.set_ylabel("T * v(z)")
    ax.set_title("Total Variance (non-crossing = no calendar arbitrage)")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_shape_function(
    result: CVIResult,
    config: CVIConfig,
    slices: list[MarketSlice],
    n_curve: int = 200,
) -> Figure:
    """Plot shape function v(z)/v_star across expiries.

    Inspired by paper Figure 3.
    """
    basis = CVIBasis(config.knots)
    z_curve = np.linspace(config.knots[0], config.knots[-1], n_curve)

    sorted_slices = sorted(slices, key=lambda s: s.T)
    fig, ax = plt.subplots(figsize=(10, 5))

    for sl in sorted_slices:
        T = sl.T
        if T not in result.weights:
            continue
        w = result.weights[T]
        v_star = sl.sigma_star**2
        dte = T * 365
        shape = basis.eval(z_curve, w) / v_star
        ax.plot(z_curve, shape, label=f"{dte:.0f}d")

    ax.axhline(1, color="k", linewidth=0.5, linestyle="--", alpha=0.5)
    ax.set_xlabel("z")
    ax.set_ylabel("v(z) / v*")
    ax.set_title("Shape Function (normalized by ATM variance)")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_surface_3d(
    result: CVIResult,
    config: CVIConfig,
    slices: list[MarketSlice],
    n_z: int = 80,
) -> Figure:
    """3-D surface plot of implied volatility: IV(z, T)."""
    basis = CVIBasis(config.knots)
    z_curve = np.linspace(config.knots[0], config.knots[-1], n_z)

    sorted_slices = sorted(slices, key=lambda s: s.T)
    Ts = [sl.T for sl in sorted_slices if sl.T in result.weights]

    if len(Ts) < 2:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.text(0.5, 0.5, "Need >= 2 expiries for 3-D surface", transform=ax.transAxes,
                ha="center", va="center", fontsize=14)
        return fig

    Z, T_grid = np.meshgrid(z_curve, Ts)
    IV = np.zeros_like(Z)

    for i, T in enumerate(Ts):
        w = result.weights[T]
        v = basis.eval(z_curve, w)
        IV[i, :] = np.sqrt(np.maximum(v, 0.0)) * 100

    fig = plt.figure(figsize=(12, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(Z, T_grid * 365, IV, cmap="viridis", alpha=0.85, edgecolor="none")
    ax.set_xlabel("z (moneyness)")
    ax.set_ylabel("DTE (days)")
    ax.set_zlabel("IV (%)")  # type: ignore[attr-defined]
    ax.set_title("CVI Implied Volatility Surface")
    fig.tight_layout()
    return fig


# ══════════════════════════════════════════════════════════════════════════
# Convenience: calibrate + report + plot in one call
# ══════════════════════════════════════════════════════════════════════════


def calibrate_and_report(
    slices: list[MarketSlice],
    config: CVIConfig,
) -> tuple[CVIResult, CalibrationReport]:
    """Calibrate CVI and return (result, report) with timing."""
    solver = CVISolver()
    t0 = time.perf_counter()
    result = solver.calibrate(slices, config)
    elapsed = time.perf_counter() - t0

    report = build_report(result, config, slices, calibration_time=elapsed)
    return result, report


def plot_all(
    result: CVIResult,
    config: CVIConfig,
    slices: list[MarketSlice],
    show: bool = True,
) -> dict[str, Figure]:
    """Generate all standard plots and optionally show them."""
    figs: dict[str, Figure] = {}
    figs["vol_fit"] = plot_vol_fit(result, config, slices)
    figs["spline_shape"] = plot_spline_shape(result, config, slices)
    figs["pdf"] = plot_pdf(result, config, slices)
    figs["total_variance"] = plot_total_variance(result, config, slices)
    figs["shape_function"] = plot_shape_function(result, config, slices)
    figs["surface_3d"] = plot_surface_3d(result, config, slices)

    if show:
        plt.show()
    return figs
